"""Closed-loop LLM Robot-Use Agent supporting multiple observation & control modes.

Compares:
  - Observation modes: text (structured 3D state) vs. vision (front + wrist RGB)
  - Control modes:     direct (move_ee) vs. keypose (move_to_pose) vs. skills (pick/place)
  - Model sizes:       e.g., gemini-3.5-flash-lite vs. larger Gemini models

Before running, set your API key:
  export GEMINI_API_KEY="your-key-here"
"""

import argparse
import base64
import io
import json
import os
from pathlib import Path
import ssl
import time
import urllib.error
import urllib.request

import certifi
from google import genai
import numpy as np
from PIL import Image

from config import EpisodeResult, ExperimentConfig, ObsMode, TASK_GOALS, estimate_cost_usd
from harness import RobotHarness
from tools import get_openai_tools, get_tools


def build_system_instruction(config: ExperimentConfig) -> str:
    """Build a concise, mode-aware system prompt for the robot agent."""
    goal = TASK_GOALS[config.env_name]

    obs_desc = (
        "You receive structured JSON state containing the robot end-effector position (`eef_pos`), "
        "gripper state, task success flag, and 3D world coordinates of relevant objects in meters."
        if config.obs_mode == "text"
        else (
            "Each observation includes JSON proprioception (`eef_pos`, `gripper`, `success`) plus a "
            "side-by-side image: LEFT = front camera (agentview), RIGHT = wrist camera (eye-in-hand)."
        )
    )

    control_hints = {
        "direct": (
            "Use `move_ee(dx, dy, dz)` for relative motions and `set_gripper('open'|'close')`. "
            "Align directly above the object (z + 0.12), descend to the object's z height (e.g., z ~ 0.82 for cubes), "
            "close the gripper, then lift/place."
        ),
        "keypose": (
            "Use `move_to_pose(x, y, z)` to move directly to sparse 3D keyposes and `set_gripper('open'|'close')`. "
            "Align directly above the object (z + 0.12), descend to the object's z height (e.g., z ~ 0.82 for cubes), "
            "close the gripper, then lift/place."
        ),
        "skills": (
            "Use high-level skills `pick(x, y, z)` and `place(x, y, z)` with the object/target coordinates."
        ),
    }[config.control_mode]

    return (
        f"You control a Franka Panda robot arm with a parallel gripper in simulation.\n"
        f"Goal: {goal}\n\n"
        f"Observation format:\n{obs_desc}\n\n"
        f"Coordinate system (meters): +x toward front camera, +y right, +z up (table ~ z=0.80).\n\n"
        f"Control instructions:\n{control_hints}\n\n"
        f"Call tools until `success` is true. Be concise and minimize unnecessary turns."
    )


def encode_image(rgb_array: np.ndarray) -> str:
    """Encode an HxWx3 uint8 RGB array as a base64 JPEG string."""
    buf = io.BytesIO()
    Image.fromarray(rgb_array).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def obs_to_content(harness: RobotHarness, obs: dict, obs_mode: ObsMode) -> list[dict]:
    """Convert a harness observation into Gemini Interactions API content blocks."""
    if obs_mode == "text":
        state = harness.get_text_state()
        return [{"type": "text", "text": json.dumps(state)}]
    elif obs_mode == "vision":
        state = {
            "eef_pos": obs["eef_pos"],
            "gripper": obs["gripper"],
            "success": obs["success"]
        }
        img = encode_image(obs["image"])
        return [
            {"type": "text", "text": json.dumps(state)},
            {"type": "image", "data": img, "mime_type": "image/jpeg"},
        ]
    raise ValueError(f"Unknown obs_mode: {obs_mode}")
    
        


def extract_token_usage(interaction) -> tuple[int, int]:
    """Extract (input_tokens, output_tokens) from a Gemini interaction response."""
    u = getattr(interaction, "usage", None) or getattr(interaction, "usage_metadata", None)
    if u is None:
        return (0, 0)
    in_tokens = (
        getattr(u, "prompt_token_count", None)
        or getattr(u, "total_input_tokens", None)
        or getattr(u, "input_tokens", None)
        or 0
    )
    out_tokens = (
        getattr(u, "response_token_count", None)
        or getattr(u, "total_output_tokens", None)
        or getattr(u, "output_tokens", None)
        or 0
    )
    thoughts = getattr(u, "thoughts_token_count", None) or 0
    return (int(in_tokens), int(out_tokens + thoughts))


def build_tool_map(harness: RobotHarness, control_mode: str) -> dict:
    """Map tool names to bound methods on RobotHarness for the active control mode."""
    if control_mode == "direct":
        return {
            "move_ee": lambda dx, dy, dz: harness.move_ee(dx=dx, dy=dy, dz=dz),
            "set_gripper": lambda state: harness.set_gripper(state=state),
        }
    if control_mode == "keypose":
        return {
            "move_to_pose": lambda x, y, z: harness.move_to_pose(x=x, y=y, z=z),
            "set_gripper": lambda state: harness.set_gripper(state=state),
        }
    if control_mode == "skills":
        return {
            "pick": lambda x, y, z: harness.pick(x=x, y=y, z=z),
            "place": lambda x, y, z: harness.place(x=x, y=y, z=z),
        }
    raise ValueError(f"Unknown control_mode: {control_mode}")


def _create_interaction_with_retry(
    client: genai.Client,
    max_retries: int = 4,
    base_delay_s: float = 5.0,
    **kwargs,
):
    """Call client.interactions.create with exponential backoff on transient 429/500/503 errors.

    Returns (interaction, retry_sleep_s) so backoff time can be excluded from wall-clock latency.
    """
    retry_sleep_s = 0.0
    for attempt in range(max_retries + 1):
        try:
            return client.interactions.create(**kwargs), retry_sleep_s
        except Exception as exc:
            msg = str(exc)
            is_transient = any(code in msg for code in ("429", "500", "503", "service_unavailable", "RESOURCE_EXHAUSTED"))
            if not is_transient or attempt == max_retries:
                raise
            delay = base_delay_s * (2 ** attempt)
            print(f"  [retry {attempt + 1}/{max_retries}] transient API error, waiting {delay:.0f}s...", flush=True)
            time.sleep(delay)
            retry_sleep_s += delay


OPENAI_COMPAT_PROVIDERS: dict[str, tuple[str, str | None]] = {
    "groq/": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    "openrouter/": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "ollama/": ("http://localhost:11434/v1/chat/completions", None),
}


def _openai_compat_chat(
    url: str,
    api_key: str | None,
    payload: dict,
    max_retries: int = 4,
    base_delay_s: float = 5.0,
) -> tuple[dict, float]:
    """POST to an OpenAI-compatible /chat/completions endpoint with exponential backoff."""
    headers = {"Content-Type": "application/json", "User-Agent": "rua-benchmark/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(payload).encode("utf-8")
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())

    retry_sleep_s = 0.0
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120, context=ssl_ctx) as resp:
                return json.loads(resp.read().decode("utf-8")), retry_sleep_s
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            is_transient = exc.code in (429, 500, 502, 503, 504)
            if not is_transient or attempt == max_retries:
                raise RuntimeError(f"HTTP {exc.code}: {err_body[:300]}") from exc
            delay = base_delay_s * (2 ** attempt)
            print(f"  [retry {attempt + 1}/{max_retries}] HTTP {exc.code}, waiting {delay:.0f}s...", flush=True)
            time.sleep(delay)
            retry_sleep_s += delay


def _obs_to_openai_user_content(harness: RobotHarness, obs: dict, obs_mode: ObsMode, prefix: str = "") -> list[dict] | str:
    """Format an observation for OpenAI-compatible Chat Completions (text or vision)."""
    if obs_mode == "text":
        text = json.dumps(harness.get_text_state())
        return f"{prefix}{text}"
    state = {"eef_pos": obs["eef_pos"], "gripper": obs["gripper"], "success": obs["success"]}
    img_b64 = encode_image(obs["image"])
    return [
        {"type": "text", "text": f"{prefix}{json.dumps(state)}"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
    ]


def _run_openai_compat_episode(config: ExperimentConfig, seed: int = 0) -> EpisodeResult:
    """Run one seeded episode against an OpenAI-compatible backend (Groq, OpenRouter, Ollama)."""
    prefix = next(p for p in OPENAI_COMPAT_PROVIDERS if config.model.startswith(p))
    url, env_var = OPENAI_COMPAT_PROVIDERS[prefix]
    model_id = config.model[len(prefix):]
    api_key = os.environ.get(env_var) if env_var else None
    if env_var and not api_key:
        raise ValueError(f"Set {env_var} in your environment to use {config.model}.")

    harness = RobotHarness(
        env_name=config.env_name,
        horizon=config.horizon,
        render_obs=(config.obs_mode == "vision"),
        record_video=config.save_video,
    )
    obs = harness.reset(seed=seed)
    t0 = time.perf_counter()
    total_retry_sleep_s = 0.0
    total_in_tokens = 0
    total_out_tokens = 0
    turns = 0

    tool_map = build_tool_map(harness, config.control_mode)
    openai_tools = get_openai_tools(config.control_mode)
    # Groq's XML tool parser for Qwen3.8 strips negative signs on floats; use strict JSON mode instead.
    use_json_tool_mode = prefix == "groq/" and "qwen" in model_id.lower()

    system_prompt = build_system_instruction(config)
    if use_json_tool_mode:
        schema_text = json.dumps(get_tools(config.control_mode), indent=2)
        system_prompt += (
            "\n\nAvailable tools (JSON schemas):\n"
            f"{schema_text}\n\n"
            "Respond ONLY with a single JSON object of the form:\n"
            '{"name": "<tool_name>", "arguments": {<arguments>}}\n'
            "Use exact parameter names."
        )

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": _obs_to_openai_user_content(
                harness, obs, config.obs_mode, prefix=f"Initial scene. {TASK_GOALS[config.env_name]}\n"
            ),
        },
    ]

    try:
        for _ in range(config.max_turns):
            temp = max(config.temperature, 0.2) if "qwen" in model_id.lower() else config.temperature
            payload: dict = {
                "model": model_id,
                "messages": messages,
                "temperature": temp,
                "seed": seed,
            }
            if use_json_tool_mode:
                payload["response_format"] = {"type": "json_object"}
            else:
                payload["tools"] = openai_tools
                payload["tool_choice"] = "auto"

            try:
                data, slept_s = _openai_compat_chat(url, api_key, payload)
            except RuntimeError as exc:
                if "tool_use_failed" in str(exc):
                    turns += 1
                    messages.append({
                        "role": "user",
                        "content": "Your previous tool call failed schema validation. Call one tool with valid JSON arguments matching the exact parameter names.",
                    })
                    continue
                raise
            total_retry_sleep_s += slept_s
            turns += 1

            usage = data.get("usage") or {}
            total_in_tokens += int(usage.get("prompt_tokens") or 0)
            total_out_tokens += int(usage.get("completion_tokens") or 0)

            msg = data["choices"][0]["message"]
            clean_msg: dict = {"role": msg.get("role", "assistant")}
            if msg.get("content") is not None:
                clean_msg["content"] = msg["content"]
            if msg.get("tool_calls"):
                clean_msg["tool_calls"] = msg["tool_calls"]
            messages.append(clean_msg)

            if use_json_tool_mode:
                raw_content = (msg.get("content") or "").strip()
                try:
                    parsed = json.loads(raw_content)
                    fn_name = parsed["name"]
                    args = parsed.get("arguments") or {}
                    obs = tool_map[fn_name](**args)
                    tool_text = json.dumps(
                        harness.get_text_state()
                        if config.obs_mode == "text"
                        else {"eef_pos": obs["eef_pos"], "gripper": obs["gripper"], "success": obs["success"]}
                    )
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    tool_text = f"Tool call error: {exc}"
                if obs["success"] or harness.done:
                    break
                messages.append({"role": "user", "content": f"Tool result:\n{tool_text}"})
                continue

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                break

            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    obs = tool_map[fn_name](**args)
                    tool_text = json.dumps(
                        harness.get_text_state()
                        if config.obs_mode == "text"
                        else {"eef_pos": obs["eef_pos"], "gripper": obs["gripper"], "success": obs["success"]}
                    )
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    tool_text = f"Tool call error: {exc}"
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_text})

            if obs["success"] or harness.done:
                break

            # OpenAI tool messages are text-only; attach updated camera frame as a user turn in vision mode.
            if config.obs_mode == "vision":
                messages.append(
                    {"role": "user", "content": _obs_to_openai_user_content(harness, obs, "vision", prefix="Updated view:\n")}
                )
    finally:
        if config.save_video:
            safe_model = config.model.replace("/", "_")
            video_name = f"{config.env_name}_{config.obs_mode}_{config.control_mode}_{safe_model}_s{seed}.mp4"
            harness.save_video(Path(__file__).parent / "outputs" / video_name)
        harness.close()

    return EpisodeResult(
        env_name=config.env_name,
        obs_mode=config.obs_mode,
        control_mode=config.control_mode,
        model=config.model,
        seed=seed,
        success=bool(obs["success"]),
        turns=turns,
        sim_steps=harness.sim_steps,
        wall_clock_s=round(time.perf_counter() - t0 - total_retry_sleep_s, 3),
        input_tokens=total_in_tokens,
        output_tokens=total_out_tokens,
        estimated_cost_usd=estimate_cost_usd(config.model, total_in_tokens, total_out_tokens),
    )


def run_episode(config: ExperimentConfig, seed: int = 0) -> EpisodeResult:
    """Run one seeded episode and return structured metrics (success, time, tokens, cost)."""
    if config.model.startswith(tuple(OPENAI_COMPAT_PROVIDERS)):
        return _run_openai_compat_episode(config, seed=seed)

    client = genai.Client()
    harness = RobotHarness(
        env_name=config.env_name,
        horizon=config.horizon,
        render_obs=(config.obs_mode == "vision"),
        record_video=config.save_video
    )
    obs = harness.reset(seed=seed)
    t0 = time.perf_counter()
    total_retry_sleep_s = 0.0
    total_in_tokens = 0
    total_out_tokens = 0
    turns = 0 
    prev_id = None
    next_input = [
        {"type": "text", "text": f"Initial scene. {TASK_GOALS[config.env_name]}"},
        *obs_to_content(harness, obs, config.obs_mode),
    ]
    tool_map = build_tool_map(harness, config.control_mode)

    try:
        for _ in range(config.max_turns):
            interaction, slept_s = _create_interaction_with_retry(
                client,
                model=config.model,
                input=next_input,
                tools=get_tools(config.control_mode),
                system_instruction=build_system_instruction(config),
                generation_config={
                    "thinking_level": config.thinking_level,
                    "temperature": config.temperature,
                },
                previous_interaction_id=prev_id,
            )
            total_retry_sleep_s += slept_s
            turns += 1
            in_tok, out_tok = extract_token_usage(interaction)
            total_in_tokens += in_tok
            total_out_tokens += out_tok

            function_results = []
            for step in interaction.steps:
                if step.type == "function_call":
                    try:
                        obs = tool_map[step.name](**step.arguments)
                        result_content = obs_to_content(harness, obs, config.obs_mode)
                    except (KeyError, TypeError, ValueError) as exc:
                        result_content = [{"type": "text", "text": f"Tool call error: {exc}"}]
                    function_results.append({
                        "type": "function_result",
                        "name": step.name,
                        "call_id": step.id,
                        "result": result_content,
                    })

            if obs["success"] or harness.done or not function_results:
                break
            next_input = function_results
            prev_id = interaction.id
    finally:
        if config.save_video:
            video_name = f"{config.env_name}_{config.obs_mode}_{config.control_mode}_{config.model}_s{seed}.mp4"
            harness.save_video(Path(__file__).parent / "outputs" / video_name)
        harness.close()

    return EpisodeResult(
        env_name=config.env_name,
        obs_mode=config.obs_mode,
        control_mode=config.control_mode,
        model=config.model,
        seed=seed,
        success=bool(obs["success"]),
        turns=turns,
        sim_steps=harness.sim_steps,
        wall_clock_s=round(time.perf_counter() - t0 - total_retry_sleep_s, 3),
        input_tokens=total_in_tokens,
        output_tokens=total_out_tokens,
        estimated_cost_usd=estimate_cost_usd(config.model, total_in_tokens, total_out_tokens),
    )
    
        


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single RUA episode.")
    parser.add_argument("--env", default="Lift", choices=["Lift", "Stack", "PickPlaceCan"])
    parser.add_argument("--obs-mode", default="text", choices=["text", "vision"])
    parser.add_argument("--control-mode", default="keypose", choices=["direct", "keypose", "skills"])
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--thinking-level", default="low", choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--save-video", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = ExperimentConfig(
        env_name=args.env,
        obs_mode=args.obs_mode,
        control_mode=args.control_mode,
        model=args.model,
        thinking_level=args.thinking_level,
        max_turns=args.max_turns,
        save_video=args.save_video,
    )
    result = run_episode(cfg, seed=args.seed)
    print(json.dumps(result.to_dict(), indent=2))
