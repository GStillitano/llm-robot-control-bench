"""Closed-loop LLM Robot-Use Agent supporting multiple observation, control, and backend modes.

Compares:
  - Observation modes: text (structured 3D state) vs. vision (front + wrist RGB)
  - Control modes:     direct (move_ee) vs. keypose (move_to_pose) vs. skills (pick/place)
  - Backends:
      * Gemini Interactions API (default, e.g. gemini-3.5-flash-lite)
      * OpenAI-compatible HTTP APIs: groq/, openrouter/, ollama/, local/ (llama-server), vllm/
      * In-process Hugging Face Transformers: hf/<repo_id> (including looped models like Ouro/Huginn)
"""

import argparse
import base64
import inspect
import io
import json
import os
from pathlib import Path
import re
import ssl
import subprocess
import time
import urllib.error
import urllib.request

try:
    import certifi
except ImportError:  # pragma: no cover - optional on minimal local/Colab installs
    certifi = None

import numpy as np
from PIL import Image

from config import (
    EpisodeResult,
    ExperimentConfig,
    LOCAL_MODEL_PRESETS,
    ObsMode,
    TASK_GOALS,
    TASK_PERCEPTION_TARGETS,
    estimate_cost_usd,
)
from harness import RobotHarness
from tools import get_openai_tools, get_tools

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_HF_MODEL_CACHE: dict[tuple[str, int | None], tuple] = {}


def clear_hf_cache() -> None:
    """Release cached in-process Hugging Face models and free GPU VRAM."""
    _HF_MODEL_CACHE.clear()
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def sample_gpu_vram_mb() -> float | None:
    """Return current GPU memory used in MB via nvidia-smi, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None
        first_val = out.splitlines()[0].strip()
        return float(first_val)
    except (FileNotFoundError, subprocess.SubprocessError, ValueError):
        return None


def normalize_chat_completions_url(url: str) -> str:
    """Normalize a base URL to a full /v1/chat/completions endpoint."""
    clean = url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def parse_json_tool_call(raw_content: str) -> tuple[str, dict]:
    """Extract (tool_name, arguments_dict) from a model response that may include <think> or prose."""
    text = _THINK_BLOCK_RE.sub("", raw_content or "").strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()
    if "</thought>" in text:
        text = text.rsplit("</thought>", 1)[-1].strip()
    text = _CODE_FENCE_RE.sub("", text).strip()

    candidates: list[dict] = []
    try:
        direct = json.loads(text)
        if isinstance(direct, dict) and "name" in direct:
            candidates.append(direct)
    except json.JSONDecodeError:
        pass

    if not candidates:
        decoder = json.JSONDecoder()
        for idx, ch in enumerate(text):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                candidates.append(obj)

    if not candidates:
        raise ValueError(f"No valid JSON tool call object found in response: {raw_content[:200]!r}")

    chosen = candidates[-1]
    fn_name = str(chosen["name"])
    raw_args = chosen.get("arguments")
    if raw_args is None:
        raw_args = chosen.get("parameters") or {}
    if isinstance(raw_args, str):
        raw_args = json.loads(raw_args) if raw_args.strip() else {}
    if not isinstance(raw_args, dict):
        raise ValueError(f"Tool arguments must be a JSON object, got {type(raw_args).__name__}")
    return fn_name, raw_args


def build_system_instruction(config: ExperimentConfig) -> str:
    """Build a concise, mode-aware system prompt for the robot agent."""
    goal = TASK_GOALS[config.env_name]

    if config.obs_mode == "text":
        obs_desc = (
            "You receive structured JSON state containing the robot end-effector position (`eef_pos`), "
            "wrist yaw (`eef_yaw` in rad), gripper state, task success flag, and 3D world coordinates "
            "of relevant objects/targets in meters."
        )
    elif config.obs_mode == "vision_tools":
        targets = ", ".join(f"`{t}`" for t in TASK_PERCEPTION_TARGETS.get(config.env_name, []))
        obs_desc = (
            "Each observation includes JSON proprioception (`eef_pos`, `eef_yaw`, `gripper`, `success`) plus a "
            "side-by-side image: LEFT = front camera (agentview), RIGHT = wrist camera (eye-in-hand). "
            f"You can also call `get_object_position(object_name)` to measure 3D world coordinates via calibrated RGB-D "
            f"for scene targets ({targets})."
        )
    else:
        obs_desc = (
            "Each observation includes JSON proprioception (`eef_pos`, `eef_yaw`, `gripper`, `success`) plus a "
            "side-by-side image: LEFT = front camera (agentview), RIGHT = wrist camera (eye-in-hand)."
        )

    control_hints = {
        "direct": (
            "Use `move_ee(dx, dy, dz)` for relative motions and `set_gripper('open'|'close')`. "
            "Align directly above the object (z + 0.12), descend to the grasp height, "
            "close the gripper, then lift/place."
        ),
        "keypose": (
            "Use `move_to_pose(x, y, z, yaw=...)` to move directly to sparse 3D/4D keyposes and `set_gripper('open'|'close')`. "
            "Align directly above the grasp point, descend, close the gripper, lift cleanly, then move above the target and release."
        ),
        "skills": (
            "Use high-level skills `pick(x, y, z, yaw=...)` and `place(x, y, z, yaw=...)` with the grasp/placement coordinates."
        ),
    }[config.control_mode]

    task_notes = ""
    if config.env_name == "PickPlaceCan":
        task_notes = (
            "\nTask geometry: there is a raised divider wall between the source bin and target bin; "
            "ensure the arm lifts high enough (z >= 1.05) before moving laterally across bins.\n"
        )
    elif config.env_name == "NutAssemblyRound":
        task_notes = (
            "\nTask geometry: the round nut is a flat ring around `round_nut_center` with an attached handle at "
            "`round_nut_handle`. Gripper yaw convention: passing `yaw = atan2(handle_y - center_y, handle_x - center_x)` "
            "(radians) aligns the parallel gripper fingers perpendicular to the handle for a clean grasp. "
            "After lifting, account for the XY offset `(eef_pos - round_nut_center)` when placing the ring hole over `round_peg`.\n"
        )

    return (
        f"You control a Franka Panda robot arm with a parallel gripper in simulation.\n"
        f"Goal: {goal}\n\n"
        f"Observation format:\n{obs_desc}\n\n"
        f"Coordinate system (meters): +x toward front camera, +y right, +z up (table ~ z=0.80).\n"
        f"{task_notes}\n"
        f"Control instructions:\n{control_hints}\n\n"
        f"Call tools until `success` is true. Be concise and minimize unnecessary turns."
    )


def _append_json_tool_instructions(system_prompt: str, control_mode: str, obs_mode: ObsMode = "text") -> str:
    """Append strict JSON-object tool calling instructions to a system prompt."""
    schema_text = json.dumps(get_tools(control_mode, obs_mode=obs_mode), indent=2)
    return (
        f"{system_prompt}\n\n"
        f"Available tools (JSON schemas):\n"
        f"{schema_text}\n\n"
        f"Respond ONLY with a single JSON object of the form:\n"
        f'{{"name": "<tool_name>", "arguments": {{<arguments>}}}}\n'
        f"Use exact parameter names and numeric values in meters."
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
    elif obs_mode in ("vision", "vision_tools"):
        state = {
            "eef_pos": obs["eef_pos"],
            "eef_yaw": obs.get("eef_yaw", 0.0),
            "gripper": obs["gripper"],
            "success": obs["success"],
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


def build_tool_map(harness: RobotHarness, control_mode: str, obs_mode: ObsMode = "text") -> dict:
    """Map tool names to bound methods on RobotHarness for the active control & obs mode."""
    if control_mode == "direct":
        tools: dict = {
            "move_ee": lambda dx, dy, dz: harness.move_ee(dx=dx, dy=dy, dz=dz),
            "set_gripper": lambda state: harness.set_gripper(state=state),
        }
    elif control_mode == "keypose":
        tools = {
            "move_to_pose": lambda x, y, z, yaw=None: harness.move_to_pose(x=x, y=y, z=z, yaw=yaw),
            "set_gripper": lambda state: harness.set_gripper(state=state),
        }
    elif control_mode == "skills":
        tools = {
            "pick": lambda x, y, z, yaw=None: harness.pick(x=x, y=y, z=z, yaw=yaw),
            "place": lambda x, y, z, yaw=None: harness.place(x=x, y=y, z=z, yaw=yaw),
        }
    else:
        raise ValueError(f"Unknown control_mode: {control_mode}")

    if obs_mode == "vision_tools":
        tools["get_object_position"] = lambda object_name: harness.get_object_position(object_name=object_name)
    return tools


def _create_interaction_with_retry(
    client,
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
    "local/": ("http://127.0.0.1:8080/v1/chat/completions", None),
    "vllm/": ("http://127.0.0.1:8000/v1/chat/completions", None),
}


def _resolve_openai_endpoint(prefix: str, config: ExperimentConfig) -> tuple[str, str | None]:
    """Resolve endpoint URL and optional API key for an OpenAI-compatible provider."""
    default_url, env_var = OPENAI_COMPAT_PROVIDERS[prefix]
    if config.base_url:
        url = normalize_chat_completions_url(config.base_url)
    elif prefix in ("local/", "vllm/") and os.environ.get("LOCAL_LLM_BASE_URL"):
        url = normalize_chat_completions_url(os.environ["LOCAL_LLM_BASE_URL"])
    else:
        url = default_url

    api_key = os.environ.get(env_var) if env_var else None
    if env_var and not api_key:
        raise ValueError(f"Set {env_var} in your environment to use {config.model}.")
    if prefix == "local/":
        api_key = os.environ.get("LOCAL_LLM_API_KEY")
    elif prefix == "vllm/":
        api_key = os.environ.get("VLLM_API_KEY")
    return url, api_key


def _resolve_tool_mode(config: ExperimentConfig, prefix: str, model_id: str) -> str:
    """Resolve effective tool mode ('native' or 'json') for a given model and backend."""
    if config.tool_mode in ("native", "json"):
        return config.tool_mode
    if prefix == "groq/" and "qwen" in model_id.lower():
        return "json"
    if prefix == "hf/":
        return "json"
    if model_id in LOCAL_MODEL_PRESETS:
        return LOCAL_MODEL_PRESETS[model_id].default_tool_mode
    return "native"


def _openai_compat_chat(
    url: str,
    api_key: str | None,
    payload: dict,
    max_retries: int = 4,
    base_delay_s: float = 5.0,
    timeout_s: float = 120.0,
) -> tuple[dict, float]:
    """POST to an OpenAI-compatible /chat/completions endpoint with exponential backoff."""
    headers = {"Content-Type": "application/json", "User-Agent": "rua-benchmark/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(payload).encode("utf-8")
    ssl_ctx = None
    if url.startswith("https://"):
        ssl_ctx = ssl.create_default_context(cafile=certifi.where()) if certifi else ssl.create_default_context()

    retry_sleep_s = 0.0
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_ctx) as resp:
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
        except urllib.error.URLError as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Connection error to {url}: {exc.reason}") from exc
            delay = min(base_delay_s * (2 ** attempt), 15.0)
            print(f"  [retry {attempt + 1}/{max_retries}] connection error ({exc.reason}), waiting {delay:.0f}s...", flush=True)
            time.sleep(delay)
            retry_sleep_s += delay


def _obs_to_openai_user_content(harness: RobotHarness, obs: dict, obs_mode: ObsMode, prefix: str = "") -> list[dict] | str:
    """Format an observation for OpenAI-compatible Chat Completions (text, vision, or vision_tools)."""
    if obs_mode == "text":
        text = json.dumps(harness.get_text_state())
        return f"{prefix}{text}"
    state = {
        "eef_pos": obs["eef_pos"],
        "eef_yaw": obs.get("eef_yaw", 0.0),
        "gripper": obs["gripper"],
        "success": obs["success"],
    }
    img_b64 = encode_image(obs["image"])
    return [
        {"type": "text", "text": f"{prefix}{json.dumps(state)}"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
    ]


def _execute_tool(
    tool_map: dict,
    harness: RobotHarness,
    obs_mode: ObsMode,
    fn_name: str,
    args: dict,
) -> tuple[dict | None, str, float, bool]:
    """Execute a tool call on RobotHarness and return (new_obs_or_none, tool_text, elapsed_s, is_perception)."""
    t_sim = time.perf_counter()
    try:
        if fn_name == "get_object_position":
            perc = tool_map[fn_name](**args)
            return None, json.dumps(perc), time.perf_counter() - t_sim, True
        obs = tool_map[fn_name](**args)
        tool_text = json.dumps(
            harness.get_text_state()
            if obs_mode == "text"
            else {
                "eef_pos": obs["eef_pos"],
                "eef_yaw": obs.get("eef_yaw", 0.0),
                "gripper": obs["gripper"],
                "success": obs["success"],
            }
        )
        return obs, tool_text, time.perf_counter() - t_sim, False
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"Tool call error: {exc}", time.perf_counter() - t_sim, False


def _run_openai_compat_episode(config: ExperimentConfig, seed: int = 0) -> EpisodeResult:
    """Run one seeded episode against an OpenAI-compatible backend (Groq, OpenRouter, Ollama, local, vLLM)."""
    prefix = next(p for p in OPENAI_COMPAT_PROVIDERS if config.model.startswith(p))
    url, api_key = _resolve_openai_endpoint(prefix, config)
    model_id = config.model[len(prefix):]
    is_local_server = prefix in ("local/", "vllm/", "ollama/")
    timeout_s = 300.0 if is_local_server else 120.0
    is_visual_obs = config.obs_mode in ("vision", "vision_tools")

    harness = RobotHarness(
        env_name=config.env_name,
        horizon=config.horizon,
        render_obs=is_visual_obs,
        record_video=config.save_video,
    )
    t_reset = time.perf_counter()
    obs = harness.reset(seed=seed)
    sim_time_s = time.perf_counter() - t_reset

    t0 = time.perf_counter()
    total_retry_sleep_s = 0.0
    llm_latency_s = 0.0
    total_in_tokens = 0
    total_out_tokens = 0
    turns = 0
    perception_calls = 0
    peak_vram_mb = sample_gpu_vram_mb() if is_local_server else None
    trace_dir_env = os.environ.get("RUA_TRACE_DIR", "").strip()
    trace_turns: list[dict] = []

    tool_map = build_tool_map(harness, config.control_mode, obs_mode=config.obs_mode)
    openai_tools = get_openai_tools(config.control_mode, obs_mode=config.obs_mode)
    effective_tool_mode = _resolve_tool_mode(config, prefix, model_id)
    use_json_tool_mode = effective_tool_mode == "json"
    send_json_response_format = use_json_tool_mode and config.enable_thinking is not True

    system_prompt = build_system_instruction(config)
    if use_json_tool_mode:
        system_prompt = _append_json_tool_instructions(system_prompt, config.control_mode, obs_mode=config.obs_mode)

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
            temp = max(config.temperature, 0.2) if (prefix == "groq/" and "qwen" in model_id.lower()) else config.temperature
            payload: dict = {
                "model": model_id,
                "messages": messages,
                "temperature": temp,
                "seed": seed,
            }
            if config.max_tokens is not None:
                payload["max_tokens"] = config.max_tokens
            if config.enable_thinking is not None and prefix in ("local/", "vllm/"):
                payload["chat_template_kwargs"] = {"enable_thinking": config.enable_thinking}

            if use_json_tool_mode:
                if send_json_response_format:
                    payload["response_format"] = {"type": "json_object"}
            else:
                payload["tools"] = openai_tools
                payload["tool_choice"] = "auto"

            t_llm = time.perf_counter()
            try:
                data, slept_s = _openai_compat_chat(url, api_key, payload, timeout_s=timeout_s)
            except RuntimeError as exc:
                err_msg = str(exc)
                if send_json_response_format and "HTTP 400" in err_msg and "response_format" in err_msg:
                    send_json_response_format = False
                    payload.pop("response_format", None)
                    data, slept_s = _openai_compat_chat(url, api_key, payload, timeout_s=timeout_s)
                elif "tool_use_failed" in err_msg:
                    llm_latency_s += max(0.0, time.perf_counter() - t_llm)
                    turns += 1
                    messages.append({
                        "role": "user",
                        "content": "Your previous tool call failed schema validation. Call one tool with valid JSON arguments matching the exact parameter names.",
                    })
                    continue
                else:
                    raise
            llm_latency_s += max(0.0, time.perf_counter() - t_llm - slept_s)
            total_retry_sleep_s += slept_s
            turns += 1

            if is_local_server:
                cur_vram = sample_gpu_vram_mb()
                if cur_vram is not None:
                    peak_vram_mb = cur_vram if peak_vram_mb is None else max(peak_vram_mb, cur_vram)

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
            turn_trace: dict | None = None
            if trace_dir_env:
                turn_trace = {
                    "turn": turns,
                    "reasoning_content": msg.get("reasoning_content"),
                    "content": msg.get("content"),
                    "tool_calls": msg.get("tool_calls"),
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "tool_results": [],
                }
                trace_turns.append(turn_trace)

            if use_json_tool_mode:
                raw_content = (msg.get("content") or "").strip()
                did_move = False
                try:
                    fn_name, args = parse_json_tool_call(raw_content)
                    new_obs, tool_text, dt_sim, is_perc = _execute_tool(tool_map, harness, config.obs_mode, fn_name, args)
                    sim_time_s += dt_sim
                    if is_perc:
                        perception_calls += 1
                    if new_obs is not None:
                        obs = new_obs
                        did_move = True
                except ValueError as exc:
                    tool_text = f"Tool call error: {exc}"
                if turn_trace is not None:
                    turn_trace["tool_results"].append({"result": tool_text, "success": bool(obs["success"])})
                if obs["success"] or harness.done:
                    break
                if is_visual_obs and did_move:
                    messages.append({
                        "role": "user",
                        "content": _obs_to_openai_user_content(harness, obs, config.obs_mode, prefix=f"Tool result: {tool_text}\nUpdated view:\n"),
                    })
                else:
                    messages.append({"role": "user", "content": f"Tool result:\n{tool_text}"})
                continue

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                raw_content = (msg.get("content") or "").strip()
                recovered = False
                if is_local_server and raw_content:
                    try:
                        fn_name, args = parse_json_tool_call(raw_content)
                        if fn_name in tool_map:
                            new_obs, tool_text, dt_sim, is_perc = _execute_tool(tool_map, harness, config.obs_mode, fn_name, args)
                            sim_time_s += dt_sim
                            if is_perc:
                                perception_calls += 1
                            did_move = new_obs is not None
                            if new_obs is not None:
                                obs = new_obs
                            recovered = True
                            if obs["success"] or harness.done:
                                break
                            if is_visual_obs and did_move:
                                messages.append({
                                    "role": "user",
                                    "content": _obs_to_openai_user_content(harness, obs, config.obs_mode, prefix=f"Tool result: {tool_text}\nUpdated view:\n"),
                                })
                            else:
                                messages.append({"role": "user", "content": f"Tool result:\n{tool_text}"})
                    except ValueError:
                        pass
                if not recovered:
                    break
                continue

            any_moved = False
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    new_obs, tool_text, dt_sim, is_perc = _execute_tool(tool_map, harness, config.obs_mode, fn_name, args)
                    sim_time_s += dt_sim
                    if is_perc:
                        perception_calls += 1
                    if new_obs is not None:
                        obs = new_obs
                        any_moved = True
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    tool_text = f"Tool call error: {exc}"
                if turn_trace is not None:
                    turn_trace["tool_results"].append({"name": fn_name, "args": raw_args, "result": tool_text, "success": bool(obs["success"])})
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_text})

            if obs["success"] or harness.done:
                break

            # OpenAI tool messages are text-only; attach updated camera frame only after robot motion.
            if is_visual_obs and any_moved:
                messages.append(
                    {"role": "user", "content": _obs_to_openai_user_content(harness, obs, config.obs_mode, prefix="Updated view:\n")}
                )
    finally:
        if trace_dir_env:
            t_dir = Path(trace_dir_env)
            t_dir.mkdir(parents=True, exist_ok=True)
            safe_model = config.model.replace("/", "_")
            think_tag = "auto" if config.enable_thinking is None else ("on" if config.enable_thinking else "off")
            t_path = t_dir / f"{config.env_name}_{config.obs_mode}_{config.control_mode}_{safe_model}_think-{think_tag}_s{seed}.json"
            t_path.write_text(json.dumps({
                "env_name": config.env_name,
                "obs_mode": config.obs_mode,
                "control_mode": config.control_mode,
                "model": config.model,
                "enable_thinking": config.enable_thinking,
                "seed": seed,
                "success": bool(obs["success"]),
                "turns": turns,
                "perception_calls": perception_calls,
                "input_tokens": total_in_tokens,
                "output_tokens": total_out_tokens,
                "trace": trace_turns,
            }, indent=2))
        if config.save_video:
            safe_model = config.model.replace("/", "_")
            video_name = f"{config.env_name}_{config.obs_mode}_{config.control_mode}_{safe_model}_s{seed}.mp4"
            harness.save_video(Path(__file__).parent / "outputs" / video_name)
        harness.close()

    wall_clock_s = round(time.perf_counter() - t0 - total_retry_sleep_s, 3)
    llm_s = round(llm_latency_s, 3)
    tok_s = round(total_out_tokens / llm_latency_s, 2) if llm_latency_s > 0 and total_out_tokens > 0 else None

    return EpisodeResult(
        env_name=config.env_name,
        obs_mode=config.obs_mode,
        control_mode=config.control_mode,
        model=config.model,
        seed=seed,
        success=bool(obs["success"]),
        turns=turns,
        sim_steps=harness.sim_steps,
        wall_clock_s=wall_clock_s,
        input_tokens=total_in_tokens,
        output_tokens=total_out_tokens,
        estimated_cost_usd=estimate_cost_usd(config.model, total_in_tokens, total_out_tokens),
        llm_latency_s=llm_s,
        sim_time_s=round(sim_time_s, 3),
        tokens_per_s=tok_s,
        peak_vram_mb=round(peak_vram_mb, 1) if peak_vram_mb is not None else None,
        tool_mode=effective_tool_mode,
        loop_steps=config.loop_steps,
        perception_calls=perception_calls,
    )


def _load_hf_model(repo_id: str, loop_steps: int | None):
    """Load and cache a Hugging Face CausalLM model (supports looped models like Ouro and Huginn)."""
    cache_key = (repo_id, loop_steps)
    if cache_key in _HF_MODEL_CACHE:
        return _HF_MODEL_CACHE[cache_key]

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    model_cfg = AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
    if loop_steps is not None and hasattr(model_cfg, "total_ut_steps"):
        model_cfg.total_ut_steps = loop_steps

    tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        config=model_cfg,
        trust_remote_code=True,
        torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    _HF_MODEL_CACHE[cache_key] = (model, tokenizer)
    return model, tokenizer


def _run_hf_episode(config: ExperimentConfig, seed: int = 0) -> EpisodeResult:
    """Run one seeded episode using an in-process Hugging Face model (e.g., looped Ouro/Huginn)."""
    import torch

    raw_id = config.model[len("hf/"):]
    repo_id = LOCAL_MODEL_PRESETS[raw_id].hf_repo if raw_id in LOCAL_MODEL_PRESETS else raw_id
    if config.obs_mode == "vision":
        raise ValueError(
            f"In-process hf/ backend currently supports obs_mode='text' (got 'vision' for {config.model}). "
            "Use local/ (llama-server) or vllm/ for multimodal models."
        )

    model, tokenizer = _load_hf_model(repo_id, config.loop_steps)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    harness = RobotHarness(
        env_name=config.env_name,
        horizon=config.horizon,
        render_obs=False,
        record_video=config.save_video,
    )
    t_reset = time.perf_counter()
    obs = harness.reset(seed=seed)
    sim_time_s = time.perf_counter() - t_reset

    t0 = time.perf_counter()
    llm_latency_s = 0.0
    total_in_tokens = 0
    total_out_tokens = 0
    turns = 0
    tool_map = build_tool_map(harness, config.control_mode)

    system_prompt = _append_json_tool_instructions(build_system_instruction(config), config.control_mode)
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Initial scene. {TASK_GOALS[config.env_name]}\n{json.dumps(harness.get_text_state())}"},
    ]

    gen_sig = inspect.signature(model.generate)
    max_new_tokens = config.max_tokens or 512

    try:
        for _ in range(config.max_turns):
            template_kwargs: dict = {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_tensors": "pt",
            }
            if config.enable_thinking is not None:
                template_kwargs["enable_thinking"] = config.enable_thinking
            try:
                encoded = tokenizer.apply_chat_template(messages, **template_kwargs)
            except TypeError:
                template_kwargs.pop("enable_thinking", None)
                encoded = tokenizer.apply_chat_template(messages, **template_kwargs)

            if isinstance(encoded, torch.Tensor):
                input_ids = encoded.to(model.device)
                attn_mask = torch.ones_like(input_ids)
            else:
                input_ids = encoded["input_ids"].to(model.device)
                attn_mask = encoded.get("attention_mask")
                attn_mask = attn_mask.to(model.device) if attn_mask is not None else torch.ones_like(input_ids)

            in_tok = int(input_ids.shape[-1])
            gen_kwargs: dict = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "max_new_tokens": max_new_tokens,
                "do_sample": config.temperature > 0.0,
                "pad_token_id": tokenizer.pad_token_id,
            }
            if config.temperature > 0.0:
                gen_kwargs["temperature"] = config.temperature
            if config.loop_steps is not None and "num_steps" in gen_sig.parameters:
                gen_kwargs["num_steps"] = config.loop_steps

            torch.manual_seed(seed + turns)
            t_llm = time.perf_counter()
            with torch.no_grad():
                output_ids = model.generate(**gen_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            llm_latency_s += time.perf_counter() - t_llm
            turns += 1

            new_tokens = output_ids[0][in_tok:]
            out_tok = int(new_tokens.shape[-1])
            total_in_tokens += in_tok
            total_out_tokens += out_tok

            raw_content = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            messages.append({"role": "assistant", "content": raw_content})

            try:
                fn_name, args = parse_json_tool_call(raw_content)
                new_obs, tool_text, dt_sim, _ = _execute_tool(tool_map, harness, "text", fn_name, args)
                sim_time_s += dt_sim
                if new_obs is not None:
                    obs = new_obs
            except ValueError as exc:
                tool_text = f"Tool call error: {exc}"

            if obs["success"] or harness.done:
                break
            messages.append({"role": "user", "content": f"Tool result:\n{tool_text}"})
    finally:
        if trace_dir_env:
            t_dir = Path(trace_dir_env)
            t_dir.mkdir(parents=True, exist_ok=True)
            safe_model = config.model.replace("/", "_")
            think_tag = "auto" if config.enable_thinking is None else ("on" if config.enable_thinking else "off")
            t_path = t_dir / f"{config.env_name}_{config.obs_mode}_{config.control_mode}_{safe_model}_think-{think_tag}_s{seed}.json"
            t_path.write_text(json.dumps({
                "env_name": config.env_name,
                "obs_mode": config.obs_mode,
                "control_mode": config.control_mode,
                "model": config.model,
                "enable_thinking": config.enable_thinking,
                "seed": seed,
                "success": bool(obs["success"]),
                "turns": turns,
                "perception_calls": perception_calls,
                "input_tokens": total_in_tokens,
                "output_tokens": total_out_tokens,
                "trace": trace_turns,
            }, indent=2))
        if config.save_video:
            safe_model = config.model.replace("/", "_")
            suffix = f"_k{config.loop_steps}" if config.loop_steps is not None else ""
            video_name = f"{config.env_name}_{config.obs_mode}_{config.control_mode}_{safe_model}{suffix}_s{seed}.mp4"
            harness.save_video(Path(__file__).parent / "outputs" / video_name)
        harness.close()

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / 1_000_000.0, 1)
        if torch.cuda.is_available()
        else None
    )
    tok_s = round(total_out_tokens / llm_latency_s, 2) if llm_latency_s > 0 and total_out_tokens > 0 else None

    return EpisodeResult(
        env_name=config.env_name,
        obs_mode=config.obs_mode,
        control_mode=config.control_mode,
        model=config.model,
        seed=seed,
        success=bool(obs["success"]),
        turns=turns,
        sim_steps=harness.sim_steps,
        wall_clock_s=round(time.perf_counter() - t0, 3),
        input_tokens=total_in_tokens,
        output_tokens=total_out_tokens,
        estimated_cost_usd=0.0,
        llm_latency_s=round(llm_latency_s, 3),
        sim_time_s=round(sim_time_s, 3),
        tokens_per_s=tok_s,
        peak_vram_mb=peak_vram_mb,
        tool_mode="json",
        loop_steps=config.loop_steps,
    )


def run_episode(config: ExperimentConfig, seed: int = 0) -> EpisodeResult:
    """Run one seeded episode and return structured metrics (success, time, tokens, cost, VRAM)."""
    if config.model.startswith("hf/"):
        return _run_hf_episode(config, seed=seed)
    if config.model.startswith(tuple(OPENAI_COMPAT_PROVIDERS)):
        return _run_openai_compat_episode(config, seed=seed)

    from google import genai

    client = genai.Client()
    is_visual_obs = config.obs_mode in ("vision", "vision_tools")
    harness = RobotHarness(
        env_name=config.env_name,
        horizon=config.horizon,
        render_obs=is_visual_obs,
        record_video=config.save_video,
    )
    t_reset = time.perf_counter()
    obs = harness.reset(seed=seed)
    sim_time_s = time.perf_counter() - t_reset

    t0 = time.perf_counter()
    total_retry_sleep_s = 0.0
    llm_latency_s = 0.0
    total_in_tokens = 0
    total_out_tokens = 0
    turns = 0
    perception_calls = 0
    prev_id = None
    next_input = [
        {"type": "text", "text": f"Initial scene. {TASK_GOALS[config.env_name]}"},
        *obs_to_content(harness, obs, config.obs_mode),
    ]
    tool_map = build_tool_map(harness, config.control_mode, obs_mode=config.obs_mode)

    try:
        for _ in range(config.max_turns):
            t_llm = time.perf_counter()
            interaction, slept_s = _create_interaction_with_retry(
                client,
                model=config.model,
                input=next_input,
                tools=get_tools(config.control_mode, obs_mode=config.obs_mode),
                system_instruction=build_system_instruction(config),
                generation_config={
                    "thinking_level": config.thinking_level,
                    "temperature": config.temperature,
                },
                previous_interaction_id=prev_id,
            )
            llm_latency_s += max(0.0, time.perf_counter() - t_llm - slept_s)
            total_retry_sleep_s += slept_s
            turns += 1
            in_tok, out_tok = extract_token_usage(interaction)
            total_in_tokens += in_tok
            total_out_tokens += out_tok

            function_results = []
            for step in interaction.steps:
                if step.type == "function_call":
                    t_sim = time.perf_counter()
                    try:
                        if step.name == "get_object_position":
                            perception_calls += 1
                            perc = tool_map[step.name](**step.arguments)
                            result_content = [{"type": "text", "text": json.dumps(perc)}]
                        else:
                            obs = tool_map[step.name](**step.arguments)
                            result_content = obs_to_content(harness, obs, config.obs_mode)
                    except (KeyError, TypeError, ValueError) as exc:
                        result_content = [{"type": "text", "text": f"Tool call error: {exc}"}]
                    sim_time_s += time.perf_counter() - t_sim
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
        if trace_dir_env:
            t_dir = Path(trace_dir_env)
            t_dir.mkdir(parents=True, exist_ok=True)
            safe_model = config.model.replace("/", "_")
            think_tag = "auto" if config.enable_thinking is None else ("on" if config.enable_thinking else "off")
            t_path = t_dir / f"{config.env_name}_{config.obs_mode}_{config.control_mode}_{safe_model}_think-{think_tag}_s{seed}.json"
            t_path.write_text(json.dumps({
                "env_name": config.env_name,
                "obs_mode": config.obs_mode,
                "control_mode": config.control_mode,
                "model": config.model,
                "enable_thinking": config.enable_thinking,
                "seed": seed,
                "success": bool(obs["success"]),
                "turns": turns,
                "perception_calls": perception_calls,
                "input_tokens": total_in_tokens,
                "output_tokens": total_out_tokens,
                "trace": trace_turns,
            }, indent=2))
        if config.save_video:
            video_name = f"{config.env_name}_{config.obs_mode}_{config.control_mode}_{config.model}_s{seed}.mp4"
            harness.save_video(Path(__file__).parent / "outputs" / video_name)
        harness.close()

    tok_s = round(total_out_tokens / llm_latency_s, 2) if llm_latency_s > 0 and total_out_tokens > 0 else None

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
        llm_latency_s=round(llm_latency_s, 3),
        sim_time_s=round(sim_time_s, 3),
        tokens_per_s=tok_s,
        tool_mode="native",
        perception_calls=perception_calls,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single RUA episode.")
    parser.add_argument("--env", default="Lift", choices=["Lift", "Stack", "PickPlaceCan", "NutAssemblyRound"])
    parser.add_argument("--obs-mode", default="text", choices=["text", "vision", "vision_tools"])
    parser.add_argument("--control-mode", default="keypose", choices=["direct", "keypose", "skills"])
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--thinking-level", default="low", choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--tool-mode", default="auto", choices=["auto", "native", "json"])
    parser.add_argument("--base-url", default=None, help="Override endpoint URL for local/ or vllm/ models.")
    parser.add_argument("--loop-steps", type=int, default=None, help="Recurrent loop count for hf/ looped models.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Optional max output tokens per turn.")
    parser.add_argument(
        "--enable-thinking",
        default="auto",
        choices=["auto", "true", "false"],
        help="Toggle chat-template thinking mode on local/vllm/hf models.",
    )
    parser.add_argument("--save-video", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    enable_thinking = None if args.enable_thinking == "auto" else (args.enable_thinking == "true")
    cfg = ExperimentConfig(
        env_name=args.env,
        obs_mode=args.obs_mode,
        control_mode=args.control_mode,
        model=args.model,
        thinking_level=args.thinking_level,
        temperature=args.temperature,
        max_turns=args.max_turns,
        save_video=args.save_video,
        tool_mode=args.tool_mode,
        base_url=args.base_url,
        loop_steps=args.loop_steps,
        max_tokens=args.max_tokens,
        enable_thinking=enable_thinking,
    )
    result = run_episode(cfg, seed=args.seed)
    print(json.dumps(result.to_dict(), indent=2))
