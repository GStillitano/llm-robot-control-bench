"""Multi-seed benchmark runner comparing observation modes, control abstractions, and model architectures.

Reports task success rate alongside wall-clock time, LLM latency, turns, token usage, throughput, VRAM, and API cost.
Supports incremental JSON checkpointing and `--resume` for long Colab / L4 runs.
"""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path

from agent import run_episode
from config import EpisodeResult, ExperimentConfig

RESULTS_DIR = Path(__file__).parent / "results"


def _episode_key(r: EpisodeResult | dict) -> tuple:
    if isinstance(r, dict):
        return (
            r["env_name"],
            r["obs_mode"],
            r["control_mode"],
            r["model"],
            r.get("loop_steps"),
            r["seed"],
        )
    return (r.env_name, r.obs_mode, r.control_mode, r.model, r.loop_steps, r.seed)


def load_existing_results(output_path: Path) -> list[EpisodeResult]:
    """Load previously checkpointed episodes from JSON so a Colab sweep can safely resume."""
    if not output_path.exists():
        return []
    raw = json.loads(output_path.read_text())
    known_fields = set(EpisodeResult.__dataclass_fields__)
    loaded: list[EpisodeResult] = []
    for item in raw:
        filtered = {k: v for k, v in item.items() if k in known_fields}
        loaded.append(EpisodeResult(**filtered))
    return loaded


def run_sweep(
    envs: list[str],
    obs_modes: list[str],
    control_modes: list[str],
    models: list[str],
    n_episodes: int = 5,
    seeds: list[int] | None = None,
    max_turns: int = 15,
    thinking_level: str = "low",
    temperature: float = 0.0,
    tool_mode: str = "auto",
    base_url: str | None = None,
    loop_steps_list: list[int | None] | None = None,
    max_tokens: int | None = None,
    enable_thinking: bool | None = None,
    save_videos: bool = False,
    output_path: Path | None = None,
    resume: bool = False,
) -> list[EpisodeResult]:
    """Run all combinations of (env, obs_mode, control_mode, model, loop_steps, seed)."""
    seed_list = seeds if seeds is not None else list(range(n_episodes))
    loop_grid: list[int | None] = loop_steps_list if loop_steps_list else [None]

    all_results: list[EpisodeResult] = []
    completed_keys: set[tuple] = set()
    if resume and output_path is not None and output_path.exists():
        all_results = load_existing_results(output_path)
        completed_keys = {_episode_key(r) for r in all_results if not r.error}
        if completed_keys:
            print(f"Resuming from {output_path}: {len(completed_keys)} completed non-error episodes loaded.", flush=True)

    for env in envs:
        for obs_mode in obs_modes:
            for control_mode in control_modes:
                for model in models:
                    for loop_steps in loop_grid:
                        for seed in seed_list:
                            key = (env, obs_mode, control_mode, model, loop_steps, seed)
                            if key in completed_keys:
                                loop_tag = f" | k={loop_steps}" if loop_steps is not None else ""
                                print(f"[{env} | {obs_mode} | {control_mode} | {model}{loop_tag} | s{seed}] SKIP (cached)", flush=True)
                                continue

                            cfg = ExperimentConfig(
                                env_name=env,
                                obs_mode=obs_mode,
                                control_mode=control_mode,
                                model=model,
                                thinking_level=thinking_level,
                                temperature=temperature,
                                max_turns=max_turns,
                                save_video=save_videos,
                                tool_mode=tool_mode,
                                base_url=base_url,
                                loop_steps=loop_steps,
                                max_tokens=max_tokens,
                                enable_thinking=enable_thinking,
                            )
                            try:
                                result = run_episode(cfg, seed=seed)
                            except Exception as exc:
                                result = EpisodeResult(
                                    env_name=env,
                                    obs_mode=obs_mode,
                                    control_mode=control_mode,
                                    model=model,
                                    seed=seed,
                                    success=False,
                                    turns=0,
                                    sim_steps=0,
                                    wall_clock_s=0.0,
                                    input_tokens=0,
                                    output_tokens=0,
                                    estimated_cost_usd=0.0,
                                    error=str(exc),
                                    tool_mode=tool_mode,
                                    loop_steps=loop_steps,
                                )
                            all_results.append(result)
                            if not result.error:
                                completed_keys.add(key)
                            if output_path is not None:
                                save_results(all_results, output_path=output_path)

                            status = "OK" if result.success else (f"ERR({result.error})" if result.error else "FAIL")
                            loop_tag = f" | k={loop_steps}" if loop_steps is not None else ""
                            extra = []
                            if result.llm_latency_s is not None:
                                extra.append(f"llm={result.llm_latency_s:.2f}s")
                            if result.tokens_per_s is not None:
                                extra.append(f"{result.tokens_per_s:.1f}tok/s")
                            if result.peak_vram_mb is not None:
                                extra.append(f"vram={result.peak_vram_mb:.0f}MB")
                            if result.perception_calls:
                                extra.append(f"perc={result.perception_calls}")
                            extra_str = f" | {' | '.join(extra)}" if extra else ""
                            print(
                                f"[{env} | {obs_mode} | {control_mode} | {model}{loop_tag} | s{seed}] "
                                f"{status} | turns={result.turns} | time={result.wall_clock_s:.2f}s "
                                f"| tokens={result.input_tokens + result.output_tokens} "
                                f"| cost=${result.estimated_cost_usd:.5f}{extra_str}",
                                flush=True,
                            )
    return all_results


def format_summary_table(results: list[EpisodeResult]) -> str:
    """Aggregate EpisodeResults by (env, obs_mode, control_mode, model, loop_steps) into a Markdown table."""
    groups: dict[tuple[str, str, str, str], list[EpisodeResult]] = defaultdict(list)
    for r in results:
        if r.error:
            continue
        model_label = f"{r.model}@k={r.loop_steps}" if r.loop_steps is not None else r.model
        key = (r.env_name, r.obs_mode, r.control_mode, model_label)
        groups[key].append(r)

    has_local_metrics = any(r.llm_latency_s is not None or r.peak_vram_mb is not None for r in results if not r.error)
    if has_local_metrics:
        lines = [
            "| Task | Obs | Control | Model | Success Rate | Avg Turns | Avg Wall (s) | Avg LLM (s) | Avg Tok/s | Avg Tokens | Peak VRAM (MB) | Avg Cost ($) |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    else:
        lines = [
            "| Task | Obs Mode | Control Mode | Model | Success Rate | Avg Turns | Avg Wall-Clock (s) | Avg Tokens | Avg Cost ($) |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]

    for (env, obs_mode, ctrl_mode, model_label), items in groups.items():
        n = len(items)
        n_ok = sum(r.success for r in items)
        sr = 100.0 * n_ok / n
        avg_turns = sum(r.turns for r in items) / n
        avg_time = sum(r.wall_clock_s for r in items) / n
        avg_tokens = sum(r.input_tokens + r.output_tokens for r in items) / n
        avg_cost = sum(r.estimated_cost_usd for r in items) / n
        if has_local_metrics:
            llm_vals = [r.llm_latency_s for r in items if r.llm_latency_s is not None]
            tps_vals = [r.tokens_per_s for r in items if r.tokens_per_s is not None]
            vram_vals = [r.peak_vram_mb for r in items if r.peak_vram_mb is not None]
            llm_str = f"{sum(llm_vals) / len(llm_vals):.2f}" if llm_vals else "—"
            tps_str = f"{sum(tps_vals) / len(tps_vals):.1f}" if tps_vals else "—"
            vram_str = f"{max(vram_vals):.0f}" if vram_vals else "—"
            lines.append(
                f"| {env} | {obs_mode} | {ctrl_mode} | {model_label} | "
                f"{sr:.0f}% ({n_ok}/{n}) | {avg_turns:.1f} | {avg_time:.2f} | {llm_str} | {tps_str} | "
                f"{avg_tokens:.0f} | {vram_str} | ${avg_cost:.5f} |"
            )
        else:
            lines.append(
                f"| {env} | {obs_mode} | {ctrl_mode} | {model_label} | "
                f"{sr:.0f}% ({n_ok}/{n}) | "
                f"{avg_turns:.1f} | {avg_time:.2f} | {avg_tokens:.0f} | ${avg_cost:.5f} |"
            )
    return "\n".join(lines)


def save_results(results: list[EpisodeResult], output_path: Path | None = None) -> Path:
    """Persist raw episode results to JSON."""
    if output_path is None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = RESULTS_DIR / f"benchmark_{stamp}.json"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [r.to_dict() for r in results]
    output_path.write_text(json.dumps(payload, indent=2))
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark efficient LLM robot control stacks.")
    parser.add_argument("--envs", nargs="+", default=["Lift"], choices=["Lift", "Stack", "PickPlaceCan", "NutAssemblyRound"])
    parser.add_argument("--obs-modes", nargs="+", default=["text", "vision"], choices=["text", "vision", "vision_tools"])
    parser.add_argument(
        "--control-modes",
        nargs="+",
        default=["direct", "keypose", "skills"],
        choices=["direct", "keypose", "skills"],
    )
    parser.add_argument("--models", nargs="+", default=["gemini-3.5-flash-lite"])
    parser.add_argument("--thinking-level", default="low", choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Explicit seed list (overrides --episodes).")
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--tool-mode", default="auto", choices=["auto", "native", "json"])
    parser.add_argument("--base-url", default=None, help="Override endpoint URL for local/ or vllm/ models.")
    parser.add_argument("--loop-steps", nargs="+", type=int, default=None, help="Recurrent loop steps for hf/ looped models.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Optional max output tokens per turn.")
    parser.add_argument(
        "--enable-thinking",
        default="auto",
        choices=["auto", "true", "false"],
        help="Toggle chat-template thinking mode on local/vllm/hf models.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Explicit JSON output file path.")
    parser.add_argument("--resume", action="store_true", help="Skip non-error episodes already present in --output.")
    parser.add_argument("--save-videos", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    enable_thinking = None if args.enable_thinking == "auto" else (args.enable_thinking == "true")
    if args.output is not None:
        out_file = args.output
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file = RESULTS_DIR / f"benchmark_{stamp}.json"

    all_results = run_sweep(
        envs=args.envs,
        obs_modes=args.obs_modes,
        control_modes=args.control_modes,
        models=args.models,
        n_episodes=args.episodes,
        seeds=args.seeds,
        max_turns=args.max_turns,
        thinking_level=args.thinking_level,
        temperature=args.temperature,
        tool_mode=args.tool_mode,
        base_url=args.base_url,
        loop_steps_list=args.loop_steps,
        max_tokens=args.max_tokens,
        enable_thinking=enable_thinking,
        save_videos=args.save_videos,
        output_path=out_file,
        resume=args.resume,
    )
    save_results(all_results, output_path=out_file)
    print(f"\nSaved raw results to {out_file}\n")
    print(format_summary_table(all_results))
