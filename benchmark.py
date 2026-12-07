"""Multi-seed benchmark runner comparing observation modes, control abstractions, and model sizes.

Reports task success rate alongside wall-clock time, turns, token usage, and estimated API cost.
"""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path

from agent import run_episode
from config import EpisodeResult, ExperimentConfig

RESULTS_DIR = Path(__file__).parent / "results"


def run_sweep(
    envs: list[str],
    obs_modes: list[str],
    control_modes: list[str],
    models: list[str],
    n_episodes: int = 5,
    max_turns: int = 15,
    thinking_level: str = "low",
    save_videos: bool = False,
    output_path: Path | None = None,
) -> list[EpisodeResult]:
    """Run all combinations of (env, obs_mode, control_mode, model) across `n_episodes` seeds."""
    all_results: list[EpisodeResult] = []
    for env in envs:
        for obs_mode in obs_modes:
            for control_mode in control_modes:
                for model in models:
                    for seed in range(n_episodes):
                        cfg = ExperimentConfig(
                            env_name=env,
                            obs_mode=obs_mode,
                            control_mode=control_mode,
                            model=model,
                            thinking_level=thinking_level,
                            max_turns=max_turns,
                            save_video=save_videos,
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
                            )
                        all_results.append(result)
                        if output_path is not None:
                            save_results(all_results, output_path=output_path)
                        status = "OK" if result.success else (f"ERR({result.error})" if result.error else "FAIL")
                        print(
                            f"[{env} | {obs_mode} | {control_mode} | {model} | s{seed}] "
                            f"{status} | turns={result.turns} | time={result.wall_clock_s:.2f}s "
                            f"| tokens={result.input_tokens + result.output_tokens} "
                            f"| cost=${result.estimated_cost_usd:.5f}",
                            flush=True,
                        )
    return all_results
                        

def format_summary_table(results: list[EpisodeResult]) -> str:
    """Aggregate EpisodeResults by (env, obs_mode, control_mode, model) into a Markdown table."""
    groups: dict[tuple[str, str, str, str], list[EpisodeResult]] = defaultdict(list)
    for r in results:
        key = (r.env_name, r.obs_mode, r.control_mode, r.model)
        groups[key].append(r)

    lines = [
        "| Task | Obs Mode | Control Mode | Model | Success Rate | Avg Turns | Avg Wall-Clock (s) | Avg Tokens | Avg Cost ($) |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (env, obs_mode, ctrl_mode, model), items in groups.items():
        n = len(items)
        n_ok = sum(r.success for r in items)
        sr = 100.0 * n_ok / n
        avg_turns = sum(r.turns for r in items) / n
        avg_time = sum(r.wall_clock_s for r in items) / n
        avg_tokens = sum(r.input_tokens + r.output_tokens for r in items) / n
        avg_cost = sum(r.estimated_cost_usd for r in items) / n
        lines.append(
            f"| {env} | {obs_mode} | {ctrl_mode} | {model} | "
            f"{sr:.0f}% ({n_ok}/{n}) | "
            f"{avg_turns:.1f} | {avg_time:.2f} | {avg_tokens:.0f} | ${avg_cost:.5f} |"
        )
    return "\n".join(lines)


def save_results(results: list[EpisodeResult], output_path: Path | None = None) -> Path:
    """Persist raw episode results to JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = RESULTS_DIR / f"benchmark_{stamp}.json"
    payload = [r.to_dict() for r in results]
    output_path.write_text(json.dumps(payload, indent=2))
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark efficient LLM robot control stacks.")
    parser.add_argument("--envs", nargs="+", default=["Lift"], choices=["Lift", "Stack", "PickPlaceCan"])
    parser.add_argument("--obs-modes", nargs="+", default=["text", "vision"], choices=["text", "vision"])
    parser.add_argument(
        "--control-modes",
        nargs="+",
        default=["direct", "keypose", "skills"],
        choices=["direct", "keypose", "skills"],
    )
    parser.add_argument("--models", nargs="+", default=["gemini-3.5-flash-lite"])
    parser.add_argument("--thinking-level", default="low", choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--save-videos", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = RESULTS_DIR / f"benchmark_{stamp}.json"
    all_results = run_sweep(
        envs=args.envs,
        obs_modes=args.obs_modes,
        control_modes=args.control_modes,
        models=args.models,
        n_episodes=args.episodes,
        max_turns=args.max_turns,
        thinking_level=args.thinking_level,
        save_videos=args.save_videos,
        output_path=out_file,
    )
    save_results(all_results, output_path=out_file)
    print(f"\nSaved raw results to {out_file}\n")
    print(format_summary_table(all_results))
