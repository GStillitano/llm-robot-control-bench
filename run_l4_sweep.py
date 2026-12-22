"""Sequential single-GPU (24 GB L4) orchestrator for the focused 4-architecture RUA sweep.

Starts one local model server at a time, runs `benchmark.run_sweep(..., resume=True)`,
stops the server to release VRAM, and advances to the next architecture.

Example:
  MUJOCO_GL=osmesa python3 run_l4_sweep.py \\
    --presets dense-qwen3-vl-4b moe-gemma4-26b-a4b looped-inkling2-mini hybrid-nemotron3-nano \\
    --envs Lift Stack --obs-modes text --control-modes direct keypose skills --episodes 3
"""

import argparse
from pathlib import Path
import time

from agent import clear_hf_cache
from benchmark import RESULTS_DIR, format_summary_table, load_existing_results, run_sweep, save_results
from config import LOCAL_MODEL_PRESETS
from serve_local import build_llama_server_cmd, start_preset_server, stop_server

DEFAULT_CORE_PRESETS = [
    "dense-qwen3.8-27b",
    "moe-gemma4-26b-a4b",
    "looped-inkling2-mini",
    "hybrid-nemotron3-nano",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run focused multi-architecture RUA sweep on a single 24 GB L4 GPU.")
    parser.add_argument(
        "--presets",
        nargs="+",
        default=DEFAULT_CORE_PRESETS,
        choices=sorted(LOCAL_MODEL_PRESETS),
        help="Presets to benchmark sequentially.",
    )
    parser.add_argument("--envs", nargs="+", default=["Stack", "PickPlaceCan", "NutAssemblyRound"], choices=["Lift", "Stack", "PickPlaceCan", "NutAssemblyRound"])
    parser.add_argument("--obs-modes", nargs="+", default=["text"], choices=["text", "vision", "vision_tools"])
    parser.add_argument(
        "--control-modes",
        nargs="+",
        default=["direct", "keypose", "skills"],
        choices=["direct", "keypose", "skills"],
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--tool-mode", default="auto", choices=["auto", "native", "json"])
    parser.add_argument("--enable-thinking", default="auto", choices=["auto", "true", "false"])
    parser.add_argument("--loop-steps", nargs="+", type=int, default=None, help="Loop steps for hf/ looped presets.")
    parser.add_argument("--llama-server-bin", default="llama-server")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--ctx-size", type=int, default=None, help="Override context length for all llama-server presets.")
    parser.add_argument("--kv-quant", default="q8_0", help="KV cache quantization for llama-server (default: q8_0).")
    parser.add_argument("--server-timeout", type=float, default=900.0, help="Seconds to wait for model download + startup.")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "l4_arch_sweep.json")
    parser.add_argument("--log-dir", type=Path, default=Path(__file__).parent / "outputs" / "server_logs")
    parser.add_argument("--save-videos", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without launching servers.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enable_thinking = None if args.enable_thinking == "auto" else (args.enable_thinking == "true")

    for preset_id in args.presets:
        preset = LOCAL_MODEL_PRESETS[preset_id]
        active_obs = [m for m in args.obs_modes if m == "text" or preset.supports_vision]
        if not active_obs:
            print(f"[skip] {preset_id} is text-only and --obs-modes={args.obs_modes}", flush=True)
            continue

        print(f"\n=== Preset: {preset_id} ({preset.arch_family} | {preset.display_name}) ===", flush=True)
        if preset.notes:
            print(f"    Notes: {preset.notes}", flush=True)

        if preset.backend == "hf":
            model_name = f"hf/{preset_id}"
            if args.dry_run:
                print(f"  [dry-run] hf in-process: model={model_name}, obs={active_obs}, loop_steps={args.loop_steps}")
                continue
            try:
                run_sweep(
                    envs=args.envs,
                    obs_modes=active_obs,
                    control_modes=args.control_modes,
                    models=[model_name],
                    n_episodes=args.episodes,
                    seeds=args.seeds,
                    max_turns=args.max_turns,
                    temperature=args.temperature,
                    tool_mode=args.tool_mode,
                    loop_steps_list=args.loop_steps,
                    max_tokens=args.max_tokens,
                    enable_thinking=enable_thinking,
                    save_videos=args.save_videos,
                    output_path=args.output,
                    resume=True,
                )
            finally:
                clear_hf_cache()
            continue

        need_vision = any(m in ("vision", "vision_tools") for m in active_obs)
        if args.dry_run:
            cmd = build_llama_server_cmd(
                preset=preset,
                llama_server_bin=args.llama_server_bin,
                port=args.port,
                ctx_size=args.ctx_size,
                enable_vision=need_vision,
                kv_quant=args.kv_quant,
            )
            print(f"  [dry-run] server: {' '.join(cmd)}")
            print(f"  [dry-run] sweep:  model=local/{preset_id}, obs={active_obs}, envs={args.envs}, ctrl={args.control_modes}")
            continue

        proc = None
        try:
            proc, base_url = start_preset_server(
                preset_id=preset_id,
                llama_server_bin=args.llama_server_bin,
                port=args.port,
                ctx_size=args.ctx_size,
                enable_vision=need_vision,
                kv_quant=args.kv_quant,
                log_path=args.log_dir / f"{preset_id}.log",
                timeout_s=args.server_timeout,
            )
            run_sweep(
                envs=args.envs,
                obs_modes=active_obs,
                control_modes=args.control_modes,
                models=[f"local/{preset_id}"],
                n_episodes=args.episodes,
                seeds=args.seeds,
                max_turns=args.max_turns,
                temperature=args.temperature,
                tool_mode=args.tool_mode,
                base_url=base_url,
                max_tokens=args.max_tokens,
                enable_thinking=enable_thinking,
                save_videos=args.save_videos,
                output_path=args.output,
                resume=True,
            )
        finally:
            stop_server(proc)
            time.sleep(2.0)

    if not args.dry_run and args.output.exists():
        results = load_existing_results(args.output)
        save_results(results, output_path=args.output)
        print(f"\nAll presets complete. Combined results saved to {args.output}\n")
        print(format_summary_table(results))


if __name__ == "__main__":
    main()
