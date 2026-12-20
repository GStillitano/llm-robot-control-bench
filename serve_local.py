"""Local model server launcher for the focused L4 (24 GB VRAM) architecture sweep.

Manages `llama-server` (llama.cpp) or `vllm serve` processes for the presets defined in
`config.LOCAL_MODEL_PRESETS` and waits for `/health` or `/v1/models` readiness.

Example:
  python3 serve_local.py --list
  python3 serve_local.py --preset moe-gemma4-26b-a4b --dry-run
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
import urllib.request

from config import LOCAL_MODEL_PRESETS, LocalModelPreset


def build_llama_server_cmd(
    preset: LocalModelPreset,
    llama_server_bin: str = "llama-server",
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int | None = None,
    enable_vision: bool = True,
    kv_quant: str = "q8_0",
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build a llama-server CLI command tuned for a single 24 GB NVIDIA L4 GPU."""
    cmd = [
        llama_server_bin,
        "-hf",
        preset.hf_repo,
        "--alias",
        preset.preset_id,
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        "99",
        "-fa",
        "on",
        "-c",
        str(ctx_size or preset.ctx_size),
        "--jinja",
    ]
    if kv_quant:
        cmd.extend(["-ctk", kv_quant, "-ctv", kv_quant])
    if not enable_vision and preset.supports_vision:
        cmd.append("--no-mmproj")
    if preset.extra_server_args:
        cmd.extend(preset.extra_server_args)
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def wait_for_server(
    base_url: str = "http://127.0.0.1:8080",
    proc: subprocess.Popen | None = None,
    timeout_s: float = 600.0,
    poll_interval_s: float = 2.0,
) -> None:
    """Block until a local OpenAI-compatible server responds to /health or /v1/models."""
    clean = base_url.rstrip("/")
    probes = [f"{clean}/health", f"{clean}/v1/models"]
    deadline = time.perf_counter() + timeout_s
    last_err = ""

    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server process exited early with code {proc.returncode}.")
        for url in probes:
            try:
                with urllib.request.urlopen(url, timeout=3.0) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = str(exc)
        time.sleep(poll_interval_s)

    raise TimeoutError(f"Timed out waiting {timeout_s:.0f}s for server at {base_url} (last error: {last_err})")


def start_preset_server(
    preset_id: str,
    llama_server_bin: str = "llama-server",
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int | None = None,
    enable_vision: bool = True,
    kv_quant: str = "q8_0",
    log_path: Path | None = None,
    extra_args: list[str] | None = None,
    timeout_s: float = 600.0,
) -> tuple[subprocess.Popen, str]:
    """Start `llama-server` for a preset and wait until it is ready to serve requests."""
    if preset_id not in LOCAL_MODEL_PRESETS:
        raise KeyError(f"Unknown preset '{preset_id}'. Available: {sorted(LOCAL_MODEL_PRESETS)}")
    preset = LOCAL_MODEL_PRESETS[preset_id]
    if preset.backend != "llama_server":
        raise ValueError(
            f"Preset '{preset_id}' uses backend='{preset.backend}', not 'llama_server'. "
            f"Run it directly with --models hf/{preset_id}."
        )

    resolved_bin = shutil.which(llama_server_bin) or llama_server_bin
    cmd = build_llama_server_cmd(
        preset=preset,
        llama_server_bin=resolved_bin,
        host=host,
        port=port,
        ctx_size=ctx_size,
        enable_vision=enable_vision,
        kv_quant=kv_quant,
        extra_args=extra_args,
    )
    print(f"[serve_local] Starting {preset.display_name} ({preset.arch_family}):\n  {' '.join(cmd)}", flush=True)

    log_file = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = open(log_path, "w", encoding="utf-8")

    proc = subprocess.Popen(
        cmd,
        stdout=log_file if log_file is not None else subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    base_url = f"http://{host}:{port}"
    try:
        wait_for_server(base_url=base_url, proc=proc, timeout_s=timeout_s)
    except Exception:
        stop_server(proc)
        if log_file is not None:
            log_file.close()
            tail = log_path.read_text(errors="ignore").splitlines()[-30:]
            print("\n--- Server log tail ---\n" + "\n".join(tail), flush=True)
        raise

    if log_file is not None:
        log_file.close()
    print(f"[serve_local] Ready at {base_url}", flush=True)
    return proc, base_url


def stop_server(proc: subprocess.Popen | None, grace_s: float = 10.0) -> None:
    """Gracefully terminate a local server subprocess so GPU VRAM is released."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def format_preset_table() -> str:
    lines = [
        "| Preset ID | Architecture | Model | Total / Active | Vision | Default Tool Mode | Backend |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for p in LOCAL_MODEL_PRESETS.values():
        vis = "yes" if p.supports_vision else "text-only"
        lines.append(
            f"| `{p.preset_id}` | {p.arch_family} | `{p.display_name}` | "
            f"{p.total_params_b:.1f}B / {p.active_params_b:.1f}B | {vis} | `{p.default_tool_mode}` | `{p.backend}` |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect or launch local L4 model presets.")
    parser.add_argument("--list", action="store_true", help="Print the focused L4 model table and exit.")
    parser.add_argument("--preset", choices=sorted(LOCAL_MODEL_PRESETS), help="Preset ID to launch.")
    parser.add_argument("--llama-server-bin", default="llama-server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ctx-size", type=int, default=None)
    parser.add_argument("--no-vision", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without launching.")
    args = parser.parse_args()

    if args.list or not args.preset:
        print(format_preset_table())
    else:
        preset = LOCAL_MODEL_PRESETS[args.preset]
        if preset.backend != "llama_server":
            print(f"Preset '{args.preset}' uses in-process Hugging Face backend: --models hf/{args.preset}")
        elif args.dry_run:
            cmd = build_llama_server_cmd(
                preset,
                llama_server_bin=args.llama_server_bin,
                host=args.host,
                port=args.port,
                ctx_size=args.ctx_size,
                enable_vision=not args.no_vision,
            )
            print(" ".join(cmd))
        else:
            proc, _ = start_preset_server(
                args.preset,
                llama_server_bin=args.llama_server_bin,
                host=args.host,
                port=args.port,
                ctx_size=args.ctx_size,
                enable_vision=not args.no_vision,
            )
            try:
                proc.wait()
            except KeyboardInterrupt:
                stop_server(proc)
