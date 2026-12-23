"""Generate CaP-X / LLM-LIBERO style plots and compact Markdown tables from results/*.json.

Usage:
  python3 plot_results.py results/benchmark_*.json
  python3 plot_results.py results/l4_sweep.json --out-dir assets/l4
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from config import LOCAL_MODEL_PRESETS

ASSETS_DIR = Path(__file__).parent / "assets"

CTRL_ORDER = ["direct", "keypose", "skills"]

SHORT_NAMES = {
    "groq/openai/gpt-oss-20b": "gpt-oss-20b",
    "groq/qwen/qwen3.8-27b": "qwen3.8-27b",
    "groq/openai/gpt-oss-120b": "gpt-oss-120b",
    "gemini-3.5-flash-lite": "gemini-3.5-flash-lite",
    "local/dense-qwen3.8-27b": "Qwen3.8-27B (Dense)",
    "local/dense-qwen3-vl-4b": "Qwen3-VL-4B (Dense)",
    "local/moe-gemma4-26b-a4b": "Gemma-4-26B-A4B (MoE)",
    "local/looped-inkling2-mini": "Inkling-2-Mini (Looped MoE)",
    "local/hybrid-nemotron3-nano": "Nemotron-3-Nano (Hybrid SSM)",
    "hf/looped-ouro-2.6b": "Ouro-2.6B (Looped)",
}

MODEL_ORDER = [
    "groq/openai/gpt-oss-20b",
    "groq/qwen/qwen3.8-27b",
    "groq/openai/gpt-oss-120b",
    "gemini-3.5-flash-lite",
    "local/dense-qwen3.8-27b",
    "local/dense-qwen3-vl-4b",
    "local/moe-gemma4-26b-a4b",
    "local/looped-inkling2-mini",
    "local/hybrid-nemotron3-nano",
    "hf/looped-ouro-2.6b",
]

MODEL_COLORS = {
    "groq/openai/gpt-oss-20b": "#2a9d8f",
    "groq/qwen/qwen3.8-27b": "#e76f51",
    "groq/openai/gpt-oss-120b": "#264653",
    "gemini-3.5-flash-lite": "#e9a020",
    "local/dense-qwen3.8-27b": "#1d3557",
    "local/dense-qwen3-vl-4b": "#457b9d",
    "local/moe-gemma4-26b-a4b": "#2a9d8f",
    "local/looped-inkling2-mini": "#e76f51",
    "local/hybrid-nemotron3-nano": "#7b2cbf",
    "hf/looped-ouro-2.6b": "#e9a020",
}

FALLBACK_PALETTE = [
    "#1d3557",
    "#457b9d",
    "#2a9d8f",
    "#e76f51",
    "#f4a261",
    "#7b2cbf",
    "#3a86ff",
    "#d62828",
]


def _model_label(r: dict) -> str:
    base = r["model"]
    k = r.get("loop_steps")
    return f"{base}@k={k}" if k is not None else base


def _short_name(model_key: str) -> str:
    if model_key in SHORT_NAMES:
        return SHORT_NAMES[model_key]
    if "@k=" in model_key:
        base, suffix = model_key.split("@k=", 1)
        return f"{_short_name(base)} (k={suffix})"
    for prefix in ("local/", "vllm/", "hf/", "ollama/", "groq/", "openrouter/"):
        if model_key.startswith(prefix):
            stripped = model_key[len(prefix):]
            if stripped in LOCAL_MODEL_PRESETS:
                p = LOCAL_MODEL_PRESETS[stripped]
                return f"{p.display_name} ({p.arch_family})"
            return stripped
    return model_key


def _model_color(model_key: str, idx: int) -> str:
    if model_key in MODEL_COLORS:
        return MODEL_COLORS[model_key]
    base = model_key.split("@k=", 1)[0]
    if base in MODEL_COLORS:
        return MODEL_COLORS[base]
    return FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)]


def _ordered_models(present: set[str]) -> list[str]:
    ordered = [m for m in MODEL_ORDER if m in present]
    extras = sorted(m for m in present if m not in ordered)
    return ordered + extras


def load_records(paths: list[str]) -> list[dict]:
    """Load and deduplicate valid (non-error) episode records across JSON files (latest wins)."""
    dedup: dict[tuple, dict] = {}
    skipped_errors = 0
    for p in paths:
        for r in json.loads(Path(p).read_text()):
            if r.get("error"):
                skipped_errors += 1
                continue
            key = (r["env_name"], r["obs_mode"], r["control_mode"], _model_label(r), r["seed"])
            dedup[key] = r
    if skipped_errors:
        print(f"Note: excluded {skipped_errors} error episodes from aggregation/plots.")
    return list(dedup.values())


def aggregate_per_task(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["env_name"], r["obs_mode"], r["control_mode"], _model_label(r))].append(r)

    rows = []
    for (env, obs, ctrl, model), items in sorted(groups.items()):
        n = len(items)
        n_ok = sum(bool(r["success"]) for r in items)
        llm_vals = [r["llm_latency_s"] for r in items if r.get("llm_latency_s") is not None]
        tps_vals = [r["tokens_per_s"] for r in items if r.get("tokens_per_s") is not None]
        vram_vals = [r["peak_vram_mb"] for r in items if r.get("peak_vram_mb") is not None]
        rows.append({
            "env": env,
            "obs": obs,
            "ctrl": ctrl,
            "model": model,
            "n": n,
            "n_ok": n_ok,
            "sr": 100.0 * n_ok / n,
            "turns": float(np.mean([r["turns"] for r in items])),
            "time": float(np.mean([r["wall_clock_s"] for r in items])),
            "llm_time": float(np.mean(llm_vals)) if llm_vals else float(np.mean([r["wall_clock_s"] for r in items])),
            "tps": float(np.mean(tps_vals)) if tps_vals else None,
            "vram": float(np.max(vram_vals)) if vram_vals else None,
            "tokens": float(np.mean([r["input_tokens"] + r["output_tokens"] for r in items])),
            "cost": float(np.mean([r["estimated_cost_usd"] for r in items])),
        })
    return rows


def aggregate_across_tasks(records: list[dict], obs_mode: str = "text") -> dict[tuple[str, str], dict]:
    """Aggregate metrics across all tasks for each (model, control_mode)."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        if r["obs_mode"] == obs_mode:
            groups[(_model_label(r), r["control_mode"])].append(r)

    summary = {}
    for key, items in groups.items():
        n = len(items)
        n_ok = sum(bool(r["success"]) for r in items)
        llm_vals = [r["llm_latency_s"] for r in items if r.get("llm_latency_s") is not None]
        tps_vals = [r["tokens_per_s"] for r in items if r.get("tokens_per_s") is not None]
        vram_vals = [r["peak_vram_mb"] for r in items if r.get("peak_vram_mb") is not None]
        summary[key] = {
            "n": n,
            "n_ok": n_ok,
            "sr": 100.0 * n_ok / n,
            "turns": float(np.mean([r["turns"] for r in items])),
            "time": float(np.mean([r["wall_clock_s"] for r in items])),
            "llm_time": float(np.mean(llm_vals)) if llm_vals else float(np.mean([r["wall_clock_s"] for r in items])),
            "tps": float(np.mean(tps_vals)) if tps_vals else None,
            "vram": float(np.max(vram_vals)) if vram_vals else None,
            "tokens": float(np.mean([r["input_tokens"] + r["output_tokens"] for r in items])),
            "cost": float(np.mean([r["estimated_cost_usd"] for r in items])),
            "tasks": sorted({r["env_name"] for r in items}),
        }
    return summary


def plot_abstraction_scaling(records: list[dict], out_path: Path) -> None:
    """CaP-X Fig. 3 style: connected lines per model across direct -> keypose -> skills."""
    summary = aggregate_across_tasks(records, obs_mode="text")
    if not summary:
        return
    models = _ordered_models({m for (m, _) in summary})
    all_tasks = sorted({r["env_name"] for r in records if r["obs_mode"] == "text"})

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    x_pos = np.arange(len(CTRL_ORDER))
    sr_offsets = np.linspace(-1.4, 1.4, len(models)) if len(models) > 1 else [0.0]
    markers = ["o", "s", "^", "D", "P", "X"]

    for idx_m, model in enumerate(models):
        color = _model_color(model, idx_m)
        label = _short_name(model)
        marker = markers[idx_m % len(markers)]
        incomplete = any(
            (model, c) in summary and len(summary[(model, c)]["tasks"]) < len(all_tasks)
            for c in CTRL_ORDER
        )
        if incomplete:
            label += "*"
        xs, srs, toks = [], [], []
        for idx, ctrl in enumerate(CTRL_ORDER):
            if (model, ctrl) in summary:
                xs.append(idx)
                srs.append(summary[(model, ctrl)]["sr"] + sr_offsets[idx_m])
                toks.append(max(summary[(model, ctrl)]["tokens"], 1.0))
        ls = "--" if incomplete else "-"
        axes[0].plot(xs, srs, marker=marker, linestyle=ls, linewidth=2.1, markersize=7.2, color=color, label=label, alpha=0.92)
        axes[1].plot(xs, toks, marker=marker, linestyle=ls, linewidth=2.1, markersize=7.2, color=color, label=label, alpha=0.92)

    axes[0].set_title("Success Rate vs. Control Abstraction", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Mean Success Rate (%)", fontsize=10)
    axes[0].set_ylim(-5, 110)

    axes[1].set_title("Token Usage vs. Control Abstraction (log scale)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Mean Tokens / Episode", fontsize=10)
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:g}"))
    axes[1].yaxis.set_minor_formatter(mticker.NullFormatter())

    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["direct\n(move_ee)", "keypose\n(move_to_pose)", "skills\n(pick / place)"], fontsize=9)
        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    ncol = min(len(models), 4)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=8.8)
    plt.tight_layout(rect=[0, 0.10, 1, 0.98])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def _plot_pareto_pair(
    records: list[dict],
    out_path: Path,
    right_key: str,
    right_label: str,
    title: str,
    right_is_usd: bool = False,
) -> None:
    """Plot Success Rate vs. Tokens (left) and Success Rate vs. Cost or Latency (right)."""
    summary = aggregate_across_tasks(records, obs_mode="text")
    if not summary:
        return
    models = _ordered_models({m for (m, _) in summary})
    all_tasks = sorted({r["env_name"] for r in records if r["obs_mode"] == "text"})

    all_srs = [summary[(m, c)]["sr"] for m in models for c in CTRL_ORDER if (m, c) in summary]
    if not all_srs:
        return
    y_min = max(0, int(min(all_srs) // 10) * 10 - 8)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)
    fill_styles = {"direct": "none", "keypose": "left", "skills": "full"}
    sr_offsets = np.linspace(-1.8, 1.8, len(models)) if len(models) > 1 else [0.0]

    for ax, x_key, x_label in [
        (axes[0], "tokens", "Mean Tokens per Episode (log scale)  [lower is more efficient]"),
        (axes[1], right_key, right_label),
    ]:
        for idx_m, model in enumerate(models):
            color = _model_color(model, idx_m)
            pts = [(c, summary[(model, c)]) for c in CTRL_ORDER if (model, c) in summary]
            incomplete = any(len(d["tasks"]) < len(all_tasks) for _, d in pts)
            xs = [max(d[x_key], 1e-6) for _, d in pts]
            ys = [d["sr"] + sr_offsets[idx_m] for _, d in pts]

            ax.plot(xs, ys, color=color, linestyle="--" if incomplete else "-", linewidth=2.0, alpha=0.88, zorder=2)
            for ctrl, d in pts:
                ax.plot(
                    max(d[x_key], 1e-6),
                    d["sr"] + sr_offsets[idx_m],
                    marker="o",
                    markersize=8.0,
                    color=color,
                    markerfacecolor=color if ctrl != "direct" else "white",
                    markerfacecoloralt="white",
                    fillstyle=fill_styles[ctrl],
                    markeredgewidth=1.6,
                    zorder=3,
                )

        ax.set_xscale("log")
        ax.set_xlabel(x_label, fontsize=9.5)
        ax.set_ylim(y_min, 106)
        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())

    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:g}"))
    if right_is_usd:
        axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:g}"))
    else:
        axes[1].set_xticks([1, 2, 5, 10, 20, 30, 50, 100, 200, 500])
        axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}s" if v >= 1 else f"{v:g}s"))
        all_rx = [max(summary[(m, c)][right_key], 1e-6) for m in models for c in CTRL_ORDER if (m, c) in summary]
        if all_rx:
            axes[1].set_xlim(min(all_rx) * 0.8, max(all_rx) * 1.25)

    axes[0].set_ylabel("Mean Task Success Rate (%)", fontsize=10)
    fig.suptitle(title, fontsize=12, fontweight="bold")

    model_handles = []
    for idx_m, m in enumerate(models):
        inc = any((m, c) in summary and len(summary[(m, c)]["tasks"]) < len(all_tasks) for c in CTRL_ORDER)
        lbl = _short_name(m) + ("*" if inc else "")
        model_handles.append(
            plt.Line2D([0], [0], color=_model_color(m, idx_m), linestyle="--" if inc else "-", linewidth=2.5, label=lbl)
        )
    present_ctrls = {c for (_, c) in summary}
    all_ctrl_handles = [
        ("direct", plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#333", markerfacecolor="white", markersize=8.5, markeredgewidth=1.6, label="direct")),
        ("keypose", plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#333", markerfacecolor="#333", markerfacecoloralt="white", fillstyle="left", markersize=8.5, markeredgewidth=1.6, label="keypose")),
        ("skills", plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#333", markerfacecolor="#333", markersize=8.5, markeredgewidth=1.6, label="skills")),
    ]
    ctrl_handles = [h for c, h in all_ctrl_handles if c in present_ctrls]
    fig.legend(handles=model_handles + ctrl_handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    plt.tight_layout(rect=[0, 0.14, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_cost_vs_success(records: list[dict], out_path: Path) -> None:
    """Plot Success Rate vs. Tokens and Cost when paid API models are present."""
    if not any(r.get("estimated_cost_usd", 0.0) > 0 for r in records if r["obs_mode"] == "text"):
        return
    _plot_pareto_pair(
        records,
        out_path=out_path,
        right_key="cost",
        right_label="Mean Cost per Episode (USD, log scale)  [lower is cheaper]",
        title="Success Rate vs. Tokens and Cost Across Control Modes (Text State)",
        right_is_usd=True,
    )


def plot_latency_vs_success(records: list[dict], out_path: Path) -> None:
    """Plot Success Rate vs. Tokens and LLM Latency (ideal for same-GPU L4 architecture sweeps)."""
    _plot_pareto_pair(
        records,
        out_path=out_path,
        right_key="llm_time",
        right_label="Mean LLM Latency per Episode (s, log scale)  [lower is faster]",
        title="Success Rate vs. Tokens and Latency Across Control Modes (Text State)",
        right_is_usd=False,
    )


def plot_text_vs_vision(rows: list[dict], out_path: Path) -> None:
    """Compare text vs. vision observation modes for any model evaluated on both."""
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)

    paired_models = [
        m for m, m_rows in by_model.items()
        if {"text", "vision"}.issubset({r["obs"] for r in m_rows})
    ]
    if not paired_models:
        return

    target_model = "gemini-3.5-flash-lite" if "gemini-3.5-flash-lite" in paired_models else sorted(paired_models)[0]
    m_rows = by_model[target_model]
    envs = sorted({r["env"] for r in m_rows})
    use_cost = any(r["cost"] > 0 for r in m_rows)

    labels, text_sr, vis_sr, text_eff, vis_eff = [], [], [], [], []
    for env in envs:
        for ctrl in CTRL_ORDER:
            t_m = [r for r in m_rows if r["env"] == env and r["ctrl"] == ctrl and r["obs"] == "text"]
            v_m = [r for r in m_rows if r["env"] == env and r["ctrl"] == ctrl and r["obs"] == "vision"]
            if t_m and v_m:
                labels.append(f"{env}\n{ctrl}")
                text_sr.append(t_m[0]["sr"])
                vis_sr.append(v_m[0]["sr"])
                if use_cost:
                    text_eff.append(max(t_m[0]["cost"], 1e-6))
                    vis_eff.append(max(v_m[0]["cost"], 1e-6))
                else:
                    text_eff.append(max(t_m[0]["tokens"], 1.0))
                    vis_eff.append(max(v_m[0]["tokens"], 1.0))

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    axes[0].bar(x - width / 2, text_sr, width, label="text (3D state)", color="#2a9d8f")
    axes[0].bar(x + width / 2, vis_sr, width, label="vision (front + wrist RGB)", color="#e76f51")
    axes[0].set_title(f"Success Rate: Text vs. Vision ({_short_name(target_model)})", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_ylim(0, 115)

    axes[1].bar(x - width / 2, text_eff, width, label="text (3D state)", color="#2a9d8f")
    axes[1].bar(x + width / 2, vis_eff, width, label="vision (front + wrist RGB)", color="#e76f51")
    axes[1].set_yscale("log")
    if use_cost:
        axes[1].set_ylim(1e-4, 0.15)
        axes[1].set_title("Avg Cost per Episode (log scale): Text vs. Vision", fontsize=10.5, fontweight="bold")
        axes[1].set_ylabel("Estimated Cost (USD, log scale)")
    else:
        axes[1].set_title("Avg Tokens per Episode (log scale): Text vs. Vision", fontsize=10.5, fontweight="bold")
        axes[1].set_ylabel("Tokens / Episode (log scale)")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8.5, frameon=False)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def print_compact_tables(records: list[dict], rows: list[dict]) -> None:
    """Print compact tasks-as-columns leaderboard + compact text-vs-vision table."""
    text_rows = [r for r in rows if r["obs"] == "text"]
    if text_rows:
        envs = sorted({r["env"] for r in text_rows})
        summary = aggregate_across_tasks(records, obs_mode="text")
        lookup = {(r["model"], r["ctrl"], r["env"]): r for r in text_rows}
        has_local = any(s["tps"] is not None or s["vram"] is not None for s in summary.values())

        print("\n### Compact Leaderboard (Text State — Tasks as Columns)")
        task_cols = " | ".join(envs)
        sep_cols = " | ".join(["---:" for _ in envs])
        if has_local:
            print(f"| Model | Control | {task_cols} | Avg SR | Avg Turns | Avg LLM (s) | Tok/s | Avg Tokens | Peak VRAM (MB) |")
            print(f"| :--- | :--- | {sep_cols} | ---: | ---: | ---: | ---: | ---: | ---: |")
        else:
            print(f"| Model | Control | {task_cols} | Avg SR | Avg Turns | Avg Time (s) | Avg Cost ($) |")
            print(f"| :--- | :--- | {sep_cols} | ---: | ---: | ---: | ---: |")

        ordered_keys = sorted(
            summary.keys(),
            key=lambda k: (-summary[k]["sr"], summary[k]["llm_time"], summary[k]["cost"]),
        )
        for model, ctrl in ordered_keys:
            s = summary[(model, ctrl)]
            name = _short_name(model)
            per_task = []
            for env in envs:
                cell = lookup.get((model, ctrl, env))
                per_task.append(f"{cell['sr']:.0f}%" if cell else "—")
            if has_local:
                tps_str = f"{s['tps']:.1f}" if s["tps"] is not None else "—"
                vram_str = f"{s['vram']:.0f}" if s["vram"] is not None else "—"
                print(
                    f"| `{name}` | {ctrl} | {' | '.join(per_task)} | "
                    f"**{s['sr']:.0f}%** ({s['n_ok']}/{s['n']}) | {s['turns']:.1f} | {s['llm_time']:.2f} | "
                    f"{tps_str} | {s['tokens']:,.0f} | {vram_str} |"
                )
            else:
                print(
                    f"| `{name}` | {ctrl} | {' | '.join(per_task)} | "
                    f"**{s['sr']:.0f}%** ({s['n_ok']}/{s['n']}) | {s['turns']:.1f} | {s['time']:.2f} | ${s['cost']:.5f} |"
                )

    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    for model, m_rows in sorted(by_model.items()):
        if not {"text", "vision"}.issubset({r["obs"] for r in m_rows}):
            continue
        table = {(r["ctrl"], r["obs"], r["env"]): r for r in m_rows}
        print(f"\n### Compact Text vs. Vision Summary ({_short_name(model)})")
        print("| Control | Lift (Text vs. Vision) | Stack (Text vs. Vision) | Avg Tokens (Text vs. Vision) | Avg Time (s) (Text vs. Vision) |")
        print("| :--- | :---: | :---: | :---: | :---: |")
        for ctrl in CTRL_ORDER:
            lt, lv = table.get((ctrl, "text", "Lift")), table.get((ctrl, "vision", "Lift"))
            st, sv = table.get((ctrl, "text", "Stack")), table.get((ctrl, "vision", "Stack"))
            pairs = [(a, b) for a, b in ((lt, lv), (st, sv)) if a and b]
            if not pairs:
                continue
            l_str = f"{lt['sr']:.0f}% vs. {lv['sr']:.0f}%" if (lt and lv) else "—"
            s_str = f"{st['sr']:.0f}% vs. {sv['sr']:.0f}%" if (st and sv) else "—"
            t_tok = float(np.mean([a["tokens"] for a, _ in pairs]))
            v_tok = float(np.mean([b["tokens"] for _, b in pairs]))
            t_time = float(np.mean([a["llm_time"] for a, _ in pairs]))
            v_time = float(np.mean([b["llm_time"] for _, b in pairs]))
            print(f"| {ctrl} | {l_str} | {s_str} | {t_tok:,.0f} vs. {v_tok:,.0f} | {t_time:.2f} vs. {v_time:.2f} |")


def plot_modality_comparison(records: list[dict], out_path: Path) -> None:
    """3-way observation modality comparison: raw vision vs. vision_tools vs. oracle text."""
    obs_present = {r["obs_mode"] for r in records}
    if "vision_tools" not in obs_present:
        return

    models = _ordered_models({ _model_label(r) for r in records })
    if not models:
        return

    # Panel A: Stack | skills across raw vision, vision_tools, and text (3-way)
    # Panel B: Stack + PickPlaceCan | keypose & skills across text vs. vision_tools (SR & LLM latency)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    x = np.arange(len(models))
    width = 0.25
    obs_specs = [
        ("vision", "raw vision (RGB only)", "#e76f51"),
        ("vision_tools", "vision + RGB-D tool", "#2a9d8f"),
        ("text", "oracle 3D text", "#264653"),
    ]
    for idx_o, (obs_key, obs_lbl, color) in enumerate(obs_specs):
        vals = []
        for m in models:
            sub = [r for r in records if _model_label(r) == m and r["env_name"] == "Stack" and r["control_mode"] == "skills" and r["obs_mode"] == obs_key]
            vals.append(100.0 * sum(bool(r["success"]) for r in sub) / len(sub) if sub else 0.0)
        bars = axes[0].bar(x + (idx_o - 1) * width, vals, width, label=obs_lbl, color=color, alpha=0.92)
        for bar, v in zip(bars, vals):
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)

    axes[0].set_title("Stack | skills: Raw Vision vs. RGB-D Tool vs. Oracle Text", fontsize=10.5, fontweight="bold", pad=12)
    axes[0].set_ylabel("Success Rate (%)", fontsize=10)
    axes[0].set_ylim(0, 128)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([_short_name(m).replace(" (", "\n(") for m in models], fontsize=8.8)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(fontsize=8.2, frameon=False, loc="upper center", ncol=3, columnspacing=1.0, handletextpad=0.4)

    # Panel B: Overall Pareto (40 core Stack+PickPlaceCan episodes: text + vision_tools, keypose + skills)
    mode_specs = [
        (("text", "skills"), "text | skills", "o", "full"),
        (("vision_tools", "skills"), "vision_tools | skills", "s", "full"),
        (("text", "keypose"), "text | keypose", "o", "none"),
        (("vision_tools", "keypose"), "vision_tools | keypose", "s", "none"),
    ]
    all_lats = []
    for idx_m, m in enumerate(models):
        color = _model_color(m, idx_m)
        for (obs_k, ctrl_k), _, marker, fill in mode_specs:
            sub = [
                r for r in records
                if _model_label(r) == m and r["obs_mode"] == obs_k and r["control_mode"] == ctrl_k
                and r["env_name"] in ("Stack", "PickPlaceCan")
            ]
            if not sub:
                continue
            sr = 100.0 * sum(bool(r["success"]) for r in sub) / len(sub)
            lat = float(np.mean([r.get("llm_latency_s") or r["wall_clock_s"] for r in sub]))
            all_lats.append(max(lat, 1e-3))
            axes[1].plot(
                max(lat, 1e-3),
                sr + (idx_m - 1) * 1.4,
                marker=marker,
                markersize=8.5,
                color=color,
                markerfacecolor=color if fill == "full" else "white",
                markeredgewidth=1.8,
                linestyle="none",
            )

    axes[1].set_xscale("log")
    axes[1].set_title("Stack + PickPlaceCan: Success Rate vs. LLM Latency (L4)", fontsize=10.5, fontweight="bold", pad=12)
    axes[1].set_xlabel("Mean LLM Latency per Episode (s, log scale)  [lower is faster]", fontsize=9.5)
    axes[1].set_ylabel("Mean Success Rate (%)", fontsize=10)
    axes[1].set_ylim(-5, 112)
    axes[1].set_xticks([10, 15, 20, 30, 50, 75, 100, 150, 200, 300])
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}s"))
    axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
    if all_lats:
        axes[1].set_xlim(min(all_lats) * 0.8, max(all_lats) * 1.25)
    axes[1].grid(True, which="major", linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    m_handles = [
        plt.Line2D([0], [0], color=_model_color(m, i), lw=3.0, label=_short_name(m))
        for i, m in enumerate(models)
    ]
    s_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#333", markerfacecolor="#333", markersize=7.5, label="text | skills"),
        plt.Line2D([0], [0], marker="s", color="w", markeredgecolor="#333", markerfacecolor="#333", markersize=7.5, label="vision_tools | skills"),
        plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#333", markerfacecolor="white", markeredgewidth=1.6, markersize=7.5, label="text | keypose"),
        plt.Line2D([0], [0], marker="s", color="w", markeredgecolor="#333", markerfacecolor="white", markeredgewidth=1.6, markersize=7.5, label="vision_tools | keypose"),
    ]
    axes[1].legend(handles=m_handles + s_handles, fontsize=7.6, frameon=False, ncol=2, loc="lower left")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_thinking_ablation(
    on_records: list[dict],
    off_records: list[dict],
    out_path: Path,
) -> None:
    """Two-panel Thinking OFF vs. Thinking ON comparison:
    Left: Success Rate sign-flip across skills, text|keypose, and vision_tools|keypose.
    Right: Mean LLM latency per episode (OFF vs. ON) per architecture.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Panel A: Grouped SR comparison for the 2 toggleable multimodal models (Qwen3.8 & Gemma-4) + Nemotron on text
    groups = [
        ("skills\n(text + vis)", [("text", "skills"), ("vision_tools", "skills")], ["local/dense-qwen3.8-27b", "local/moe-gemma4-26b-a4b"]),
        ("text\nkeypose", [("text", "keypose")], ["local/dense-qwen3.8-27b", "local/moe-gemma4-26b-a4b", "local/hybrid-nemotron3-nano"]),
        ("vision_tools\nkeypose", [("vision_tools", "keypose")], ["local/dense-qwen3.8-27b", "local/moe-gemma4-26b-a4b"]),
    ]

    # Plot per-model paired bars (OFF vs ON) for clean visual clarity
    bars_spec = [
        ("Qwen3.8\nskills", "local/dense-qwen3.8-27b", [("text", "skills"), ("vision_tools", "skills")]),
        ("Gemma-4\nskills", "local/moe-gemma4-26b-a4b", [("text", "skills"), ("vision_tools", "skills")]),
        ("Nemotron\ntext skills", "local/hybrid-nemotron3-nano", [("text", "skills")]),
        ("Qwen3.8\ntext keyp.", "local/dense-qwen3.8-27b", [("text", "keypose")]),
        ("Gemma-4\ntext keyp.", "local/moe-gemma4-26b-a4b", [("text", "keypose")]),
        ("Qwen3.8\nvis keyp.", "local/dense-qwen3.8-27b", [("vision_tools", "keypose")]),
        ("Gemma-4\nvis keyp.", "local/moe-gemma4-26b-a4b", [("vision_tools", "keypose")]),
    ]

    def _sr(recs: list[dict], model: str, pairs: list[tuple[str, str]]) -> float:
        sub = [r for r in recs if r["model"] == model and (r["obs_mode"], r["control_mode"]) in pairs]
        return 100.0 * sum(bool(r["success"]) for r in sub) / len(sub) if sub else 0.0

    x = np.arange(len(bars_spec))
    w = 0.37
    off_vals = [_sr(off_records, m, ps) for _, m, ps in bars_spec]
    on_vals = [_sr(on_records, m, ps) for _, m, ps in bars_spec]

    b1 = axes[0].bar(x - w / 2, off_vals, w, label="Thinking OFF", color="#2a9d8f", alpha=0.92)
    b2 = axes[0].bar(x + w / 2, on_vals, w, label="Thinking ON", color="#1d3557", alpha=0.92)
    for bar, v in zip(b1, off_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2 - 0.02, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2)
    for bar, v in zip(b2, on_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2 + 0.02, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2)

    # Subtle vertical dividers between the 3 regimes
    axes[0].axvline(2.5, color="#bbb", linestyle=":", linewidth=1.1)
    axes[0].axvline(4.5, color="#bbb", linestyle=":", linewidth=1.1)
    axes[0].text(1.0, 113, "High-level skills", ha="center", fontsize=8.1, color="#444", style="italic")
    axes[0].text(3.5, 113, "Clean text keypose", ha="center", fontsize=8.1, color="#444", style="italic")
    axes[0].text(5.5, 113, "Noisy RGB-D keypose", ha="center", fontsize=8.1, color="#444", style="italic")

    axes[0].set_title("Success Rate: Thinking OFF vs. Thinking ON", fontsize=10.5, fontweight="bold", pad=12)
    axes[0].set_ylabel("Success Rate (%)", fontsize=10)
    axes[0].set_ylim(0, 134)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for lbl, _, _ in bars_spec], fontsize=7.8)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(fontsize=8.4, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))

    # Panel B: Mean LLM Latency per Episode (OFF vs ON) across all 4 architectures
    lat_models = [
        ("Qwen3.8-27B\n(Dense)", "local/dense-qwen3.8-27b", True),
        ("Gemma-4-26B\n(MoE)", "local/moe-gemma4-26b-a4b", True),
        ("Nemotron-3\n(Hybrid SSM)", "local/hybrid-nemotron3-nano", True),
        ("Inkling-2-Mini\n(Looped MoE)", "local/looped-inkling2-mini", False),
    ]
    x2 = np.arange(len(lat_models))
    off_lats, on_lats = [], []
    for _, m, has_off in lat_models:
        sub_off = [r["llm_latency_s"] for r in off_records if r["model"] == m] if has_off else []
        sub_on = [r["llm_latency_s"] for r in on_records if r["model"] == m]
        off_lats.append(float(np.mean(sub_off)) if sub_off else 0.0)
        on_lats.append(float(np.mean(sub_on)) if sub_on else 0.0)

    for i, (lbl, _, has_off) in enumerate(lat_models):
        if has_off:
            axes[1].bar(i - w / 2, off_lats[i], w, color="#2a9d8f", alpha=0.92, label="Thinking OFF" if i == 0 else None)
            axes[1].text(i - w / 2, off_lats[i] + 3.0, f"{off_lats[i]:.1f}s", ha="center", va="bottom", fontsize=8.2)
            axes[1].bar(i + w / 2, on_lats[i], w, color="#1d3557", alpha=0.92, label="Thinking ON" if i == 0 else None)
            axes[1].text(i + w / 2, on_lats[i] + 3.0, f"{on_lats[i]:.1f}s", ha="center", va="bottom", fontsize=8.2)
        else:
            axes[1].bar(i, on_lats[i], w, color="#e76f51", alpha=0.92, label="Always Thinking ON")
            axes[1].text(i, on_lats[i] + 3.0, f"{on_lats[i]:.1f}s\n(no OFF)", ha="center", va="bottom", fontsize=7.8)

    axes[1].set_title("Mean LLM Latency per Episode (Stack + PickPlaceCan, L4)", fontsize=10.5, fontweight="bold", pad=12)
    axes[1].set_ylabel("Mean LLM Latency (s)  [lower is faster]", fontsize=10)
    axes[1].set_ylim(0, max(on_lats) * 1.24)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([lbl for lbl, _, _ in lat_models], fontsize=8.4)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(fontsize=8.3, frameon=False, loc="upper right")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge benchmark JSONs into compact tables and plots.")
    parser.add_argument("files", nargs="+", help="One or more benchmark JSON files.")
    parser.add_argument("--out-dir", type=Path, default=ASSETS_DIR, help="Output directory for PNG plots.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    records = load_records(args.files)
    rows = aggregate_per_task(records)
    print_compact_tables(records, rows)
    plot_abstraction_scaling(records, args.out_dir / "abstraction_scaling.png")
    plot_cost_vs_success(records, args.out_dir / "cost_vs_success.png")
    plot_latency_vs_success(records, args.out_dir / "latency_vs_success.png")
    plot_text_vs_vision(rows, args.out_dir / "text_vs_vision.png")
    plot_modality_comparison(records, args.out_dir / "modality_comparison.png")
