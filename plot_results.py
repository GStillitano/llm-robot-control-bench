"""Generate CaP-X / LLM-LIBERO style plots and compact Markdown tables from results/*.json.

Usage:
  python3 plot_results.py results/benchmark_*.json
"""

from collections import defaultdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ASSETS_DIR = Path(__file__).parent / "assets"

CTRL_ORDER = ["direct", "keypose", "skills"]

SHORT_NAMES = {
    "groq/openai/gpt-oss-20b": "gpt-oss-20b",
    "groq/qwen/qwen3.8-27b": "qwen3.8-27b",
    "groq/openai/gpt-oss-120b": "gpt-oss-120b",
    "gemini-3.5-flash-lite": "gemini-3.5-flash-lite",
}

MODEL_ORDER = [
    "groq/openai/gpt-oss-20b",
    "groq/qwen/qwen3.8-27b",
    "groq/openai/gpt-oss-120b",
    "gemini-3.5-flash-lite",
]

MODEL_COLORS = {
    "groq/openai/gpt-oss-20b": "#2a9d8f",
    "groq/qwen/qwen3.8-27b": "#e76f51",
    "groq/openai/gpt-oss-120b": "#264653",
    "gemini-3.5-flash-lite": "#e9a020",
}


def load_records(paths: list[str]) -> list[dict]:
    """Load and deduplicate valid (non-error) episode records across JSON files (latest wins)."""
    dedup: dict[tuple, dict] = {}
    skipped_errors = 0
    for p in paths:
        for r in json.loads(Path(p).read_text()):
            if r.get("error"):
                skipped_errors += 1
                continue
            key = (r["env_name"], r["obs_mode"], r["control_mode"], r["model"], r["seed"])
            dedup[key] = r
    if skipped_errors:
        print(f"Note: excluded {skipped_errors} API-error episodes from aggregation/plots.")
    return list(dedup.values())


def aggregate_per_task(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["env_name"], r["obs_mode"], r["control_mode"], r["model"])].append(r)

    rows = []
    for (env, obs, ctrl, model), items in sorted(groups.items()):
        n = len(items)
        n_ok = sum(bool(r["success"]) for r in items)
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
            "tokens": float(np.mean([r["input_tokens"] + r["output_tokens"] for r in items])),
            "cost": float(np.mean([r["estimated_cost_usd"] for r in items])),
        })
    return rows


def aggregate_across_tasks(records: list[dict], obs_mode: str = "text") -> dict[tuple[str, str], dict]:
    """Aggregate metrics across all tasks for each (model, control_mode)."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        if r["obs_mode"] == obs_mode:
            groups[(r["model"], r["control_mode"])].append(r)

    summary = {}
    for key, items in groups.items():
        n = len(items)
        n_ok = sum(bool(r["success"]) for r in items)
        summary[key] = {
            "n": n,
            "n_ok": n_ok,
            "sr": 100.0 * n_ok / n,
            "turns": float(np.mean([r["turns"] for r in items])),
            "time": float(np.mean([r["wall_clock_s"] for r in items])),
            "tokens": float(np.mean([r["input_tokens"] + r["output_tokens"] for r in items])),
            "cost": float(np.mean([r["estimated_cost_usd"] for r in items])),
            "tasks": sorted({r["env_name"] for r in items}),
        }
    return summary


def plot_abstraction_scaling(records: list[dict], out_path: Path) -> None:
    """CaP-X Fig. 3 style: connected lines per model across direct -> keypose -> skills."""
    summary = aggregate_across_tasks(records, obs_mode="text")
    models = [m for m in MODEL_ORDER if any((m, c) in summary for c in CTRL_ORDER)]
    extra = sorted({m for (m, _) in summary if m not in models})
    models.extend(extra)
    all_tasks = sorted({r["env_name"] for r in records if r["obs_mode"] == "text"})

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    x_pos = np.arange(len(CTRL_ORDER))
    # Tiny vertical offsets so tied lines (e.g. 100% or 83%) remain individually visible.
    sr_offsets = np.linspace(-1.4, 1.4, len(models))
    markers = ["o", "s", "^", "D"]

    for idx_m, model in enumerate(models):
        color = MODEL_COLORS.get(model, "#666666")
        label = SHORT_NAMES.get(model, model)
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
                toks.append(summary[(model, ctrl)]["tokens"])
        ls = "--" if incomplete else "-"
        axes[0].plot(xs, srs, marker=marker, linestyle=ls, linewidth=2.1, markersize=7.2, color=color, label=label, alpha=0.92)
        axes[1].plot(xs, toks, marker=marker, linestyle=ls, linewidth=2.1, markersize=7.2, color=color, label=label, alpha=0.92)

    axes[0].set_title("Success Rate vs. Control Abstraction", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Mean Success Rate (%)", fontsize=10)
    axes[0].set_ylim(-5, 110)

    axes[1].set_title("Token Usage vs. Control Abstraction (log scale)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Mean Tokens / Episode", fontsize=10)
    axes[1].set_yscale("log")
    axes[1].set_yticks([500, 1000, 2000, 5000, 10000, 20000])
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    axes[1].yaxis.set_minor_formatter(mticker.NullFormatter())

    for ax in axes:
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["direct\n(move_ee)", "keypose\n(move_to_pose)", "skills\n(pick / place)"], fontsize=9)
        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False, fontsize=9)
    plt.tight_layout(rect=[0, 0.08, 1, 0.98])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_cost_vs_success(records: list[dict], out_path: Path) -> None:
    """LLM-LIBERO Fig. 6 style: connected trajectory per model across direct -> keypose -> skills."""
    summary = aggregate_across_tasks(records, obs_mode="text")
    models = [m for m in MODEL_ORDER if any((m, c) in summary for c in CTRL_ORDER)]
    all_tasks = sorted({r["env_name"] for r in records if r["obs_mode"] == "text"})

    all_srs = [summary[(m, c)]["sr"] for m in models for c in CTRL_ORDER if (m, c) in summary]
    y_min = max(0, int(min(all_srs) // 10) * 10 - 8)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    fill_styles = {"direct": "none", "keypose": "left", "skills": "full"}
    # Vertical spread keeps tied 100% lines cleanly readable without overlapping markers.
    sr_offsets = np.linspace(-1.8, 1.8, len(models))

    for ax, x_key, x_label in [
        (axes[0], "tokens", "Mean Tokens per Episode (log scale)  [lower is more efficient]"),
        (axes[1], "cost", "Mean Cost per Episode (USD, log scale)  [lower is cheaper]"),
    ]:
        for idx_m, model in enumerate(models):
            color = MODEL_COLORS.get(model, "#666666")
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

    # Clean, non-overlapping human-readable tick labels with generous margins
    axes[0].set_xlim(500, 25000)
    axes[0].set_xticks([500, 1000, 2000, 5000, 10000, 20000])
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    axes[1].set_xlim(8e-5, 6e-3)
    axes[1].set_xticks([1e-4, 3e-4, 1e-3, 3e-3])
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:g}"))

    axes[0].set_ylabel("Mean Task Success Rate (%)", fontsize=10)
    fig.suptitle(
        "Success Rate vs. Tokens and Cost Across Control Modes (Text State)",
        fontsize=12,
        fontweight="bold",
    )

    # Clean two-part legend: colors = models, fill = control mode
    model_handles = []
    for m in models:
        inc = any((m, c) in summary and len(summary[(m, c)]["tasks"]) < len(all_tasks) for c in CTRL_ORDER)
        lbl = SHORT_NAMES[m] + ("*" if inc else "")
        model_handles.append(
            plt.Line2D([0], [0], color=MODEL_COLORS[m], linestyle="--" if inc else "-", linewidth=2.5, label=lbl)
        )
    ctrl_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#333", markerfacecolor="white", markersize=8.5, markeredgewidth=1.6, label="direct"),
        plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#333", markerfacecolor="#333", markerfacecoloralt="white", fillstyle="left", markersize=8.5, markeredgewidth=1.6, label="keypose"),
        plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#333", markerfacecolor="#333", markersize=8.5, markeredgewidth=1.6, label="skills"),
    ]
    fig.legend(handles=model_handles + ctrl_handles, loc="lower center", ncol=4, frameon=False, fontsize=8.8)
    plt.tight_layout(rect=[0, 0.13, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_text_vs_vision(rows: list[dict], out_path: Path) -> None:
    """Compare text vs. vision observation modes on gemini-3.5-flash-lite."""
    gem_rows = [r for r in rows if r["model"] == "gemini-3.5-flash-lite"]
    if not gem_rows:
        return

    envs = sorted({r["env"] for r in gem_rows})
    labels, text_sr, vis_sr, text_cost, vis_cost = [], [], [], [], []
    for env in envs:
        for ctrl in CTRL_ORDER:
            t_m = [r for r in gem_rows if r["env"] == env and r["ctrl"] == ctrl and r["obs"] == "text"]
            v_m = [r for r in gem_rows if r["env"] == env and r["ctrl"] == ctrl and r["obs"] == "vision"]
            if t_m and v_m:
                labels.append(f"{env}\n{ctrl}")
                text_sr.append(t_m[0]["sr"])
                vis_sr.append(v_m[0]["sr"])
                text_cost.append(max(t_m[0]["cost"], 1e-6))
                vis_cost.append(max(v_m[0]["cost"], 1e-6))

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    axes[0].bar(x - width / 2, text_sr, width, label="text (3D state)", color="#2a9d8f")
    axes[0].bar(x + width / 2, vis_sr, width, label="vision (front + wrist RGB)", color="#e76f51")
    axes[0].set_title("Success Rate: Text vs. Vision (gemini-3.5-flash-lite)", fontsize=10.5, fontweight="bold")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_ylim(0, 115)

    axes[1].bar(x - width / 2, text_cost, width, label="text (3D state)", color="#2a9d8f")
    axes[1].bar(x + width / 2, vis_cost, width, label="vision (front + wrist RGB)", color="#e76f51")
    axes[1].set_yscale("log")
    axes[1].set_ylim(1e-4, 0.15)
    axes[1].set_title("Avg Cost per Episode (log scale): Text vs. Vision", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Estimated Cost (USD, log scale)")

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
    envs = sorted({r["env"] for r in text_rows})
    summary = aggregate_across_tasks(records, obs_mode="text")
    lookup = {(r["model"], r["ctrl"], r["env"]): r for r in text_rows}

    print("\n### Compact Leaderboard (Text State — Tasks as Columns)")
    task_cols = " | ".join(envs)
    sep_cols = " | ".join(["---:" for _ in envs])
    print(f"| Model | Control | {task_cols} | Avg SR | Avg Turns | Avg Time (s) | Avg Cost ($) |")
    print(f"| :--- | :--- | {sep_cols} | ---: | ---: | ---: | ---: |")

    ordered_keys = sorted(
        summary.keys(),
        key=lambda k: (-summary[k]["sr"], summary[k]["cost"]),
    )
    for model, ctrl in ordered_keys:
        s = summary[(model, ctrl)]
        name = SHORT_NAMES.get(model, model)
        per_task = []
        for env in envs:
            cell = lookup.get((model, ctrl, env))
            per_task.append(f"{cell['sr']:.0f}%" if cell else "—")
        print(
            f"| `{name}` | {ctrl} | {' | '.join(per_task)} | "
            f"**{s['sr']:.0f}%** ({s['n_ok']}/{s['n']}) | {s['turns']:.1f} | {s['time']:.2f} | ${s['cost']:.5f} |"
        )

    print("\n### Compact Text vs. Vision Summary (gemini-3.5-flash-lite)")
    gem = {(r["ctrl"], r["obs"], r["env"]): r for r in rows if r["model"] == "gemini-3.5-flash-lite"}
    print("| Control | Lift (Text vs. Vision) | Stack (Text vs. Vision) | Avg Tokens (Text vs. Vision) | Avg Cost (Text vs. Vision) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for ctrl in CTRL_ORDER:
        lt, lv = gem.get((ctrl, "text", "Lift")), gem.get((ctrl, "vision", "Lift"))
        st, sv = gem.get((ctrl, "text", "Stack")), gem.get((ctrl, "vision", "Stack"))
        if not (lt and lv and st and sv):
            continue
        t_tok = (lt["tokens"] + st["tokens"]) / 2
        v_tok = (lv["tokens"] + sv["tokens"]) / 2
        t_cost = (lt["cost"] + st["cost"]) / 2
        v_cost = (lv["cost"] + sv["cost"]) / 2
        print(
            f"| {ctrl} | {lt['sr']:.0f}% vs. {lv['sr']:.0f}% | {st['sr']:.0f}% vs. {sv['sr']:.0f}% | "
            f"{t_tok:,.0f} vs. {v_tok:,.0f} | ${t_cost:.4f} vs. ${v_cost:.4f} |"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 plot_results.py results/benchmark_*.json")
        sys.exit(1)
    records = load_records(sys.argv[1:])
    rows = aggregate_per_task(records)
    print_compact_tables(records, rows)
    plot_abstraction_scaling(records, ASSETS_DIR / "abstraction_scaling.png")
    plot_cost_vs_success(records, ASSETS_DIR / "cost_vs_success.png")
    plot_text_vs_vision(rows, ASSETS_DIR / "text_vs_vision.png")
