"""Generate benchmark summary plots and merged Markdown table from results/*.json.

Usage:
  .venv/bin/python plot_results.py results/benchmark_*.json
"""

from collections import defaultdict
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ASSETS_DIR = Path(__file__).parent / "assets"

SHORT_NAMES = {
    "groq/openai/gpt-oss-20b": "gpt-oss-20b",
    "groq/qwen/qwen3.8-27b": "qwen3.8-27b",
    "groq/openai/gpt-oss-120b": "gpt-oss-120b",
    "gemini-3.5-flash-lite": "gemini-3.5-flash-lite",
}

CTRL_COLORS = {
    "direct": "#e76f51",
    "keypose": "#2a9d8f",
    "skills": "#264653",
}

MODEL_MARKERS = {
    "groq/openai/gpt-oss-20b": "o",
    "groq/qwen/qwen3.8-27b": "s",
    "groq/openai/gpt-oss-120b": "^",
    "gemini-3.5-flash-lite": "D",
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


def aggregate(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        key = (r["env_name"], r["obs_mode"], r["control_mode"], r["model"])
        groups[key].append(r)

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


def plot_pareto(rows: list[dict], out_path: Path) -> None:
    """Two-panel Pareto chart: Success Rate vs. Wall-Clock Time and vs. Cost ($)."""
    text_rows = [r for r in rows if r["obs"] == "text"]
    if not text_rows:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, x_key, x_label in [
        (axes[0], "time", "Avg Wall-Clock Time (s)  [lower is faster]"),
        (axes[1], "cost", "Avg Estimated Cost (USD)  [lower is cheaper]"),
    ]:
        for r in text_rows:
            color = CTRL_COLORS.get(r["ctrl"], "#555555")
            marker = MODEL_MARKERS.get(r["model"], "o")
            ax.scatter(
                r[x_key],
                r["sr"],
                c=color,
                marker=marker,
                s=110,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.8,
            )
            label = f"{SHORT_NAMES.get(r['model'], r['model'])}\n({r['env'][0]}/{r['ctrl'][0]})"
            ax.annotate(label, (r[x_key], r["sr"]), fontsize=7, xytext=(5, 4), textcoords="offset points")

        ax.set_xlabel(x_label, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_ylim(-5, 110)

    axes[0].set_ylabel("Task Success Rate (%)", fontsize=10)
    fig.suptitle("Efficiency Pareto Frontier (Text State: Lift & Stack)", fontsize=12, fontweight="bold")

    # Legend for control modes (colors) + models (markers)
    ctrl_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=9, label=f"control: {k}")
        for k, c in CTRL_COLORS.items()
    ]
    model_handles = [
        plt.Line2D([0], [0], marker=m, color="w", markerfacecolor="#444", markersize=8, label=SHORT_NAMES.get(k, k))
        for k, m in MODEL_MARKERS.items()
    ]
    fig.legend(handles=ctrl_handles + model_handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    plt.tight_layout(rect=[0, 0.12, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_control_bars(rows: list[dict], out_path: Path) -> None:
    """Grouped bar chart of Success Rate and Avg Tokens by Control Mode across tasks."""
    text_rows = [r for r in rows if r["obs"] == "text"]
    if not text_rows:
        return

    envs = sorted({r["env"] for r in text_rows})
    ctrls = ["direct", "keypose", "skills"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    x = np.arange(len(ctrls))
    width = 0.35
    for idx, env in enumerate(envs):
        sr_vals = []
        tok_vals = []
        for c in ctrls:
            sub = [r for r in text_rows if r["env"] == env and r["ctrl"] == c]
            sr_vals.append(float(np.mean([r["sr"] for r in sub])) if sub else 0.0)
            tok_vals.append(float(np.mean([r["tokens"] for r in sub])) if sub else 0.0)
        offset = (idx - (len(envs) - 1) / 2) * width
        axes[0].bar(x + offset, sr_vals, width, label=env)
        axes[1].bar(x + offset, tok_vals, width, label=env)

    axes[0].set_title("Mean Success Rate by Control Mode")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_ylim(0, 110)
    axes[1].set_title("Mean Token Usage by Control Mode")
    axes[1].set_ylabel("Tokens / Episode")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(ctrls)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def print_markdown_table(rows: list[dict]) -> None:
    print("\n| Task | Obs Mode | Control Mode | Model | Success Rate | Avg Turns | Avg Wall-Clock (s) | Avg Tokens | Avg Cost ($) |")
    print("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        name = SHORT_NAMES.get(r["model"], r["model"])
        print(
            f"| {r['env']} | {r['obs']} | {r['ctrl']} | {name} | "
            f"{r['sr']:.0f}% ({r['n_ok']}/{r['n']}) | {r['turns']:.1f} | "
            f"{r['time']:.2f} | {r['tokens']:.0f} | ${r['cost']:.5f} |"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: .venv/bin/python plot_results.py results/benchmark_*.json")
        sys.exit(1)
    records = load_records(sys.argv[1:])
    rows = aggregate(records)
    print_markdown_table(rows)
    plot_pareto(rows, ASSETS_DIR / "pareto_efficiency.png")
    plot_control_bars(rows, ASSETS_DIR / "control_ablation.png")
