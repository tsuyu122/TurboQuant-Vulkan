#!/usr/bin/env python3
"""Generate clean, data-driven charts for TurboQuant-Vulkan from raw.baseline.json."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "bench_suite" / "results" / "raw.baseline.json"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

# Clean, accessible palette
COLORS = {
    "f16": "#475569",   # Slate
    "q8_0": "#64748b",  # Muted slate
    "q4_0": "#0284c7",  # Sky blue
    "tq3_0": "#2563eb", # Royal blue
    "tq3_1": "#7c3aed", # Violet
    "tq3_2": "#dc2626", # Crimson
    "tq2_0": "#ea580c", # Amber-orange
}

LABELS = {
    "f16": "F16 (baseline)",
    "tq3_0": "TQ3_0 (K:3b, V:3b)",
    "tq3_1": "TQ3_1 (K:3b, V:2b)",
    "tq3_2": "TQ3_2 (K:3b, V:3_2)",
    "tq2_0": "TQ2_0 (K:2b, V:2b)",
}

ORDER = ["f16", "tq3_0", "tq3_1", "tq3_2", "tq2_0"]

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.18,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.facecolor": "#ffffff",
    "figure.facecolor": "#ffffff",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#e2e8f0",
})


def load_runs() -> dict[str, dict]:
    data = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    return {run["label"]: run for run in data["runs"]}


def chart_throughput_by_context(runs: dict[str, dict]) -> None:
    tiers = [128, 256, 512, 1000000, 2000000]
    tier_labels = ["128", "256", "512", "1M", "2M"]
    x = np.arange(len(tiers))

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    styles = {
        "f16": ("o", "-", 2.4),
        "tq3_0": ("s", "-", 2.1),
        "tq3_1": ("^", "--", 2.0),
        "tq3_2": ("D", "-", 2.2),
        "tq2_0": ("v", ":", 2.0),
    }

    for cfg in ORDER:
        run = runs[cfg]
        by_tier: dict[int, list[float]] = defaultdict(list)
        for item in run["results"]:
            if not item.get("oom_skipped") and not item.get("error") and item.get("tokens_per_s", 0) > 0:
                by_tier[item["ctx_tier"]].append(item["tokens_per_s"])

        xs, ys = [], []
        for idx, t in enumerate(tiers):
            if by_tier[t]:
                xs.append(idx)
                ys.append(statistics.mean(by_tier[t]))

        marker, ls, lw = styles[cfg]
        ax.plot(
            xs, ys,
            color=COLORS[cfg],
            marker=marker,
            markersize=6.5,
            markeredgecolor="white",
            markeredgewidth=0.9,
            linestyle=ls,
            linewidth=lw,
            label=LABELS[cfg],
        )

    ax.axvspan(2.5, 4.3, color="#f1f5f9", alpha=0.85, zorder=0)
    ax.text(3.4, 23.6, "F16 OOM (loaded ctx: 512K)", ha="center", va="center",
            fontsize=8.8, color="#475569", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels)
    ax.set_xlim(-0.25, 4.25)
    ax.set_ylim(15.5, 24.4)
    ax.set_xlabel("Context Tier (tokens)")
    ax.set_ylabel("Mean Generation Throughput (tokens/s)")
    ax.set_title("Generation Throughput by Context Tier", loc="left", pad=16)
    ax.text(0, 1.02, "Gemma-4-26B-A4B-it Q4_K_M  ·  RX 6750 XT 12 GB (Vulkan, ngl=24)  ·  bench_suite/results/raw.baseline.json",
            transform=ax.transAxes, fontsize=8.8, color="#64748b")
    ax.text(0, -0.14, "Tier names are labels only: the prompts have at most 828 characters.",
            transform=ax.transAxes, fontsize=8.8, color="#64748b")
    ax.legend(loc="lower left", ncol=2, fontsize=8.8)

    fig.savefig(OUT / "throughput_by_context.png")
    plt.close(fig)


def chart_outcomes(runs: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    y = np.arange(len(ORDER))

    stops, lengths, errs, ooms = [], [], [], []
    for cfg in ORDER:
        items = runs[cfg]["results"]
        s = sum(1 for i in items if i.get("finish_reason") == "stop" and not i.get("error"))
        l = sum(1 for i in items if i.get("finish_reason") == "length" and not i.get("error"))
        o = sum(1 for i in items if i.get("oom_skipped"))
        e = sum(1 for i in items if i.get("error") and not i.get("oom_skipped"))
        stops.append(s)
        lengths.append(l)
        errs.append(e)
        ooms.append(o)

    stops = np.array(stops)
    lengths = np.array(lengths)
    errs = np.array(errs)
    ooms = np.array(ooms)

    h = 0.56
    ax.barh(y, stops, height=h, color="#16a34a", label="Stopped cleanly")
    ax.barh(y, lengths, left=stops, height=h, color="#f59e0b", label="Hit length limit")
    ax.barh(y, errs, left=stops + lengths, height=h, color="#dc2626", label="HTTP / server error")
    ax.barh(y, ooms, left=stops + lengths + errs, height=h, color="#94a3b8", label="OOM skipped")

    for i in range(len(ORDER)):
        if stops[i] >= 8:
            ax.text(stops[i] / 2, y[i], f"{stops[i]}", ha="center", va="center",
                    color="white", fontsize=9.5, fontweight="bold")
        if lengths[i] >= 8:
            ax.text(stops[i] + lengths[i] / 2, y[i], f"{lengths[i]}", ha="center", va="center",
                    color="#0f172a", fontsize=9.5, fontweight="bold")
        if errs[i] >= 8:
            ax.text(stops[i] + lengths[i] + errs[i] / 2, y[i], f"{errs[i]}", ha="center", va="center",
                    color="white", fontsize=9.5, fontweight="bold")
        if ooms[i] >= 8:
            ax.text(stops[i] + lengths[i] + errs[i] + ooms[i] / 2, y[i], f"{ooms[i]}", ha="center", va="center",
                    color="white", fontsize=9.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[c] for c in ORDER], fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Prompts (out of 100)")
    ax.set_title("100-Prompt Benchmark Outcomes (Unscored Run)", loc="left", pad=16)
    ax.text(0, 1.02, "Completion behavior only — no LLM-as-judge quality score is claimed  ·  bench_suite/results/raw.baseline.json",
            transform=ax.transAxes, fontsize=8.8, color="#64748b")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=9)

    fig.savefig(OUT / "completion_and_outcomes.png")
    plt.close(fig)


def chart_kv_storage() -> None:
    formats = [
        ("F16", 1024, COLORS["f16"]),
        ("Q8_0", 544, COLORS["q8_0"]),
        ("Q4_0", 288, COLORS["q4_0"]),
        ("TQ3_0", 224, COLORS["tq3_0"]),
        ("TQ3_1 (K:tq3_0, V:tq2_0)", 192, COLORS["tq3_1"]),
        ("TQ3_2 (K:tq3_0, V:tq3_2)", 192, COLORS["tq3_2"]),
        ("TQ2_0", 160, COLORS["tq2_0"]),
    ]
    names = [f[0] for f in formats]
    vals = [f[1] for f in formats]
    cols = [f[2] for f in formats]
    y = np.arange(len(formats))

    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    bars = ax.barh(y, vals, height=0.58, color=cols)

    for bar, v in zip(bars, vals):
        ratio = 1024.0 / v
        ax.text(v + 18, bar.get_y() + bar.get_height() / 2,
                f"{v} B   ({ratio:.1f}× vs FP16)",
                va="center", ha="left", fontsize=9.2, color="#1e293b", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 1280)
    ax.set_xlabel("Bytes per Token per Head (d = 256, K + V combined)")
    ax.set_title("Theoretical KV-Cache Storage Density", loc="left", pad=16)
    ax.text(0, 1.02, "Calculated directly from GGML block sizes (TQ3_0: 14 B/32 vals, TQ2_0/TQ3_2: 10 B/32 vals)",
            transform=ax.transAxes, fontsize=8.8, color="#64748b")
    ax.grid(axis="y", visible=False)

    fig.savefig(OUT / "kv_storage_density.png")
    plt.close(fig)


def chart_throughput_distribution(runs: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    groups = []
    tick_labels = []
    for cfg in ORDER:
        vals = [
            i["tokens_per_s"]
            for i in runs[cfg]["results"]
            if not i.get("oom_skipped") and not i.get("error") and i.get("tokens_per_s", 0) > 0
        ]
        groups.append(vals)
        tick_labels.append(f"{cfg.upper()}\n(n={len(vals)})")

    positions = np.arange(len(ORDER))
    bp = ax.boxplot(
        groups,
        positions=positions,
        widths=0.48,
        patch_artist=True,
        showfliers=True,
        flierprops=dict(marker="o", markersize=3.5, alpha=0.45, markeredgewidth=0),
        medianprops=dict(color="#ffffff", linewidth=2.0),
        whiskerprops=dict(color="#64748b", linewidth=1.2),
        capprops=dict(color="#64748b", linewidth=1.2),
    )

    for patch, cfg, vals in zip(bp["boxes"], ORDER, groups):
        patch.set_facecolor(COLORS[cfg])
        patch.set_edgecolor("white")
        patch.set_alpha(0.9)
        med = statistics.median(vals)
        ax.text(
            positions[ORDER.index(cfg)],
            max(vals) + 0.35,
            f"med {med:.2f}",
            ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color=COLORS[cfg],
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(tick_labels, fontweight="bold")
    ax.set_ylabel("Generation Throughput (tokens/s)")
    ax.set_ylim(14.5, 25.5)
    ax.set_title("Per-Prompt Throughput Distribution", loc="left", pad=16)
    ax.text(0, 1.02, "F16 covers 128–512 only (40 OOM skips at 1M/2M); TQ configs cover 128–2M  ·  bench_suite/results/raw.baseline.json",
            transform=ax.transAxes, fontsize=8.6, color="#64748b")
    ax.grid(axis="x", visible=False)

    fig.savefig(OUT / "throughput_distribution.png")
    plt.close(fig)


def main() -> None:
    runs = load_runs()
    chart_throughput_by_context(runs)
    chart_outcomes(runs)
    chart_kv_storage()
    chart_throughput_distribution(runs)
    for p in sorted(OUT.glob("*.png")):
        print(f"Generated {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
