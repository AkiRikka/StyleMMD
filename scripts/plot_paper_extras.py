"""Generate publication-quality Figure 5 for the NeurIPS Final Report:
  (a) Post-Hoc Error-Driven Guardrail (StyleMMD -> StyleMMD+ vs Beat-Only)
  (b) Low-Cost Diverse Crowd Audio-Reaction Frontier (10 Agents on mLH4)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJ = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})


def main():
    summary = json.loads((PROJ / "outputs" / "benchmark_summary.json").read_text(encoding="utf-8"))
    extra = json.loads((PROJ / "outputs" / "posthoc_and_crowd_results.json").read_text(encoding="utf-8"))

    beat = summary["conditions"]["beat_only"]
    base = extra["posthoc_guardrail"]["overall_base"]
    plus = extra["posthoc_guardrail"]["overall_plus"]
    crowd = extra["crowd_reaction_benchmark"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1), constrained_layout=True)

    # --- Panel (a): Normalized relative bars for Beat-Only vs StyleMMD vs StyleMMD+ ---
    metrics = [
        ("BAS ↑", beat["bas"]["mean"], base["bas"]["mean"], plus["bas"]["mean"], False),
        ("TrJerk ↓\n(÷1000)", beat["transition_jerk_mean"]["mean"] / 1000, base["transition_jerk_mean"]["mean"] / 1000, plus["transition_jerk_mean"]["mean"] / 1000, True),
        ("Slide ↓\n(÷100)", beat["foot_sliding_cm_s"]["mean"] / 100, base["foot_sliding_cm_s"]["mean"] / 100, plus["foot_sliding_cm_s"]["mean"] / 100, True),
        ("PFC ↓\n(÷5)", beat["pfc_score"]["mean"] / 5, base["pfc_score"]["mean"] / 5, plus["pfc_score"]["mean"] / 5, True),
    ]
    raw_labels = [
        (f"{beat['bas']['mean']:.3f}", f"{base['bas']['mean']:.3f}", f"{plus['bas']['mean']:.3f}"),
        (f"{beat['transition_jerk_mean']['mean']:.0f}", f"{base['transition_jerk_mean']['mean']:.0f}", f"{plus['transition_jerk_mean']['mean']:.0f}"),
        (f"{beat['foot_sliding_cm_s']['mean']:.1f}", f"{base['foot_sliding_cm_s']['mean']:.1f}", f"{plus['foot_sliding_cm_s']['mean']:.1f}"),
        (f"{beat['pfc_score']['mean']:.2f}", f"{base['pfc_score']['mean']:.2f}", f"{plus['pfc_score']['mean']:.2f}"),
    ]

    x = np.arange(len(metrics))
    w = 0.25
    b_vals = [m[1] for m in metrics]
    s_vals = [m[2] for m in metrics]
    p_vals = [m[3] for m in metrics]

    r1 = ax1.bar(x - w, b_vals, width=w, color="#38bdf8", edgecolor="#1e293b", lw=0.7, label="Beat-Only (Baseline)")
    r2 = ax1.bar(x, s_vals, width=w, color="#0d9488", edgecolor="#1e293b", lw=0.7, label="StyleMMD (Frozen Main)")
    r3 = ax1.bar(x + w, p_vals, width=w, color="#7c3aed", edgecolor="#1e293b", lw=1.0, label="StyleMMD+ (Post-Hoc Guardrail)")

    for i in range(len(metrics)):
        for bar, txt, is_bold in [(r1[i], raw_labels[i][0], False), (r2[i], raw_labels[i][1], False), (r3[i], raw_labels[i][2], True)]:
            ax1.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, txt,
                ha="center", va="bottom", fontsize=7.8, fontweight="bold" if is_bold else "normal", color="#0f172a",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in metrics])
    ax1.set_ylim(0, 0.78)
    ax1.set_ylabel("Scaled Metric Value (Raw Labels Shown)")
    ax1.set_title("(a) Post-Hoc Guardrail: -28% TrJerk & -20% PFC")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    # --- Panel (b): 10-Agent Crowd Audio-Reaction Frontier ---
    pts = [
        ("Fixed Crowd\n(Random Loops)", crowd["fixed_crowd"], "#94a3b8", (22, -6)),
        ("Beat-Only Crowd\n(Clone Collapse)", crowd["beat_only_crowd"], "#38bdf8", (-105, 16)),
        ("StyleMMD+ Crowd\n(5 Personas × 2)", crowd["stylemmd_crowd"], "#7c3aed", (-148, -42)),
    ]
    for name, m, col, offset in pts:
        bx = m["mean_bas"]
        by = m["pairwise_3d_pose_dist_m"]
        dissim = m["pairwise_clip_jaccard_dissim"] * 100
        jerk = m["mean_trjerk"]
        sz = 180 + 5.5 * dissim
        ax2.scatter(bx, by, s=sz, color=col, edgecolor="#0f172a", lw=1.8 if "StyleMMD" in name else 1.0, alpha=0.92, zorder=4)
        ax2.annotate(
            f"{name}\nDissim={dissim:.1f}% · TrJerk={jerk:.0f}\nCPU={m['cpu_ms_per_agent']:.0f}ms/agent",
            (bx, by), xytext=offset, textcoords="offset points", fontsize=7.9,
            fontweight="bold" if "StyleMMD" in name else "normal",
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.9),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, alpha=0.94),
        )

    ax2.set_xlim(0.39, 0.635)
    ax2.set_ylim(0.125, 0.285)
    ax2.set_xlabel("Crowd Mean Beat Alignment Score (BAS) ↑", fontweight="bold")
    ax2.set_ylabel("Pairwise 3D Pose Diversity (m) ↑", fontweight="bold")
    ax2.set_title("(b) 10-Agent Crowd Audio-Reaction Frontier (mLH4)")
    ax2.grid(True, linestyle="--", alpha=0.35)

    out_path = PROJ / "outputs" / "fig5_posthoc_and_crowd.png"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
