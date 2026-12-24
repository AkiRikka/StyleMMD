"""Generate publication-grade 300-DPI figures for the Poster and NeurIPS Final Report.

Outputs:
  - outputs/fig1_main_comparison.png       : 4-panel main comparison & ablations (6 conditions, +/- std)
  - outputs/fig2_pareto_tradeoff.png       : BAS vs Transition Jerk & Style Fidelity frontier
  - outputs/fig3_causal_style_contrast.png : Same-track ("lazy hip-hop" vs "sharper on the beat") waveform contrast
  - outputs/fig4_pipeline.png              : Clean vector-quality System Architecture Pipeline diagram
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))

from src.audio_features import analyze_audio
from src.choreographer import ClipLibrary, generate_audio_style
from src.style_compiler import compile_style_instruction

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

COND_ORDER = [
    "fixed",
    "beat_only",
    "audio_style",
    "ablation_lexical_compiler",
    "ablation_no_style_trans",
    "ablation_no_pose_cost",
]

COND_LABELS = {
    "fixed": "Fixed",
    "beat_only": "Beat\nOnly",
    "audio_style": "Ours\n(LLM)",
    "ablation_lexical_compiler": "Lexical",
    "ablation_no_style_trans": "w/o Style\nTrans.",
    "ablation_no_pose_cost": "w/o Pose\nCost",
}

COND_COLORS = {
    "fixed": "#94a3b8",
    "beat_only": "#38bdf8",
    "audio_style": "#0d9488",
    "ablation_lexical_compiler": "#6366f1",
    "ablation_no_style_trans": "#f59e0b",
    "ablation_no_pose_cost": "#ef4444",
}


def plot_fig1_main_comparison(summary: dict, out_path: Path):
    conds = [c for c in COND_ORDER if c in summary["conditions"]]
    labels = [COND_LABELS[c] for c in conds]
    colors = [COND_COLORS[c] for c in conds]

    panels = [
        ("bas", "Beat Alignment Score (BAS) ↑"),
        ("transition_jerk_mean", "Transition Jerk (m/s³) ↓"),
        ("foot_sliding_cm_s", "Foot Sliding (cm/s) ↓"),
        ("genre_match_rate", "Independent Style Match ↑"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.4), constrained_layout=True)
    x = np.arange(len(conds))

    for ax, (mkey, title) in zip(axes, panels):
        means = [summary["conditions"][c][mkey]["mean"] for c in conds]
        stds = [summary["conditions"][c][mkey]["std"] for c in conds]
        bars = ax.bar(
            x, means, yerr=stds, capsize=3.5, width=0.64,
            color=colors, edgecolor="#0f172a", linewidth=0.8, alpha=0.93,
            error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
        )
        ours_idx = conds.index("audio_style")
        bars[ours_idx].set_linewidth(2.2)
        bars[ours_idx].set_edgecolor("#042f2e")

        ax.set_title(title, pad=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.grid(axis="y", linestyle="--", alpha=0.32)
        ax.set_axisbelow(True)

        y_max = max(m + s for m, s in zip(means, stds))
        ax.set_ylim(0, max(y_max * 1.24, 0.1))
        for xi, m, s in zip(x, means, stds):
            if mkey == "bas":
                fmt = f"{m:.3f}"
            elif mkey == "genre_match_rate":
                fmt = f"{m*100:.0f}%"
            else:
                fmt = f"{m:.1f}"
            ax.text(
                xi, m + s + y_max * 0.03, fmt,
                ha="center", va="bottom", fontsize=8.4,
                fontweight="bold" if xi == ours_idx else "normal",
            )

    model_tag = summary.get("model_id", summary.get("backend", "LLM"))
    fig.suptitle(
        f"Controlled Comparison & Ablations on 12 Frozen Held-Out AIST++ Cases (2 Seeds · LLM Compiler: {model_tag})",
        fontsize=12.8, fontweight="bold", y=1.04,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_pareto(summary: dict, out_path: Path):
    conds = [c for c in COND_ORDER if c in summary["conditions"]]
    fig, ax = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)

    offsets = {
        "fixed": (10, -24),
        "beat_only": (12, -26),
        "audio_style": (-120, 14),
        "ablation_lexical_compiler": (12, 12),
        "ablation_no_style_trans": (-110, -28),
        "ablation_no_pose_cost": (10, 14),
    }

    for c in conds:
        jerk = summary["conditions"][c]["transition_jerk_mean"]["mean"]
        bas = summary["conditions"][c]["bas"]["mean"]
        style = summary["conditions"][c]["genre_match_rate"]["mean"]
        slide = summary["conditions"][c]["foot_sliding_cm_s"]["mean"]
        size = 180 + 700 * style
        ax.scatter(
            jerk, bas, s=size, color=COND_COLORS[c], edgecolor="#0f172a",
            linewidth=2.2 if c == "audio_style" else 1.1, alpha=0.92, zorder=4,
        )
        short = COND_LABELS[c].replace("\n", " ")
        ox, oy = offsets.get(c, (12, 12))
        ax.annotate(
            f"{short}\n(Style={style*100:.0f}%, Slide={slide:.1f})",
            (jerk, bas), xytext=(ox, oy),
            textcoords="offset points", fontsize=8.2,
            fontweight="bold" if c == "audio_style" else "normal",
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COND_COLORS[c], alpha=0.92),
        )

    ax.invert_xaxis()
    ax.set_xlabel("Transition Jerk (m/s³) — Right (Lower) is Smoother →", fontweight="bold")
    ax.set_ylabel("Beat Alignment Score (BAS) — Higher is Better ↑", fontweight="bold")
    ax.set_title("Alignment–Smoothness–Style Frontier (Bubble Size = Style Match)", pad=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_causal_contrast(summary: dict, out_path: Path):
    library = ClipLibrary(PROJ / "data" / "clips")
    audio = analyze_audio(PROJ / "data" / "audio" / "heldout_wav" / "mLH4.wav", beats_per_phrase=4)
    backend = summary.get("backend", "auto")

    spec_lazy = compile_style_instruction("lazy hip-hop", bpm=audio.bpm, energy=audio.mean_energy, backend=backend, proj_dir=PROJ)
    spec_sharp = compile_style_instruction("sharper on the beat", bpm=audio.bpm, energy=audio.mean_energy, backend=backend, proj_dir=PROJ)

    res_lazy = generate_audio_style(library, audio, "mLH4", spec_lazy, seed=0)
    res_sharp = generate_audio_style(library, audio, "mLH4", spec_sharp, seed=0)

    def smooth_speed(joints, fps=30.0):
        v = np.linalg.norm(np.diff(joints, axis=0), axis=-1).mean(axis=1) * fps
        return gaussian_filter1d(v, sigma=1.2)

    v_lazy = smooth_speed(res_lazy.joints)
    v_sharp = smooth_speed(res_sharp.joints)
    t_grid = np.arange(len(v_lazy)) / 30.0

    mask = (t_grid >= 2.0) & (t_grid <= 10.0)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 4.9), sharex=True, constrained_layout=True)

    for bt in audio.beat_times:
        if 2.0 <= bt <= 10.0:
            ax1.axvline(bt, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.65)
            ax2.axvline(bt, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.65)

    cp = summary.get("contrast_pair_mLH4", {})
    s_info = cp.get("case11_lh4_sharp_contrast", {})
    l_info = cp.get("case02_lh4_lazy", {})

    lbl_s = (
        f'Prompt: "sharper on the beat" ({spec_sharp.transition_frames}f {spec_sharp.transition_easing}, '
        f'warp={spec_sharp.accent_warp_strength:.2f}) → BAS={s_info.get("bas", 0):.3f}, Sharp={s_info.get("realized_sharpness", 0):.1f}'
    )
    lbl_l = (
        f'Prompt: "lazy hip-hop" ({spec_lazy.transition_frames}f {spec_lazy.transition_easing}, '
        f'phase={spec_lazy.beat_phase_offset_ms:+.0f}ms) → BAS={l_info.get("bas", 0):.3f}, Sharp={l_info.get("realized_sharpness", 0):.1f}'
    )

    ax1.plot(t_grid[mask], v_sharp[mask], color="#0d9488", linewidth=2.1, label=lbl_s)
    ax1.fill_between(t_grid[mask], 0, v_sharp[mask], color="#0d9488", alpha=0.14)
    ax1.set_ylabel("3D Joint Speed (m/s)")
    ax1.set_title('Causal Language Control on Identical Held-Out Track mLH4 (117.5 BPM) · Dotted Lines = librosa Beats', pad=8)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.25)

    ax2.plot(t_grid[mask], v_lazy[mask], color="#7c3aed", linewidth=2.1, label=lbl_l)
    ax2.fill_between(t_grid[mask], 0, v_lazy[mask], color="#7c3aed", alpha=0.14)
    ax2.set_ylabel("3D Joint Speed (m/s)")
    ax2.set_xlabel("Time (seconds)")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.25)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_pipeline(out_path: Path, model_id: str = "gpt-6.2-astra"):
    """Draw a clean vector-style Method Architecture Diagram for Poster & Report."""
    fig, ax = plt.subplots(figsize=(14.5, 5.15), constrained_layout=True)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(-0.28, 5.10)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#0f172a"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=3,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="top", fontsize=10.2, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + h - 0.72, body, ha="center", va="top", fontsize=8.6, color="#334155", linespacing=1.35, zorder=4)

    def arrow(x1, y1, x2, y2, color="#334155"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.8, color=color),
            zorder=2,
        )

    # Column 1: Inputs
    box(0.2, 2.55, 2.55, 1.55, "1a. Audio Track", "librosa beat_track()\n4-beat phrases, BPM,\nRMS energy & onsets", "#e0f2fe", "#0284c7", "#0369a1")
    box(0.2, 0.45, 2.55, 1.55, "1b. Style Instruction", '"sharper on the beat"\n"lazy hip-hop"\n"anime idol arms"', "#f3e8ff", "#7c3aed", "#6d28d9")

    # Column 2: LLM Compiler
    box(3.35, 0.45, 2.85, 1.85, f"2. LLM Style Compiler", f"({model_id})\nTyped ChoreographySpec:\n• Genre & kinematic targets\n• Phase offset, warp, easing\n• Blend frames & sharpness", "#ede9fe", "#6d28d9", "#5b21b6")

    # Column 2 top: Clip Library
    box(3.35, 2.75, 2.85, 1.35, "AIST++ Clip Library", "72 active 4-beat clips\n(0% held-out overlap)\nKinematics + Captions", "#f1f5f9", "#475569", "#1e293b")

    # Column 3: Diverse Beam Search
    box(6.8, 1.25, 2.55, 2.15, "3. Motion-Graph Search", "Diverse Beam Search (b=32):\nAudio BPM/Energy Cost\n+ Style Genre/Kin Cost\n+ Pose Continuity Cost\n+ Anti-Repeat (100% uniq)", "#ccfbf1", "#0d9488", "#0f766e")

    # Column 4: Style Transition Engine
    box(9.9, 1.25, 2.25, 2.15, "4. Style Transitions", "• Beat-accent time-warp\n• Phase pocket offset\n• SLERP snap/smooth\n• Velocity shaping\n• Foot-contact lock", "#fef3c7", "#d97706", "#b45309")

    # Column 5: Outputs
    box(12.65, 2.45, 1.65, 1.55, "5a. MMD Stage", "Exact A-pose VMD\n+ Style fingers\n+ Beat morphs\n3-Way WebGL", "#dcfce7", "#16a34a", "#15803d")
    box(12.65, 0.50, 1.65, 1.55, "5b. Eval Suite", "Independent 3D:\nBAS, TrJerk,\nFoot Sliding,\nBlind Judge", "#fee2e2", "#dc2626", "#b91c1c")

    # Arrows (clean, non-overlapping, zero box crossings)
    # 1a. Audio Track -> 2. LLM Style Compiler (BPM & energy context)
    arrow(2.85, 2.70, 3.25, 2.15, "#0284c7")
    # 1a. Audio Track -> 3. Motion-Graph Search (clean high top arc well above AIST++ Library)
    ax.annotate(
        "", xy=(8.05, 3.50), xytext=(1.55, 4.20),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.8, color="#0284c7", connectionstyle="arc3,rad=-0.23"),
        zorder=2,
    )
    ax.text(4.85, 4.88, "4-beat phrases, BPM & RMS energy", ha="center", va="center", fontsize=8.6, color="#0369a1", fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="#e0f2fe", ec="#7dd3fc", lw=0.8), zorder=5)

    # 1b. Style Instruction -> 2. LLM Style Compiler
    arrow(2.85, 1.22, 3.25, 1.22, "#7c3aed")
    # AIST++ Clip Library -> 3. Motion-Graph Search (single crisp grey arrow)
    arrow(6.30, 3.25, 6.70, 2.85, "#475569")
    # 2. LLM Style Compiler -> 3. Motion-Graph Search (single crisp purple arrow)
    arrow(6.30, 1.65, 6.70, 1.95, "#6d28d9")
    # Direct timing/transition link from LLM Compiler -> Style Transitions (clean bottom arc)
    ax.annotate(
        "", xy=(11.0, 1.18), xytext=(4.8, 0.42),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.8, color="#7c3aed", connectionstyle="arc3,rad=0.13"),
        zorder=2,
    )
    ax.text(8.1, -0.02, "Timing & Transition Controls (phase, warp, easing, sharpness)", ha="center", va="center", fontsize=8.8, color="#5b21b6", fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="#f5f3ff", ec="#c4b5fd", lw=0.8), zorder=5)

    arrow(9.45, 2.32, 9.80, 2.32, "#0d9488")
    arrow(12.25, 2.65, 12.55, 3.10, "#16a34a")
    arrow(12.25, 1.95, 12.55, 1.35, "#dc2626")

    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    out_dir = PROJ / "outputs"
    summary = json.loads((out_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    plot_fig1_main_comparison(summary, out_dir / "fig1_main_comparison.png")
    plot_fig2_pareto(summary, out_dir / "fig2_pareto_tradeoff.png")
    plot_fig3_causal_contrast(summary, out_dir / "fig3_causal_style_contrast.png")
    plot_fig4_pipeline(out_dir / "fig4_pipeline.png", model_id=summary.get("model_id", "gpt-6.2-astra"))
    print("Generated fig1, fig2, fig3, fig4 cleanly at 300 DPI.")


if __name__ == "__main__":
    main()
