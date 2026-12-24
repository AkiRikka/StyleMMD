"""Post-hoc Error-Driven Guardrail (StyleMMD+) & Multi-Persona Crowd Reaction Benchmark.

Strictly separated from the frozen 12-case main benchmark (zero modification to
outputs/benchmark_summary.json or outputs/benchmark_results.csv; zero new LLM API calls).

Evaluates two follow-up studies for Section 5.5 and Section 6 of the Final Report:
  1. StyleMMD+ (Post-Hoc Error-Driven Guardrail):
     Tests Tempo-Aware Warp Floor + Boundary-Tapered Sharpness + C2 Smooth Transition Guard
     on the 12 cached LLM specs (2 seeds), isolating gains on the 3 converged failure cases
     (#5, #7, #12) and verifying whether Transition Jerk drops below Beat-Only while
     preserving BAS, Foot Sliding, 98.8% GT Style, and the mLH4 causal contrast.
  2. Low-Cost Diverse Crowd Audio-Reaction Baseline (Games / Film / Virtual Concerts):
     Simulates a 10-agent crowd reacting to the same 16s held-out track (mLH4, 117.5 BPM)
     under Fixed Crowd, Beat-Only Crowd, and StyleMMD Diverse-Persona Crowd (5 cached
     personas x 2 seeds), measuring pairwise 3D pose diversity, clip Jaccard dissimilarity,
     BAS, Foot Sliding, PFC, CPU wall-clock time/agent, and amortized API cost at N=1..100.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))

from scripts.run_benchmark import EVAL_CASES
from src.audio_features import analyze_audio
from src.choreographer import (
    ClipLibrary,
    generate_audio_style,
    generate_beat_matched,
    generate_fixed_playback,
)
from src.metrics import evaluate_choreography
from src.style_compiler import compile_style_instruction


def run_posthoc_guardrail(library: ClipLibrary, tracks_by_id: Dict, audio_cache: Dict) -> Dict:
    print("=== 1. Post-Hoc Error-Driven Guardrail (StyleMMD+) ===", flush=True)
    cache_path = PROJ / "outputs" / "llm_cache.json"

    per_case = {}
    all_base, all_plus = [], []
    fail_ids = {"case05_jb5_graceful", "case07_ho5_upbeat", "case12_ho5_conflict_stress"}

    for case in EVAL_CASES:
        cid = case["case_id"]
        mid = case["music_id"]
        audio = audio_cache[mid]
        spec = compile_style_instruction(
            instruction=case["instruction"],
            bpm=audio.bpm,
            energy=audio.mean_energy,
            backend="llm",
            proj_dir=PROJ,
        )

        b_rows, p_rows = [], []
        for seed in (0, 1):
            r_base = generate_audio_style(
                library, audio, mid, spec,
                condition_name="audio_style", fps=30, seed=seed,
                enable_style_transitions=True, enable_pose_cost=True, tempo_guardrail=False,
            )
            m_base = evaluate_choreography(
                r_base.joints, audio.beat_times, r_base.boundary_frames, r_base.selected_clips,
                reference_spec=spec, expected_genres=case["expected_genres"], fps=30.0,
            )
            b_rows.append(m_base)
            all_base.append(m_base)

            r_plus = generate_audio_style(
                library, audio, mid, spec,
                condition_name="audio_style_guardrail", fps=30, seed=seed,
                enable_style_transitions=True, enable_pose_cost=True, tempo_guardrail=True,
            )
            m_plus = evaluate_choreography(
                r_plus.joints, audio.beat_times, r_plus.boundary_frames, r_plus.selected_clips,
                reference_spec=spec, expected_genres=case["expected_genres"], fps=30.0,
            )
            p_rows.append(m_plus)
            all_plus.append(m_plus)

        def avg(rows, key):
            return round(float(np.mean([r[key] for r in rows])), 4)

        per_case[cid] = {
            "instruction": case["instruction"],
            "bpm": round(audio.bpm, 1),
            "is_converged_failure": cid in fail_ids,
            "base_bas": avg(b_rows, "bas"),
            "plus_bas": avg(p_rows, "bas"),
            "base_trjerk": avg(b_rows, "transition_jerk_mean"),
            "plus_trjerk": avg(p_rows, "transition_jerk_mean"),
            "base_slide": avg(b_rows, "foot_sliding_cm_s"),
            "plus_slide": avg(p_rows, "foot_sliding_cm_s"),
            "base_pfc": avg(b_rows, "pfc_score"),
            "plus_pfc": avg(p_rows, "pfc_score"),
            "base_sharp": avg(b_rows, "realized_sharpness"),
            "plus_sharp": avg(p_rows, "realized_sharpness"),
            "base_offset_ms": avg(b_rows, "signed_beat_offset_ms"),
            "plus_offset_ms": avg(p_rows, "signed_beat_offset_ms"),
            "plus_gt_style": avg(p_rows, "genre_match_rate"),
        }
        flag = " [FAIL-CASE]" if cid in fail_ids else ""
        print(
            f"  {cid:26s}{flag:12s} | BAS {per_case[cid]['base_bas']:.3f} -> {per_case[cid]['plus_bas']:.3f} "
            f"| TrJerk {per_case[cid]['base_trjerk']:5.1f} -> {per_case[cid]['plus_trjerk']:5.1f} "
            f"| Slide {per_case[cid]['base_slide']:4.1f} -> {per_case[cid]['plus_slide']:4.1f} "
            f"| PFC {per_case[cid]['base_pfc']:.2f} -> {per_case[cid]['plus_pfc']:.2f}",
            flush=True,
        )

    def agg(rows):
        keys = [
            "bas", "beat_hit_rate_100ms", "transition_jerk_mean",
            "foot_sliding_cm_s", "pfc_score", "genre_match_rate", "clip_diversity",
        ]
        return {
            k: {
                "mean": round(float(np.mean([r[k] for r in rows])), 4),
                "std": round(float(np.std([r[k] for r in rows])), 4),
            }
            for k in keys
        }

    base_agg = agg(all_base)
    plus_agg = agg(all_plus)
    print("\n  [ALL 12 CASES SUMMARY]")
    for k in ["bas", "transition_jerk_mean", "foot_sliding_cm_s", "pfc_score", "genre_match_rate"]:
        print(f"    {k:22s}: StyleMMD={base_agg[k]['mean']:.3f} (+/-{base_agg[k]['std']:.3f})  ->  StyleMMD+={plus_agg[k]['mean']:.3f} (+/-{plus_agg[k]['std']:.3f})")

    return {
        "overall_base": base_agg,
        "overall_plus": plus_agg,
        "per_case": per_case,
    }


def compute_crowd_metrics(results: List, audio) -> Dict:
    """Measure pairwise 3D pose diversity, clip Jaccard diversity, and average quality across N crowd agents."""
    N = len(results)
    min_T = min(len(r.joints) for r in results)
    # Root-centered 3D poses (N, T, 24, 3) so diversity measures body motion, not global stage translation
    rel_joints = np.stack([r.joints[:min_T] - r.joints[:min_T, 0:1, :] for r in results], axis=0)

    pair_l2 = []
    pair_jacc_dissim = []
    for i in range(N):
        clips_i = {c["clip_id"] for c in results[i].selected_clips}
        for j in range(i + 1, N):
            # Mean per-joint Euclidean distance across frames (in meters)
            d = np.linalg.norm(rel_joints[i] - rel_joints[j], axis=-1).mean()
            pair_l2.append(float(d))
            clips_j = {c["clip_id"] for c in results[j].selected_clips}
            union = len(clips_i | clips_j)
            inter = len(clips_i & clips_j)
            pair_jacc_dissim.append(1.0 - (inter / max(1, union)))

    evals = [
        evaluate_choreography(r.joints, audio.beat_times, r.boundary_frames, r.selected_clips, reference_spec=r.spec, fps=30.0)
        for r in results
    ]
    all_unique_clips = len({c["clip_id"] for r in results for c in r.selected_clips})

    return {
        "num_agents": N,
        "pairwise_3d_pose_dist_m": round(float(np.mean(pair_l2)), 4),
        "pairwise_clip_jaccard_dissim": round(float(np.mean(pair_jacc_dissim)), 4),
        "unique_clips_used_across_crowd": int(all_unique_clips),
        "mean_bas": round(float(np.mean([e["bas"] for e in evals])), 4),
        "mean_trjerk": round(float(np.mean([e["transition_jerk_mean"] for e in evals])), 2),
        "mean_slide_cm_s": round(float(np.mean([e["foot_sliding_cm_s"] for e in evals])), 2),
        "mean_pfc": round(float(np.mean([e["pfc_score"] for e in evals])), 3),
    }


def run_crowd_benchmark(library: ClipLibrary, tracks_by_id: Dict, audio_cache: Dict) -> Dict:
    print("\n=== 2. Low-Cost Diverse Crowd Audio-Reaction Benchmark (10 Agents on mLH4) ===", flush=True)
    mid = "mLH4"
    audio = audio_cache[mid]
    cache_path = PROJ / "outputs" / "llm_cache.json"

    # Load 5 distinct cached persona specs (zero new LLM calls!)
    persona_cases = [
        ("case02_lh4_lazy", "mLH4", "lazy hip-hop"),
        ("case11_lh4_sharp_contrast", "mLH4", "sharper on the beat"),
        ("case06_kr2_explosive", "mKR2", "explosive aggressive heavy impact"),
        ("case08_wa0_theatrical", "mWA0", "dramatic theatrical anime idol arms"),
        ("case10_js3_sleek", "mJS3", "sleek smooth stage waves"),
    ]
    specs = []
    for _, src_mid, inst in persona_cases:
        src_audio = audio_cache[src_mid]
        sp = compile_style_instruction(
            instruction=inst,
            bpm=src_audio.bpm,
            energy=src_audio.mean_energy,
            backend="llm",
            proj_dir=PROJ,
        )
        specs.append(sp)

    # A) Fixed Crowd (10 agents, 10 seeds cycling fixed clips)
    t0 = time.perf_counter()
    fixed_agents = [generate_fixed_playback(library, audio, mid, "crowd", fps=30, seed=s) for s in range(10)]
    t_fixed_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    m_fixed = compute_crowd_metrics(fixed_agents, audio)
    m_fixed["cpu_ms_per_agent"] = round(t_fixed_ms, 1)

    # B) Beat-Only Crowd (10 agents, 10 seeds of beat_only)
    t0 = time.perf_counter()
    beat_agents = [generate_beat_matched(library, audio, mid, "crowd", fps=30, seed=s) for s in range(10)]
    t_beat_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    m_beat = compute_crowd_metrics(beat_agents, audio)
    m_beat["cpu_ms_per_agent"] = round(t_beat_ms, 1)

    # C) StyleMMD+ Diverse-Persona Crowd (5 cached personas x 2 seeds = 10 agents)
    t0 = time.perf_counter()
    style_agents = []
    for p_idx, sp in enumerate(specs):
        for s in range(2):
            res = generate_audio_style(
                library, audio, mid, sp,
                condition_name=f"crowd_p{p_idx}_s{s}", fps=30, seed=p_idx * 10 + s,
                enable_style_transitions=True, enable_pose_cost=True, tempo_guardrail=True,
            )
            style_agents.append(res)
    t_style_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    m_style = compute_crowd_metrics(style_agents, audio)
    m_style["cpu_ms_per_agent"] = round(t_style_ms, 1)

    # Amortized LLM cost for K=5 cached personas across crowd sizes M=1, 10, 50, 100
    # Empirical average from benchmark_summary: 14,902 / 12 = 1,242 tokens/call (~$0.0054/call)
    tokens_5_personas = 5 * 1242
    cost_5_personas_usd = 5 * (0.065 / 12.0)  # ~$0.0271 total for 5 persona compiles
    scaling = {}
    for M in (1, 10, 50, 100):
        scaling[str(M)] = {
            "total_llm_tokens": tokens_5_personas if M >= 5 else M * 1242,
            "total_api_cost_usd": round(cost_5_personas_usd if M >= 5 else M * (0.065 / 12.0), 5),
            "cost_per_agent_usd": round((cost_5_personas_usd if M >= 5 else M * (0.065 / 12.0)) / M, 6),
            "total_cpu_time_sec": round(M * t_style_ms / 1000.0, 2),
        }

    for name, m in [("Fixed Crowd (10)", m_fixed), ("Beat-Only Crowd (10)", m_beat), ("StyleMMD+ Crowd (5 personas x 2)", m_style)]:
        print(
            f"  {name:34s} | PoseDiv={m['pairwise_3d_pose_dist_m']:.3f}m | ClipDissim={m['pairwise_clip_jaccard_dissim']*100:5.1f}% "
            f"| UniqClips={m['unique_clips_used_across_crowd']:2d} | BAS={m['mean_bas']:.3f} "
            f"| TrJerk={m['mean_trjerk']:5.1f} | Slide={m['mean_slide_cm_s']:4.1f} | CPU={m['cpu_ms_per_agent']:5.1f}ms/agent",
            flush=True,
        )

    return {
        "track": mid,
        "bpm": round(audio.bpm, 1),
        "fixed_crowd": m_fixed,
        "beat_only_crowd": m_beat,
        "stylemmd_crowd": m_style,
        "amortized_scaling": scaling,
    }


def main():
    library = ClipLibrary(PROJ / "data" / "clips")
    tracks_meta = json.loads((PROJ / "data" / "heldout_tracks.json").read_text(encoding="utf-8"))
    tracks_by_id = {t["music_id"]: t for t in tracks_meta}
    audio_cache = {}
    for mid, t in tracks_by_id.items():
        audio_cache[mid] = analyze_audio(PROJ / "data" / "audio" / "heldout_wav" / f"{mid}.wav")

    posthoc = run_posthoc_guardrail(library, tracks_by_id, audio_cache)
    crowd = run_crowd_benchmark(library, tracks_by_id, audio_cache)

    out = {"posthoc_guardrail": posthoc, "crowd_reaction_benchmark": crowd}
    out_path = PROJ / "outputs" / "posthoc_and_crowd_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
