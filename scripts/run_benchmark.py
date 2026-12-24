"""Run the full frozen 12-case held-out benchmark across all 6 conditions (x 2 seeds).

Conditions:
  1. fixed                     : Fixed cyclic playback at native speed (audio & style agnostic)
  2. beat_only                 : Beat-matched Viterbi retrieval + default linear transitions
  3. audio_style               : Ours — LLM Style Compiler (gpt-6.2-astra) + Audio/Style DP + Style Transitions
  4. ablation_lexical_compiler : Ablation — Lexical keyword rules instead of LLM compiler
  5. ablation_no_style_trans   : Ablation — LLM Style retrieval ONLY (default transitions, no beat warping)
  6. ablation_no_pose_cost     : Ablation — LLM Full WITHOUT motion-graph pose continuity cost (w_pose=0)

Produces:
  - outputs/benchmark_results.csv      : Per-clip objective scores (BAS, Jerk, Foot Sliding, Style)
  - outputs/benchmark_summary.json     : Mean +/- std summary table + causal contrast + LLM cost stats
  - web/public/vmd/*.vmd               : Authentic MMD binary .vmd files with style fingers & facial morphs
  - web/public/demo_manifest.json      : Full manifest for the interactive 3-way Web MMD Stage & Blind Eval UI
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))

from src.audio_features import analyze_audio
from src.choreographer import (
    ClipLibrary,
    generate_audio_style,
    generate_beat_matched,
    generate_fixed_playback,
)
from src.metrics import evaluate_choreography
from src.smpl_mmd import export_vmd
from src.style_compiler import compile_style_instruction

# 12 Frozen Evaluation Cases with independent ground-truth expected_genres (frozen before LLM calls)
EVAL_CASES = [
    {
        "case_id": "case01_po1_sharp",
        "music_id": "mPO1",
        "instruction": "sharper on the beat",
        "expected_genres": ["gPO", "gLO", "gKR"],
        "category": "canonical",
        "note": "Canonical brief prompt on Pop track (89 BPM)",
    },
    {
        "case_id": "case02_lh4_lazy",
        "music_id": "mLH4",
        "instruction": "lazy hip-hop",
        "expected_genres": ["gMH", "gLH"],
        "category": "canonical",
        "note": "Canonical brief prompt on LA Hip-hop track (117.5 BPM)",
    },
    {
        "case_id": "case03_lo2_snappy",
        "music_id": "mLO2",
        "instruction": "crisp snappy funky hits",
        "expected_genres": ["gLO", "gPO"],
        "category": "style_direct",
        "note": "Lock track (99.4 BPM) with crisp funky accents",
    },
    {
        "case_id": "case04_mh3_laidback",
        "music_id": "mMH3",
        "instruction": "laid-back late-night groove",
        "expected_genres": ["gMH", "gLH", "gJS"],
        "category": "metaphorical",
        "note": "Middle Hip-hop (107.7 BPM) with relaxed pocket groove",
    },
    {
        "case_id": "case05_jb5_graceful",
        "music_id": "mJB5",
        "instruction": "graceful floating lyrical flow",
        "expected_genres": ["gJB", "gJS", "gWA"],
        "category": "style_direct",
        "note": "Ballet Jazz (129.2 BPM) with flowing extensions",
    },
    {
        "case_id": "case06_kr2_explosive",
        "music_id": "mKR2",
        "instruction": "explosive aggressive heavy impact",
        "expected_genres": ["gKR", "gBR", "gLO"],
        "category": "style_direct",
        "note": "Krump (99.4 BPM) with high-energy hard hits",
    },
    {
        "case_id": "case07_ho5_upbeat",
        "music_id": "mHO5",
        "instruction": "fast upbeat club footwork",
        "expected_genres": ["gHO", "gBR", "gLO"],
        "category": "style_direct",
        "note": "House (107.7 BPM) with nimble bouncy footwork",
    },
    {
        "case_id": "case08_wa0_theatrical",
        "music_id": "mWA0",
        "instruction": "dramatic theatrical anime idol arms",
        "expected_genres": ["gWA", "gJS", "gJB"],
        "category": "metaphorical",
        "note": "Waack (80.7 BPM) with wide expressive arm lines",
    },
    {
        "case_id": "case09_br0_athletic",
        "music_id": "mBR0",
        "instruction": "energetic rhythmic street swagger",
        "expected_genres": ["gBR", "gLH", "gKR", "gHO"],
        "category": "metaphorical",
        "note": "Break (107.7 BPM) with athletic toprock",
    },
    {
        "case_id": "case10_js3_sleek",
        "music_id": "mJS3",
        "instruction": "sleek smooth stage waves",
        "expected_genres": ["gJS", "gJB", "gLH", "gWA"],
        "category": "metaphorical",
        "note": "Street Jazz (112.3 BPM) with smooth idol flair",
    },
    {
        "case_id": "case11_lh4_sharp_contrast",
        "music_id": "mLH4",
        "instruction": "sharper on the beat",
        "expected_genres": ["gPO", "gLO", "gKR"],
        "category": "contrast_pair",
        "note": "Same track as case02 (mLH4) with opposite prompt: isolates language control",
    },
    {
        "case_id": "case12_ho5_conflict_stress",
        "music_id": "mHO5",
        "instruction": "slow dreamy floating ballet",
        "expected_genres": ["gJB", "gJS"],
        "category": "stress_conflict",
        "note": "Deliberate style-audio conflict stress test on fast House track",
    },
]

CONDITIONS = [
    "fixed",
    "beat_only",
    "audio_style",
    "ablation_lexical_compiler",
    "ablation_no_style_trans",
    "ablation_no_pose_cost",
]

WEB_CONDITIONS = {"fixed", "beat_only", "audio_style"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["auto", "llm", "lexical"], default="llm")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    out_dir = PROJ / "outputs"
    vmd_dir = PROJ / "web" / "public" / "vmd"
    out_dir.mkdir(parents=True, exist_ok=True)
    vmd_dir.mkdir(parents=True, exist_ok=True)

    library = ClipLibrary(PROJ / "data" / "clips")
    heldout_tracks = {
        t["music_id"]: t
        for t in json.loads((PROJ / "data" / "heldout_tracks.json").read_text(encoding="utf-8"))
    }

    audio_cache = {}
    for mid, tinfo in heldout_tracks.items():
        audio_cache[mid] = analyze_audio(PROJ / tinfo["wav_rel"], beats_per_phrase=4)

    rows: List[Dict] = []
    demo_cases: List[Dict] = []
    llm_specs_log: List[Dict] = []

    print(f"Running {len(EVAL_CASES)} cases x {len(CONDITIONS)} conditions x {args.seeds} seeds (backend={args.backend})...", flush=True)

    for case in EVAL_CASES:
        cid = case["case_id"]
        mid = case["music_id"]
        instr = case["instruction"]
        exp_genres = case["expected_genres"]
        audio = audio_cache[mid]

        # Primary compiled spec (LLM) + Lexical ablation spec
        spec = compile_style_instruction(
            instruction=instr,
            bpm=audio.bpm,
            energy=audio.mean_energy,
            backend=args.backend,
            proj_dir=PROJ,
        )
        spec_lex = compile_style_instruction(
            instruction=instr,
            bpm=audio.bpm,
            energy=audio.mean_energy,
            backend="lexical",
            proj_dir=PROJ,
        )
        llm_specs_log.append({
            "case_id": cid,
            "instruction": instr,
            "model_id": spec.model_id,
            "latency_ms": spec.latency_ms,
            "prompt_tokens": spec.prompt_tokens,
            "completion_tokens": spec.completion_tokens,
            "rationale": spec.rationale,
            "phase_ms": spec.beat_phase_offset_ms,
            "warp": spec.accent_warp_strength,
            "trans_f": spec.transition_frames,
            "easing": spec.transition_easing,
            "sharp_gain": spec.sharpness_gain,
        })

        case_web_entry = {
            "case_id": cid,
            "music_id": mid,
            "genre_name": heldout_tracks[mid]["genre_name"],
            "instruction": instr,
            "expected_genres": exp_genres,
            "category": case["category"],
            "note": case["note"],
            "duration_sec": audio.duration_sec,
            "bpm": audio.bpm,
            "beat_times": audio.beat_times,
            "audio_url": f"/audio/{mid}.mp3",
            "spec": spec.model_dump(),
            "conditions": {},
        }

        for cond in CONDITIONS:
            for seed in range(args.seeds):
                if cond == "fixed":
                    res = generate_fixed_playback(library, audio, mid, instr, fps=args.fps, seed=seed)
                elif cond == "beat_only":
                    res = generate_beat_matched(library, audio, mid, instr, fps=args.fps, seed=seed)
                elif cond == "audio_style":
                    res = generate_audio_style(
                        library, audio, mid, spec,
                        condition_name="audio_style", fps=args.fps, seed=seed,
                        enable_style_transitions=True, enable_pose_cost=True,
                    )
                elif cond == "ablation_lexical_compiler":
                    res = generate_audio_style(
                        library, audio, mid, spec_lex,
                        condition_name="ablation_lexical_compiler", fps=args.fps, seed=seed,
                        enable_style_transitions=True, enable_pose_cost=True,
                    )
                elif cond == "ablation_no_style_trans":
                    res = generate_audio_style(
                        library, audio, mid, spec,
                        condition_name="ablation_no_style_trans", fps=args.fps, seed=seed,
                        enable_style_transitions=False, enable_pose_cost=True,
                    )
                elif cond == "ablation_no_pose_cost":
                    res = generate_audio_style(
                        library, audio, mid, spec,
                        condition_name="ablation_no_pose_cost", fps=args.fps, seed=seed,
                        enable_style_transitions=True, enable_pose_cost=False,
                    )
                else:
                    raise ValueError(cond)

                metrics = evaluate_choreography(
                    joints=res.joints,
                    music_beat_times=audio.beat_times,
                    boundary_frames=res.boundary_frames,
                    selected_clips=res.selected_clips,
                    reference_spec=spec,
                    expected_genres=exp_genres,
                    fps=float(args.fps),
                )

                row = {
                    "case_id": cid,
                    "music_id": mid,
                    "category": case["category"],
                    "instruction": instr,
                    "condition": cond,
                    "seed": seed,
                    "compiler_backend": spec_lex.compiler_backend if cond == "ablation_lexical_compiler" else spec.compiler_backend,
                    "model_id": spec_lex.model_id if cond == "ablation_lexical_compiler" else spec.model_id,
                    **metrics,
                }
                rows.append(row)

                if seed == 0 and cond in WEB_CONDITIONS:
                    vmd_filename = f"{cid}_{cond}.vmd"
                    if cond == "audio_style":
                        if spec.target_sharpness >= 0.70 and spec.transition_easing == "snap":
                            mmd_style = "sharp_hit"
                        elif max(spec.genre_weights.get("gJB", 0), spec.genre_weights.get("gJS", 0), spec.genre_weights.get("gWA", 0)) >= 0.70:
                            mmd_style = "graceful_idol"
                        else:
                            mmd_style = "hiphop_chill"
                    else:
                        mmd_style = "neutral"
                    export_vmd(
                        res.poses,
                        res.trans,
                        vmd_dir / vmd_filename,
                        style_energy=spec.target_energy if cond == "audio_style" else audio.mean_energy,
                        style_mode=mmd_style,
                        beat_times=audio.beat_times if cond != "fixed" else None,
                    )
                    case_web_entry["conditions"][cond] = {
                        "vmd_url": f"/vmd/{vmd_filename}",
                        "metrics": metrics,
                        "timeline": res.selected_clips,
                    }

        demo_cases.append(case_web_entry)
        c_scores = {r["condition"]: r for r in rows if r["case_id"] == cid and r["seed"] == 0}
        print(
            f"  [{cid:26s}] ({spec.model_id:13s} {spec.latency_ms:5.0f}ms) "
            f"BAS: fix={c_scores['fixed']['bas']:.3f} beat={c_scores['beat_only']['bas']:.3f} "
            f"ours={c_scores['audio_style']['bas']:.3f} lex={c_scores['ablation_lexical_compiler']['bas']:.3f} | "
            f"GTMatch: beat={c_scores['beat_only']['genre_match_rate']:.2f} -> ours={c_scores['audio_style']['genre_match_rate']:.2f}",
            flush=True,
        )

    # Save per-clip CSV
    csv_path = out_dir / "benchmark_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metric_keys = [
        "bas",
        "beat_hit_rate_100ms",
        "mean_abs_beat_err_ms",
        "transition_jerk_mean",
        "transition_jerk_p95",
        "foot_sliding_cm_s",
        "pfc_score",
        "genre_match_rate",
        "genre_affinity_mean",
        "style_kinematic_match",
        "clip_diversity",
    ]
    llm_rows = [r for r in rows if r["condition"] == "audio_style"]
    summary: Dict[str, Dict] = {
        "backend": llm_rows[0]["compiler_backend"],
        "model_id": llm_rows[0]["model_id"],
        "num_cases": len(EVAL_CASES),
        "num_seeds": args.seeds,
        "llm_cost": {
            "total_calls": len(llm_specs_log),
            "mean_latency_ms": round(float(np.mean([x["latency_ms"] for x in llm_specs_log])), 1),
            "total_prompt_tokens": int(sum(x["prompt_tokens"] for x in llm_specs_log)),
            "total_completion_tokens": int(sum(x["completion_tokens"] for x in llm_specs_log)),
        },
        "llm_specs": llm_specs_log,
        "conditions": {},
        "contrast_pair_mLH4": {},
    }

    print("\n================ BENCHMARK SUMMARY (12 Held-Out Cases x 2 Seeds) ================")
    header = f"{'Condition':26s} | {'BAS ↑':11s} | {'Hit@100 ↑':11s} | {'TrJerk ↓':11s} | {'FootSld ↓':11s} | {'GTStyle ↑':11s} | {'KinMatch ↑':11s}"
    print(header)
    print("-" * len(header))
    for cond in CONDITIONS:
        sub = [r for r in rows if r["condition"] == cond]
        agg = {}
        for mk in metric_keys:
            vals = np.array([r[mk] for r in sub], dtype=np.float64)
            agg[mk] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std()), 4)}
        summary["conditions"][cond] = agg
        print(
            f"{cond:26s} | "
            f"{agg['bas']['mean']:.3f}±{agg['bas']['std']:.3f} | "
            f"{agg['beat_hit_rate_100ms']['mean']:.3f}±{agg['beat_hit_rate_100ms']['std']:.3f} | "
            f"{agg['transition_jerk_mean']['mean']:5.1f}±{agg['transition_jerk_mean']['std']:4.1f} | "
            f"{agg['foot_sliding_cm_s']['mean']:5.1f}±{agg['foot_sliding_cm_s']['std']:4.1f} | "
            f"{agg['genre_match_rate']['mean']:.3f}±{agg['genre_match_rate']['std']:.3f} | "
            f"{agg['style_kinematic_match']['mean']:.3f}±{agg['style_kinematic_match']['std']:.3f}"
        )

    for cid_pair in ["case02_lh4_lazy", "case11_lh4_sharp_contrast"]:
        sub = [r for r in rows if r["case_id"] == cid_pair and r["condition"] == "audio_style" and r["seed"] == 0][0]
        summary["contrast_pair_mLH4"][cid_pair] = {
            "instruction": sub["instruction"],
            "bas": sub["bas"],
            "signed_beat_offset_ms": sub["signed_beat_offset_ms"],
            "realized_sharpness": sub["realized_sharpness"],
            "realized_energy_mps": sub["realized_energy_mps"],
            "transition_jerk_mean": sub["transition_jerk_mean"],
            "foot_sliding_cm_s": sub["foot_sliding_cm_s"],
        }

    print("\n--- Causal Contrast on Identical Track mLH4 (117.5 BPM) ---")
    for k, v in summary["contrast_pair_mLH4"].items():
        print(f"  {v['instruction']:22s} | Sharpness={v['realized_sharpness']:.2f} | Energy={v['realized_energy_mps']:.2f} m/s | BeatOffset={v['signed_beat_offset_ms']:+.1f}ms | BAS={v['bas']:.3f}")

    print("\n--- LLM Cost Stats ---")
    print(" ", summary["llm_cost"])

    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (PROJ / "web" / "public" / "demo_manifest.json").write_text(
        json.dumps({"summary": summary, "cases": demo_cases}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved results to {csv_path}, benchmark_summary.json, and web/public/demo_manifest.json")


if __name__ == "__main__":
    main()
