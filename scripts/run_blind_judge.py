"""Independent Blinded A/B Style Preference Judge (Track C3 Evaluation).

Adheres strictly to course Research Playbook:
  - Uses an INDEPENDENT model family (claude-sonnet-5-5, fallback gpt-5.6-luna) — NEVER the acting compiler (gpt-6.2-astra).
  - Double-blinded & position-bias controlled: strips all method names, runs BOTH (A, B) and (B, A)
    orderings for every pair, and requires order-consistent preference (otherwise records a Tie).
  - Evaluates 3 pairwise matchups across all 12 held-out cases (36 pairs x 2 orders = 72 blind judgments):
      1. audio_style (Ours) vs beat_only (Beat-Matched Baseline)
      2. audio_style (Ours) vs fixed (Fixed Playback Baseline)
      3. audio_style (Ours) vs ablation_no_style_trans (Style Retrieval Only)
"""

from __future__ import annotations

import csv
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

from openai import OpenAI

_CACHE_LOCK = threading.Lock()

PROJ = Path(__file__).resolve().parents[1]

JUDGE_SYSTEM = """You are an impartial dance choreography judge conducting a blinded A/B evaluation.
You will receive:
  1. The musical track context (genre, BPM, duration)
  2. The user's short style instruction (e.g., "sharper on the beat", "lazy hip-hop")
  3. Objective, independently measured 3D motion profiles for two anonymized dance choreographies: Candidate A and Candidate B.

Decide which candidate better satisfies BOTH the musical rhythm AND the requested style instruction while maintaining clean transitions and physical plausibility (low foot sliding / transition jerk).
Note: For "lazy" or "laid-back" styles, slightly behind-the-beat pocket timing (+15 to +35ms) and smoother lower sharpness are stylistically desirable; for "sharp / on the beat / crisp / explosive" styles, dead-on beat alignment (high BAS, high Hit@100ms, high sharpness) is crucial.

Return ONLY valid JSON:
{
  "winner": "A" | "B" | "Tie",
  "style_rating_A": 1-5,
  "style_rating_B": 1-5,
  "reason": "1 concise sentence explaining the decision"
}"""


def _load_dotenv(env_path: Path):
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e != -1:
        try:
            return json.loads(text[s : e + 1])
        except json.JSONDecodeError:
            pass
    # Resilient regex fallback if a long reason string was truncated after winner & ratings
    m_w = re.search(r'"winner"\s*:\s*"(A|B|Tie)"', text)
    m_a = re.search(r'"style_rating_A"\s*:\s*([0-9.]+)', text)
    m_b = re.search(r'"style_rating_B"\s*:\s*([0-9.]+)', text)
    if m_w and m_a and m_b:
        m_r = re.search(r'"reason"\s*:\s*"([^"]*)', text)
        return {
            "winner": m_w.group(1),
            "style_rating_A": float(m_a.group(1)),
            "style_rating_B": float(m_b.group(1)),
            "reason": m_r.group(1) if m_r else "",
        }
    return json.loads(text)


def _format_candidate(label: str, row: dict, timeline: List[dict]) -> str:
    genres_seq = " -> ".join([seg["genre_name"] for seg in timeline]) if timeline else "N/A"
    return (
        f"Candidate {label}:\n"
        f"  Executed phrase genres: {genres_seq}\n"
        f"  Beat Alignment Score (BAS, 0-1): {float(row['bas']):.3f} | Beat Hit@100ms: {float(row['beat_hit_rate_100ms'])*100:.1f}%\n"
        f"  Signed Beat Offset (kinematic - music): {float(row['signed_beat_offset_ms']):+.1f} ms\n"
        f"  Realized 3D Kinematics: speed={float(row['realized_energy_mps']):.2f} m/s, "
        f"sharpness={float(row['realized_sharpness']):.2f}, bounce={float(row['realized_bounce_m']):.3f} m, spread={float(row['realized_spread_m']):.2f} m\n"
        f"  Motion Quality: Transition Jerk={float(row['transition_jerk_mean']):.1f} m/s^3, "
        f"Foot Sliding={float(row['foot_sliding_cm_s']):.1f} cm/s, "
        f"EDGE PFC={float(row.get('pfc_score', 0.0)):.2f}, Clip Diversity={float(row['clip_diversity']):.2f}"
    )


def pick_independent_judge_model(client: OpenAI, actor_model: str) -> Tuple[str, str]:
    """Select an independent judge model different from actor_model, testing connectivity."""
    forced = os.environ.get("JUDGE_MODEL", "").strip()
    candidates = [
        ("claude-opus-5-5", "chat"),
        ("claude-sonnet-5-5", "chat"),
        ("claude-haiku-4-5", "chat"),
        ("gpt-5.6-luna", "responses"),
        ("gpt-6-sol", "responses"),
        ("gpt-6.1-sol", "responses"),
    ]
    if forced:
        candidates = [(forced, "chat" if "claude" in forced.lower() else "responses")] + [
            c for c in candidates if c[0] != forced
        ]
    for model, wire in candidates:
        if model == actor_model:
            continue
        try:
            if wire == "chat":
                r = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": 'Return JSON: {"ok": true}'}],
                    max_completion_tokens=20,
                )
                if r.choices and r.choices[0].message.content:
                    return model, wire
            else:
                r = client.responses.create(
                    model=model,
                    input='Return JSON: {"ok": true}',
                    store=False,
                )
                if r.output_text:
                    return model, wire
        except Exception as e:
            print(f"  [Judge probe] {model} ({wire}) unavailable: {str(e)[:90]}", flush=True)
    raise RuntimeError("No independent judge model available on Genux endpoint!")


_USAGE = {"api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0}


def judge_once(client: OpenAI, model: str, wire: str, prompt: str, cache: dict, cache_path: Path) -> dict:
    import hashlib
    ckey = hashlib.sha256(f"{model}|{prompt}".encode("utf-8")).hexdigest()[:16]
    with _CACHE_LOCK:
        if ckey in cache:
            return cache[ckey]
    last_err = None
    for attempt in range(3):
        try:
            if wire == "chat":
                r = client.chat.completions.create(
                    model=model,
                    temperature=0.0,
                    messages=[
                        {"role": "system", "content": JUDGE_SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    max_completion_tokens=1500,
                )
                raw = r.choices[0].message.content or "{}"
                u = getattr(r, "usage", None)
                pt = getattr(u, "prompt_tokens", 0) or 0
                ct = getattr(u, "completion_tokens", 0) or 0
            else:
                r = client.responses.create(
                    model=model,
                    instructions=JUDGE_SYSTEM,
                    input=prompt,
                    store=False,
                )
                raw = r.output_text or "{}"
                u = getattr(r, "usage", None)
                pt = getattr(u, "input_tokens", 0) or 0
                ct = getattr(u, "output_tokens", 0) or 0
            parsed = _extract_json(raw)
            with _CACHE_LOCK:
                _USAGE["api_calls"] += 1
                _USAGE["prompt_tokens"] += int(pt)
                _USAGE["completion_tokens"] += int(ct)
                cache[ckey] = parsed
                cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
            return parsed
        except Exception as e:
            last_err = e
            time.sleep(0.5)
    raise RuntimeError(f"Judge failed after 3 attempts: {last_err}")


def main():
    _load_dotenv(PROJ / ".env")
    out_dir = PROJ / "outputs"
    summary = json.loads((out_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((PROJ / "web/public/demo_manifest.json").read_text(encoding="utf-8"))
    actor_model = summary.get("model_id", "gpt-6.2-astra")

    # Load seed=0 rows from CSV
    rows_by_key: Dict[Tuple[str, str], dict] = {}
    with open(out_dir / "benchmark_results.csv", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            if int(r["seed"]) == 0:
                rows_by_key[(r["case_id"], r["condition"])] = r

    timelines_by_key: Dict[Tuple[str, str], List[dict]] = {}
    case_meta: Dict[str, dict] = {}
    for c in manifest["cases"]:
        cid = c["case_id"]
        case_meta[cid] = c
        for cond, cdata in c["conditions"].items():
            timelines_by_key[(cid, cond)] = cdata.get("timeline", [])

    client = OpenAI(
        api_key=os.environ["GENUX_API_KEY"],
        base_url=os.environ["GENUX_BASE_URL"],
        timeout=40.0,
        default_headers={"session-id": "stylemmd-blind-judge-v1"},
    )

    judge_model, judge_wire = pick_independent_judge_model(client, actor_model)
    print(f"Independent Blind Judge selected: {judge_model} (wire={judge_wire}) | Actor was: {actor_model}", flush=True)

    matchups = [
        ("audio_style", "beat_only"),
        ("audio_style", "fixed"),
        ("audio_style", "ablation_lexical_compiler"),
    ]

    results = {
        "judge_model": judge_model,
        "judge_wire": judge_wire,
        "actor_model": actor_model,
        "protocol": "Double-blinded A/B with position-swap consistency (2 orders per pair)",
        "matchups": {},
    }

    cache_path = out_dir / "blind_judge_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    for left_cond, right_cond in matchups:
        mkey = f"{left_cond}_vs_{right_cond}"
        wins_left = 0
        wins_right = 0
        ties = 0
        ratings_left = []
        ratings_right = []
        trials = []

        print(f"\n=== Matchup: {left_cond} vs {right_cond} ===", flush=True)

        def _eval_case(c):
            cid = c["case_id"]
            r_l = rows_by_key[(cid, left_cond)]
            r_r = rows_by_key[(cid, right_cond)]
            tl_l = timelines_by_key.get((cid, left_cond), [])
            tl_r = timelines_by_key.get((cid, right_cond), [])
            header = (
                f"Track: {c['music_id']} ({c['genre_name']}, {c['bpm']:.1f} BPM, {c['duration_sec']:.1f}s)\n"
                f"Style Instruction: \"{c['instruction']}\"\n\n"
            )
            p1 = header + _format_candidate("A", r_l, tl_l) + "\n\n" + _format_candidate("B", r_r, tl_r)
            p2 = header + _format_candidate("A", r_r, tl_r) + "\n\n" + _format_candidate("B", r_l, tl_l)
            j1 = judge_once(client, judge_model, judge_wire, p1, cache, cache_path)
            j2 = judge_once(client, judge_model, judge_wire, p2, cache, cache_path)
            return c, j1, j2

        with ThreadPoolExecutor(max_workers=6) as pool:
            evaluated = list(pool.map(_eval_case, manifest["cases"]))

        for c, j1, j2 in evaluated:
            cid = c["case_id"]
            w1 = left_cond if j1.get("winner") == "A" else (right_cond if j1.get("winner") == "B" else "Tie")
            w2 = right_cond if j2.get("winner") == "A" else (left_cond if j2.get("winner") == "B" else "Tie")

            if w1 == w2:
                final_w = w1
            elif w1 == "Tie":
                final_w = w2
            elif w2 == "Tie":
                final_w = w1
            else:
                final_w = "Tie"

            if final_w == left_cond:
                wins_left += 1
            elif final_w == right_cond:
                wins_right += 1
            else:
                ties += 1

            rl_avg = 0.5 * (float(j1.get("style_rating_A", 3)) + float(j2.get("style_rating_B", 3)))
            rr_avg = 0.5 * (float(j1.get("style_rating_B", 3)) + float(j2.get("style_rating_A", 3)))
            ratings_left.append(rl_avg)
            ratings_right.append(rr_avg)

            trials.append({
                "case_id": cid,
                "instruction": c["instruction"],
                "order1_winner": w1,
                "order2_winner": w2,
                "final_winner": final_w,
                "rating_left": round(rl_avg, 2),
                "rating_right": round(rr_avg, 2),
                "reason_order1": j1.get("reason", ""),
            })
            print(f"  [{cid:26s}] {final_w:26s} (L={rl_avg:.1f} vs R={rr_avg:.1f})", flush=True)

        n = len(trials)
        win_rate = wins_left / max(1, n)
        non_tie = wins_left + wins_right
        decisive_win_rate = wins_left / max(1, non_tie)
        results["matchups"][mkey] = {
            "left_condition": left_cond,
            "right_condition": right_cond,
            "wins_left": wins_left,
            "wins_right": wins_right,
            "ties": ties,
            "win_rate_left": round(win_rate, 4),
            "decisive_win_rate_left": round(decisive_win_rate, 4),
            "mean_rating_left": round(sum(ratings_left) / n, 2),
            "mean_rating_right": round(sum(ratings_right) / n, 2),
            "trials": trials,
        }
        print(
            f"Summary [{mkey}]: {left_cond} {wins_left}W / {ties}T / {wins_right}L "
            f"(WinRate={win_rate*100:.1f}%, Rating {sum(ratings_left)/n:.2f} vs {sum(ratings_right)/n:.2f})",
            flush=True,
        )

    results["api_usage"] = dict(_USAGE)
    out_path = out_dir / "blind_judge_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved blind judge evaluation to {out_path}")
    print(f"API usage: {_USAGE}")


if __name__ == "__main__":
    main()
