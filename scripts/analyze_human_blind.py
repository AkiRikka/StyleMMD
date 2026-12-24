"""Analyze Human Blinded A/B Preference votes exported from the Web MMD Blind Eval UI.

Computes:
  - Per-rater and aggregate Win / Tie / Loss counts (Audio+Style vs. Beat-Matched)
  - Overall Win Rate, Decisive Win Rate (excluding ties), 95% Wilson CI, Binomial test p-value
  - Agreement rate & Cohen's kappa against our independent automated judge (claude-sonnet-5-5)

Usage:
  1. Place exported JSON files from classmates in outputs/human_votes/*.json
  2. Run: .venv/bin/python scripts/analyze_human_blind.py
"""

from __future__ import annotations

import glob
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

PROJ = Path(__file__).resolve().parents[1]
VOTES_DIR = PROJ / "outputs" / "human_votes"
CLAUDE_PATH = PROJ / "outputs" / "blind_judge_results.json"


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def main():
    VOTES_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(VOTES_DIR / "*.json")))
    if not files:
        print(f"No human vote JSON files found yet in {VOTES_DIR}.")
        print("Launch the local web demo (http://127.0.0.1:5173/?mode=blind) and save exported JSONs there!")
        return

    all_votes = []
    per_case_votes = defaultdict(list)

    print(f"Loaded {len(files)} human rater files from {VOTES_DIR}:\n")
    for f in files:
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        rater = data.get("rater_id", Path(f).stem)
        votes = data.get("votes", [])
        cnt = Counter(v["winner_condition"] for v in votes)
        print(f"  [{rater:16s}] total={len(votes):2d} | Ours={cnt['audio_style']:2d} | Tie={cnt['tie']:2d} | Beat-Only={cnt['beat_only']:2d}")
        for v in votes:
            all_votes.append(v)
            per_case_votes[v["case_id"]].append(v["winner_condition"])

    tot = Counter(v["winner_condition"] for v in all_votes)
    n_all = len(all_votes)
    n_ours = tot["audio_style"]
    n_beat = tot["beat_only"]
    n_tie = tot["tie"]
    n_dec = n_ours + n_beat

    lo, hi = wilson_ci(n_ours, n_dec)
    pval = binomtest(n_ours, n_dec, p=0.5, alternative="greater").pvalue if n_dec > 0 else 1.0

    print("\n================ HUMAN BLINDED PREFERENCE SUMMARY ================")
    print(f"  Total judgments : {n_all} ({len(files)} raters)")
    print(f"  Audio+Style Wins: {n_ours} ({n_ours/max(1,n_all)*100:.1f}% overall | {n_ours/max(1,n_dec)*100:.1f}% decisive)")
    print(f"  Beat-Only Wins  : {n_beat} ({n_beat/max(1,n_all)*100:.1f}%)")
    print(f"  Ties            : {n_tie} ({n_tie/max(1,n_all)*100:.1f}%)")
    print(f"  95% Wilson CI (decisive): [{lo*100:.1f}%, {hi*100:.1f}%] | one-sided binomial p = {pval:.4g}")

    # Compute Human-Majority vs Independent Judge (Claude) agreement & Cohen's kappa
    if CLAUDE_PATH.exists():
        cj = json.loads(CLAUDE_PATH.read_text(encoding="utf-8"))
        trials = cj.get("matchups", {}).get("audio_style_vs_beat_only", {}).get("trials", [])
        y_human, y_judge = [], []
        for tr in trials:
            cid = tr["case_id"]
            if cid not in per_case_votes:
                continue
            maj = Counter(per_case_votes[cid]).most_common(1)[0][0]
            jw = tr["final_winner"].lower()
            if jw == "tie":
                jw = "tie"
            y_human.append(maj)
            y_judge.append(jw)
        if len(y_human) >= 2:
            agree = sum(a == b for a, b in zip(y_human, y_judge)) / len(y_human)
            kappa = cohen_kappa_score(y_human, y_judge) if len(set(y_human + y_judge)) > 1 else 1.0
            print(f"\n  Human-Majority vs. {cj.get('judge_model')} Agreement: {agree*100:.1f}% ({sum(a==b for a,b in zip(y_human,y_judge))}/{len(y_human)}) | Cohen's kappa = {kappa:.3f}")


if __name__ == "__main__":
    main()
