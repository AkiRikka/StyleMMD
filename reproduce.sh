#!/usr/bin/env bash
# One-command offline reproduction of StyleMMD tables and figures
# (Uses deterministically cached gpt-6.2-astra specs in outputs/llm_cache.json; zero API spend, zero GPU.)
set -euo pipefail

PY="${PYTHON_BIN:-.venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

echo "[1/5] Checking held-out audio & leak-free 72-clip AIST++ library..."
if [ ! -f "data/clips/clips_data.npz" ]; then
  "$PY" scripts/download_heldout_audio.py
  "$PY" scripts/build_clip_library.py
fi

echo "[2/5] Running frozen 12-case x 6-condition x 2-seed benchmark (Table 1)..."
"$PY" scripts/run_benchmark.py --backend llm --seeds 2

echo "[3/5] Running post-hoc StyleMMD+ guardrail & 10-agent crowd benchmark (Table 3, Fig. 3)..."
"$PY" scripts/run_posthoc_and_crowd.py

echo "[4/5] Analyzing 6-rater human blind A/B study vs. claude-opus-5-5 (Table 2)..."
"$PY" scripts/analyze_human_blind.py

echo "[5/5] Regenerating all 300-DPI paper figures..."
"$PY" scripts/plot_results.py
"$PY" scripts/plot_paper_extras.py

echo ""
echo "Reproduction complete! Key outputs:"
echo "  - outputs/benchmark_summary.json"
echo "  - outputs/posthoc_and_crowd_results.json"
echo "  - outputs/blind_judge_results.json"
echo "  - outputs/fig1_main_comparison.png .. outputs/fig5_posthoc_and_crowd.png"
