# StyleMMD: Audio and Style Instruction Conditioned Choreography for 3D MMD Digital Humans

[![Course](https://img.shields.io/badge/CUHK--SZ-CSC5051%20%2F%20MDS5110%20%2F%20CSC6052%20(Fall%202026)-7030A0)]()
[![Track](https://img.shields.io/badge/Track-C3%20Digital%20Human%20Dance-0D9488)]()

**Repository:** https://github.com/AkiRikka/StyleMMD  
**Course:** Natural Language Processing (Fall 2026), Track C3 — Audio & Style-Conditioned Digital Human Choreography

---

## Research Question

> *Does conditioning **both** motion-clip retrieval and continuous transition/timing shaping on audio plus a short natural-language style instruction (e.g., `"sharper on the beat"`, `"lazy hip-hop"`) improve beat alignment, physical plausibility, and blinded style preference over beat-matched retrieval alone?*

Beyond single-avatar choreography, StyleMMD also provides a **low-cost, diverse crowd audio-reaction baseline for games, film, and virtual concerts**: compiling just 5 reusable LLM style personas once (~\$0.027 total, amortized to **\$0.00027/agent** for 100 agents) + CPU-only Diverse Beam Search (**222 ms/agent**, zero GPU) breaks the clone-crowd collapse of beat-only retrieval (**+51% 3D pose diversity**, **+36.9 pp clip dissimilarity**) while simultaneously improving beat alignment, transition jerk, and foot sliding.

---

## Headline Results

### 1. Frozen 12-Case Held-Out Benchmark (72 Leak-Free AIST++ Clips × 2 Seeds)

| Condition | BAS ↑ | TrJerk (m/s³) ↓ | Slide (cm/s) ↓ | PFC ↓ | GT Style ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fixed Playback | 0.442 ± 0.061 | 865.8 ± 21.7 | 70.7 ± 8.8 | 4.28 ± 0.84 | 30.0% |
| Beat-Matched Retrieval | 0.529 ± 0.056 | 433.7 ± 48.1 | 57.5 ± 9.3 | 2.40 ± 0.56 | 28.4% |
| **Audio + Style (Ours, `gpt-6.2-astra`)** | **0.559 ± 0.108** | 522.8 ± 195.3 | **49.4 ± 25.5** | 2.67 ± 1.66 | **98.8%** |
| ↳ w/ Lexical Compiler | 0.572 ± 0.112 | 489.7 ± 183.7 | 48.8 ± 24.9 | 2.05 ± 0.90 | 85.9% |
| ↳ w/o Style Transitions | 0.528 ± 0.067 | 425.3 ± 128.4 | 53.7 ± 25.7 | 2.42 ± 1.29 | 98.8% |
| ↳ w/o Pose Continuity | 0.567 ± 0.120 | 583.7 ± 227.6 | 50.9 ± 23.8 | 3.19 ± 2.41 | 98.8% |
| *StyleMMD+ (Post-Hoc Guardrail, Sec. 5.4)* | *0.555 ± 0.105* | ***375.2 ± 131.2*** | *49.8 ± 26.1* | ***2.13 ± 1.18*** | *98.8%* |

### 2. Double-Blinded Preference Audits (`Audio+Style` vs. Baselines)

| Blinded Audit | W–T–L | Decisive Win% | Notes / Agreement |
| :--- | :---: | :---: | :--- |
| Human Blind A/B (All 6 Raters, `N=72`) | 37–2–33 | 52.9% | 5W–4T–3L cases (wins both `#2` lazy & `#11` sharp on `mLH4`) |
| ↳ Side-Unbiased Raters (3/6, `N=36`) | **21–1–14** | **60.0%** | Excludes 3 raters with `p < 0.04` L/R side bias |
| `claude-opus-5-5` vs. Beat-Only (24 swap) | **9–1–2** | **81.8%** | Rating **3.71 vs. 2.67** · **75.0%** human agreement ($\kappa = 0.37$) |
| `claude-opus-5-5` vs. Fixed / vs. Lexical | **12–0–0 / 6–3–3** | **100% / 66.7%** | Rating 3.96 vs. 2.29 / 3.46 vs. 3.42 (exact losses: `#5, #7, #12`) |

### 3. Application Benchmark: 10-Agent Crowd Audio-Reaction (`mLH4`, 117.5 BPM)

| 10-Agent Crowd Strategy | 3D Pose Div ↑ | Clip Dissim ↑ | Uniq Clips | BAS ↑ | TrJerk ↓ | Slide ↓ | CPU/Agent |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed Crowd (random loops) | 0.255 m | 97.6% | 63 | 0.431 | 911.9 | 46.4 | 34.2 ms |
| Beat-Only Crowd (10 seeds) | 0.152 m | 46.0% | 16 | 0.539 | 436.0 | 52.6 | 177.0 ms |
| **StyleMMD+ Crowd (5 personas × 2)** | **0.229 m** | **82.9%** | **34** | **0.587** | **388.3** | **44.3** | 221.8 ms |

---

## One-Command Offline Reproduction (Zero GPU, Zero API Spend)

All compiled `gpt-6.2-astra` specs (`outputs/llm_cache.json`), `claude-opus-5-5` blind judge caches (`outputs/blind_judge_cache.json`), and all 6 anonymized human evaluation logs (`outputs/human_votes/*.json`) are included in this repository so every table and figure reproduces offline without API keys.

### 1. Setup Environment (Python 3.12, CPU-only)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Requires `ffmpeg` on PATH if downloading raw AIST++ held-out `.mp4` videos to extract `.wav`/`.mp3`.)*

### 2. Reproduce All Tables & Figures
```bash
chmod +x reproduce.sh
./reproduce.sh
```
Or run individual steps:
```bash
# Step A: Fetch 10 held-out AIST++ audio tracks & build 0%-leakage 72-clip library
.venv/bin/python scripts/download_heldout_audio.py
.venv/bin/python scripts/build_clip_library.py

# Step B: Run frozen 12-case x 6-condition x 2-seed benchmark (Table 1)
.venv/bin/python scripts/run_benchmark.py --backend llm --seeds 2

# Step C: Run post-hoc StyleMMD+ guardrail & 10-agent crowd study (Table 3, Fig. 3)
.venv/bin/python scripts/run_posthoc_and_crowd.py

# Step D: Run 6-rater human blind study & Opus-5.5 agreement audit (Table 2)
.venv/bin/python scripts/analyze_human_blind.py

# Step E: Regenerate all 300-DPI paper figures
.venv/bin/python scripts/plot_results.py
.venv/bin/python scripts/plot_paper_extras.py
```

### 3. Optional: Re-Run Live LLM Compiler / Blind Judge APIs
Copy `.env.example` to `.env`, set `GENUX_API_KEY` / `GENUX_BASE_URL` (any OpenAI-compatible endpoint), remove the relevant cache file, and run:
```bash
.venv/bin/python scripts/run_benchmark.py --backend llm --seeds 2
JUDGE_MODEL=claude-opus-5-5 .venv/bin/python scripts/run_blind_judge.py
```

### 4. Launch Local 3-Way Web MMD Stage
Due to third-party MMD creator redistribution terms, `.pmx` avatar files are excluded from this repository. Place your own MMD PMX model under `web/public/models/sakuraba_ema/` (or update `MODELS` in `web/src/main.js`), then run:
```bash
cd web && npm install && npm run dev
# Open http://127.0.0.1:5173/ (or http://127.0.0.1:5173/?mode=blind)
```

---

## Repository Structure

```text
├── src/
│   ├── audio_features.py           # librosa beat tracking, 4-beat phrases, RMS energy & onsets
│   ├── style_compiler.py           # Pydantic ChoreographySpec, LLM compiler + cache, lexical ablation
│   ├── choreographer.py            # History-Aware Diverse Beam Search, beat warping, SLERP, StyleMMD+
│   ├── smpl_mmd.py                 # SMPL 24-joint FK, exact 37.5° A-pose .vmd exporter, fingers/morphs
│   └── metrics.py                  # Independent 3D scorer (BAS, TrJerk, Foot Sliding, EDGE PFC, GT Style)
├── scripts/
│   ├── download_heldout_audio.py   # Fetches 10 held-out 16s AIST++ sFM audio tracks
│   ├── build_clip_library.py       # Builds strictly 0%-leakage 72 active upright 4-beat clips
│   ├── run_benchmark.py            # Main 12-case x 6-condition x 2-seed benchmark & VMD export
│   ├── run_blind_judge.py          # Cross-family position-swap LLM judge (claude-opus-5-5)
│   ├── analyze_human_blind.py      # Multi-rater human blind study, Wilson CI, side bias & Cohen's kappa
│   ├── run_posthoc_and_crowd.py    # Post-hoc StyleMMD+ guardrail & 10-agent crowd reaction benchmark
│   ├── plot_results.py             # Generates Fig. 1–4 at 300 DPI
│   └── plot_paper_extras.py        # Generates Fig. 5 (post-hoc guardrail + crowd frontier)
├── web/                            # Three.js (MMDLoader) 3-Way WebGL Stage & Blinded A/B Eval UI
├── outputs/                        # Frozen benchmark JSON/CSV, cached LLM/judge logs, human_votes/, figures
├── data/heldout_tracks.json        # Frozen 10 held-out test track manifest & beat metadata
├── requirements.txt                # Pinned Python 3.12 dependencies
└── reproduce.sh                    # One-command offline reproduction script
```

## Acknowledgment
Developed as the Fall 2026 Final Project for **CSC5051 / MDS5110 / CSC6052 (Natural Language Processing)** at The Chinese University of Hong Kong, Shenzhen. Motion data and audio tracks are derived from the public **AIST++** dataset (Li et al., ICCV 2021).
