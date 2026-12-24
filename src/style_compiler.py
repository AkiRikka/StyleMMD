"""LLM Style-to-Choreography Compiler (Genux / OpenAI-compatible API + Lexical Ablation Baseline).

Translates any short natural-language style instruction (e.g. "sharper on the beat",
"lazy hip-hop", "floating graceful anime idol", "robotic staccato hits") into a typed
ChoreographySpec controlling BOTH:
  1. Clip Retrieval (genre affinities, target kinematic profile, semantic descriptors), AND
  2. Timing & Transitions (beat phase offset, accent time-warp strength, transition window,
     easing curve, sharpness/smoothing gain).

All LLM calls are deterministically cached in outputs/llm_cache.json with model ID,
prompt, latency, and token counts logged for course reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

GENRE_CODES = ["gBR", "gPO", "gLO", "gMH", "gLH", "gHO", "gWA", "gKR", "gJS", "gJB"]


class ChoreographySpec(BaseModel):
    instruction: str
    rationale: str = Field(description="Brief 1-sentence choreography reasoning.")
    # --- Retrieval targets (0..1 normalized in library space) ---
    genre_weights: Dict[str, float] = Field(
        description="Affinity weights in [0, 1] for AIST++ genres: gBR,gPO,gLO,gMH,gLH,gHO,gWA,gKR,gJS,gJB"
    )
    target_energy: float = Field(ge=0.0, le=1.0, default=0.55)
    target_sharpness: float = Field(ge=0.0, le=1.0, default=0.55)
    target_bounce: float = Field(ge=0.0, le=1.0, default=0.50)
    target_spread: float = Field(ge=0.0, le=1.0, default=0.50)
    target_upper_ratio: float = Field(ge=0.0, le=1.0, default=0.50)
    style_keywords: List[str] = Field(default_factory=list)
    # --- Timing & Transition controls ("how transitions are made") ---
    beat_phase_offset_ms: float = Field(
        ge=-35.0, le=45.0, default=0.0,
        description="Timing pocket relative to beat: 0ms dead-on sharp, +25..40ms laid-back lazy hip-hop."
    )
    accent_warp_strength: float = Field(
        ge=0.0, le=1.0, default=0.75,
        description="Strength of local beat-accent time-warping (0=uniform, 1=tightly snapped to beats)."
    )
    transition_frames: int = Field(
        ge=5, le=18, default=9,
        description="Blend duration in 30fps frames (5-7 crisp snap; 12-16 smooth fluid/lazy)."
    )
    transition_easing: Literal["snap", "smooth", "linear"] = Field(
        default="smooth",
        description="Interpolation curve across clip transitions: 'snap' (steep S-curve), 'smooth' (cosine), 'linear'."
    )
    sharpness_gain: float = Field(
        ge=0.70, le=1.35, default=1.0,
        description="Motion velocity shaping: >1.0 sharpens accents/hits; <1.0 softens/smooths motion."
    )
    style_weight: float = Field(
        ge=0.2, le=2.5, default=1.4,
        description="Relative weight of style matching vs audio matching in Viterbi retrieval."
    )
    # Provenance metadata
    compiler_backend: str = "llm"
    model_id: str = ""
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


SYSTEM_PROMPT = """You are an expert dance choreographer and motion-retargeting director for a 3D MMD digital human.
Given a short natural-language style instruction and brief track metadata (BPM and energy), output ONLY a valid JSON object matching the exact schema below.

Available motion library genres (use exact keys in genre_weights, values in [0.0, 1.0]):
- gBR: Break (athletic toprock, dynamic footwork, street swagger)
- gPO: Pop (sharp muscle hits, crisp robotic isolations, staccato freezes)
- gLO: Lock (snappy funky stops, playful wrist twirls, crisp accents)
- gMH: Middle Hip-hop (relaxed old-school down-bounce, laid-back lazy pocket groove)
- gLH: LA Hip-hop (stylish urban choreography, smooth swag groove, expressive accents)
- gHO: House (fast fluid upbeat club footwork, nimble torso jacking)
- gWA: Waack (dramatic sweeping overhead arm lines, theatrical glamorous poses)
- gKR: Krump (explosive aggressive heavy stomps, intense raw chest pops)
- gJS: Street Jazz (sleek idol stage flair, stylish waves, clean jazz-pop lines)
- gJB: Ballet Jazz (graceful flowing extensions, soft lyrical turns, floating legato arms)

Design rules:
- For sharp/crisp/on-beat/robotic/staccato styles: high target_sharpness (0.75-0.95), beat_phase_offset_ms near 0 (-5 to +5), high accent_warp_strength (0.85-1.0), short transition_frames (5-7), transition_easing="snap", sharpness_gain (1.15-1.30).
- For lazy/laid-back/chill/relaxed hip-hop styles: lower target_sharpness (0.15-0.38), lower target_energy (0.20-0.42), high gMH/gLH weights, higher target_bounce (0.60-0.85), beat_phase_offset_ms positive (+18 to +35ms laid-back pocket), moderate accent_warp_strength (0.45-0.65), longer transition_frames (12-16), transition_easing="smooth", sharpness_gain (0.75-0.88).
- For flowing/lyrical/graceful/floating styles: low target_sharpness (0.10-0.30), high gJB/gJS/gWA weights, wide target_spread (0.70-0.95), long transition_frames (13-17), transition_easing="smooth", sharpness_gain (0.75-0.88).
- For explosive/aggressive/high-energy styles: high target_energy (0.80-0.98), high target_sharpness (0.75-0.95), high gKR/gBR/gHO/gLO weights, short transition_frames (5-8), transition_easing="snap", sharpness_gain (1.15-1.32).

Return ONLY JSON with keys:
{
  "rationale": "...",
  "genre_weights": {"gBR": 0.1, "gPO": 0.9, "gLO": 0.8, "gMH": 0.2, "gLH": 0.3, "gHO": 0.2, "gWA": 0.3, "gKR": 0.5, "gJS": 0.3, "gJB": 0.1},
  "target_energy": 0.75,
  "target_sharpness": 0.90,
  "target_bounce": 0.45,
  "target_spread": 0.55,
  "target_upper_ratio": 0.65,
  "style_keywords": ["sharp", "crisp", "hits", "popping", "precise"],
  "beat_phase_offset_ms": 0.0,
  "accent_warp_strength": 0.95,
  "transition_frames": 6,
  "transition_easing": "snap",
  "sharpness_gain": 1.22,
  "style_weight": 1.6
}"""


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _cache_key(instruction: str, bpm: float, energy: float, model_id: str) -> str:
    payload = f"{model_id}|{instruction.strip().lower()}|{round(bpm / 10) * 10}|{round(energy, 1)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compile_style_lexical(instruction: str, bpm: float = 110.0, energy: float = 0.5) -> ChoreographySpec:
    """Deterministic lexical/keyword-rule baseline (used for ablation: LLM Compiler vs Lexical Rules)."""
    text = instruction.lower()
    gw = {g: 0.25 for g in GENRE_CODES}
    t_energy = 0.52
    t_sharp = 0.50
    t_bounce = 0.50
    t_spread = 0.50
    t_upper = 0.50
    phase_ms = 0.0
    warp = 0.65
    trans_f = 9
    easing: Literal["snap", "smooth", "linear"] = "smooth"
    sharp_gain = 1.0
    keywords = re.findall(r"[a-z]+", text)

    if any(w in text for w in ["sharp", "crisp", "snappy", "robot", "staccato", "hit", "pop", "lock", "precise", "punch"]):
        gw.update({"gPO": 0.95, "gLO": 0.88, "gKR": 0.65, "gLH": 0.45, "gJB": 0.05, "gMH": 0.15})
        t_sharp = 0.90
        t_energy = 0.72
        t_upper = 0.70
        phase_ms = 0.0
        warp = 0.95
        trans_f = 6
        easing = "snap"
        sharp_gain = 1.24

    if any(w in text for w in ["lazy", "chill", "relaxed", "laid-back", "laid back", "slow", "groove", "mellow", "late-night"]):
        gw.update({"gMH": 0.95, "gLH": 0.88, "gJS": 0.50, "gJB": 0.45, "gKR": 0.05, "gHO": 0.15, "gPO": 0.20})
        t_energy = 0.28
        t_sharp = 0.22
        t_bounce = 0.75
        t_spread = 0.35
        phase_ms = 26.0
        warp = 0.55
        trans_f = 14
        easing = "smooth"
        sharp_gain = 0.80

    if "hip-hop" in text or "hip hop" in text or "swag" in text or "urban" in text:
        gw["gMH"] = max(gw["gMH"], 0.90)
        gw["gLH"] = max(gw["gLH"], 0.92)
        gw["gBR"] = max(gw["gBR"], 0.55)
        t_bounce = max(t_bounce, 0.72)

    if any(w in text for w in ["graceful", "ballet", "lyrical", "float", "flow", "fluid", "elegant", "soft", "gentle", "cloud", "dream"]):
        gw.update({"gJB": 0.96, "gJS": 0.78, "gWA": 0.65, "gKR": 0.05, "gBR": 0.10, "gPO": 0.15})
        t_energy = 0.38
        t_sharp = 0.18
        t_bounce = 0.22
        t_spread = 0.88
        t_upper = 0.72
        phase_ms = 8.0
        warp = 0.60
        trans_f = 15
        easing = "smooth"
        sharp_gain = 0.78

    if any(w in text for w in ["explosive", "aggressive", "heavy", "intense", "power", "wild", "raw", "krump", "hard"]):
        gw.update({"gKR": 0.96, "gBR": 0.85, "gLO": 0.75, "gHO": 0.65, "gJB": 0.05, "gMH": 0.20})
        t_energy = 0.92
        t_sharp = 0.88
        t_bounce = 0.75
        t_spread = 0.82
        phase_ms = 0.0
        warp = 0.92
        trans_f = 6
        easing = "snap"
        sharp_gain = 1.28

    if any(w in text for w in ["house", "club", "footwork", "upbeat", "fast", "party", "bounce"]):
        gw["gHO"] = max(gw["gHO"], 0.95)
        gw["gBR"] = max(gw["gBR"], 0.70)
        gw["gLO"] = max(gw["gLO"], 0.65)
        t_energy = max(t_energy, 0.78)
        t_upper = min(t_upper, 0.35)
        warp = max(warp, 0.85)
        trans_f = min(trans_f, 8)

    if any(w in text for w in ["idol", "cute", "theatrical", "dramatic", "waack", "glamorous", "stage", "anime", "jazz", "expressive"]):
        gw["gWA"] = max(gw["gWA"], 0.90)
        gw["gJS"] = max(gw["gJS"], 0.92)
        gw["gJB"] = max(gw["gJB"], 0.55)
        t_upper = max(t_upper, 0.75)
        t_spread = max(t_spread, 0.75)

    return ChoreographySpec(
        instruction=instruction,
        rationale=f"Lexical rule mapping for '{instruction}'.",
        genre_weights=gw,
        target_energy=t_energy,
        target_sharpness=t_sharp,
        target_bounce=t_bounce,
        target_spread=t_spread,
        target_upper_ratio=t_upper,
        style_keywords=keywords,
        beat_phase_offset_ms=phase_ms,
        accent_warp_strength=warp,
        transition_frames=trans_f,
        transition_easing=easing,
        sharpness_gain=sharp_gain,
        style_weight=1.5,
        compiler_backend="lexical",
        model_id="lexical-rules-v1",
    )


def compile_style_instruction(
    instruction: str,
    bpm: float = 110.0,
    energy: float = 0.5,
    backend: str = "auto",
    cache_path: Optional[Path] = None,
    proj_dir: Optional[Path] = None,
) -> ChoreographySpec:
    """Compile a style instruction via Genux/OpenAI LLM (with disk caching) or lexical baseline.

    Env vars supported (loaded from .env in project root if present):
      - GENUX_API_KEY or OPENAI_API_KEY
      - GENUX_BASE_URL or OPENAI_BASE_URL
      - GENUX_MODEL or OPENAI_MODEL (default: gpt-4o-mini)
    """
    if proj_dir is None:
        proj_dir = Path(__file__).resolve().parents[1]
    _load_dotenv(proj_dir / ".env")

    if cache_path is None:
        cache_path = proj_dir / "outputs" / "llm_cache.json"

    if backend == "lexical":
        return compile_style_lexical(instruction, bpm=bpm, energy=energy)

    api_key = os.environ.get("GENUX_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("GENUX_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    model_id = os.environ.get("GENUX_MODEL") or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"

    if not api_key:
        if backend == "llm":
            raise RuntimeError(
                "LLM backend requested but GENUX_API_KEY / OPENAI_API_KEY is not set in environment or .env"
            )
        return compile_style_lexical(instruction, bpm=bpm, energy=energy)

    # Check deterministic cache
    cache: Dict[str, dict] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    ckey = _cache_key(instruction, bpm, energy, model_id)
    if ckey in cache:
        return ChoreographySpec(**cache[ckey])

    from openai import OpenAI

    client_kwargs = {
        "api_key": api_key,
        "default_headers": {"session-id": "stylemmd-nlp-c3-session-01"},
        "timeout": 45.0,
    }
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    user_msg = (
        f"Style instruction: \"{instruction}\"\n"
        f"Track context: tempo={bpm:.1f} BPM, average audio energy={energy:.2f} (0=calm, 1=intense).\n"
        "Output ONLY the JSON ChoreographySpec."
    )

    wire_api = os.environ.get("GENUX_WIRE_API", "auto").lower()
    t0 = time.perf_counter()
    raw = "{}"
    used_model = model_id
    p_tok, c_tok = 0, 0

    def _extract_json(text: str) -> dict:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            text = text[start : end + 1]
        return json.loads(text)

    use_responses = wire_api == "responses" or (
        wire_api == "auto" and any(k in model_id.lower() for k in ["gpt-6", "gpt-5", "codex", "astra", "sol", "luna"])
    )

    if use_responses:
        resp = client.responses.create(
            model=model_id,
            instructions=SYSTEM_PROMPT,
            input=user_msg,
            store=False,
        )
        raw = resp.output_text or "{}"
        used_model = getattr(resp, "model", None) or model_id
        usage = getattr(resp, "usage", None)
        if usage is not None:
            p_tok = int(getattr(usage, "input_tokens", 0) or 0)
            c_tok = int(getattr(usage, "output_tokens", 0) or 0)
    else:
        resp = client.chat.completions.create(
            model=model_id,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        used_model = resp.model or model_id
        if resp.usage:
            p_tok = int(resp.usage.prompt_tokens or 0)
            c_tok = int(resp.usage.completion_tokens or 0)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    data = _extract_json(raw)

    # Ensure all 10 genre keys exist and are clamped
    gw_raw = data.get("genre_weights", {})
    gw = {g: float(min(1.0, max(0.0, gw_raw.get(g, 0.2)))) for g in GENRE_CODES}
    data["genre_weights"] = gw
    data["instruction"] = instruction
    data["compiler_backend"] = "llm"
    data["model_id"] = used_model
    data["latency_ms"] = round(latency_ms, 1)
    data["prompt_tokens"] = p_tok
    data["completion_tokens"] = c_tok

    spec = ChoreographySpec(**data)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache[ckey] = spec.model_dump()
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    return spec
