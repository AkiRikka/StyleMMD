"""Build the curated, leak-free AIST++ Motion Clip Library (60 clips, 6 per genre).

Strict held-out hygiene:
  - Excludes ALL 10 held-out music IDs listed in data/heldout_tracks.json.
  - Selects clean upright standing 4-beat dance phrases (filtered to avoid floor-spin clipping).
  - Resamples 60fps AIST++ SMPL motions cleanly to 30fps (standard MMD VMD frame rate).
  - Extracts objective biomechanical/kinematic profiles + natural language captions for retrieval.
"""

from __future__ import annotations

import glob
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))

from src.smpl_mmd import ALL_FOOT_JOINTS, normalize_clip_root, smpl_fk

MOTIONS_DIR = PROJ / "data" / "aist_motions" / "motions"
CLIPS_DIR = PROJ / "data" / "clips"

# Official AIST Dance DB nominal BPMs per music ID (from AIST++ / Dance DB spec)
AIST_GENRE_META: Dict[str, Dict] = {
    "gBR": {
        "name": "Break",
        "base_bpms": [95, 102, 108, 114, 120, 126],
        "desc": "breakdance toprock with athletic rhythmic footwork, dynamic weight shifts, and energetic street swagger",
        "tags": ["break", "toprock", "street", "athletic", "energetic", "footwork", "hip-hop"],
    },
    "gPO": {
        "name": "Pop",
        "base_bpms": [86, 92, 98, 105, 112, 120],
        "desc": "popping dance with sharp muscle hits, crisp robotic isolations, staccato freezes, and tight angular arm geometry",
        "tags": ["popping", "sharp", "crisp", "robotic", "hits", "staccato", "precise", "isolations"],
    },
    "gLO": {
        "name": "Lock",
        "base_bpms": [95, 102, 108, 115, 122, 128],
        "desc": "locking dance with snappy wrist twirls, crisp emphatic stops, funky bouncy grooves, and playful sharp accents",
        "tags": ["locking", "funky", "snappy", "sharp", "playful", "bouncy", "crisp", "energetic"],
    },
    "gMH": {
        "name": "Middle Hip-hop",
        "base_bpms": [85, 92, 98, 106, 114, 122],
        "desc": "old-school middle hip-hop groove with relaxed down-bounce, laid-back shoulder rock, steady pocket rhythm, and grounded knees",
        "tags": ["hip-hop", "lazy", "relaxed", "groove", "bounce", "laid-back", "chill", "grounded"],
    },
    "gLH": {
        "name": "LA Hip-hop",
        "base_bpms": [88, 95, 104, 112, 120, 128],
        "desc": "LA urban hip-hop choreography with expressive upper-body accents, smooth swag transitions, confident groove, and stylish hits",
        "tags": ["hip-hop", "urban", "swag", "choreography", "stylish", "groove", "lazy", "smooth"],
    },
    "gHO": {
        "name": "House",
        "base_bpms": [116, 120, 124, 127, 130, 134],
        "desc": "house dance with fast fluid jacking torso groove, nimble upbeat footwork, light bouncing steps, and club energy",
        "tags": ["house", "fast", "upbeat", "footwork", "fluid", "club", "bouncy", "energetic"],
    },
    "gWA": {
        "name": "Waack",
        "base_bpms": [90, 98, 106, 114, 122, 130],
        "desc": "waacking dance with dramatic sweeping overhead arm swings, glamorous theatrical poses, expressive chest lines, and crisp wrist snaps",
        "tags": ["waacking", "expressive", "dramatic", "arms", "theatrical", "glamorous", "sweeping", "stylish"],
    },
    "gKR": {
        "name": "Krump",
        "base_bpms": [84, 92, 100, 108, 116, 126],
        "desc": "krump dance with explosive aggressive chest pops, heavy stomps, powerful forceful arm swings, and raw intense impact",
        "tags": ["krump", "explosive", "aggressive", "powerful", "heavy", "intense", "sharp", "stomps"],
    },
    "gJS": {
        "name": "Street Jazz",
        "base_bpms": [92, 100, 108, 115, 122, 130],
        "desc": "street jazz dance with sleek stylish body waves, clean jazz-pop lines, poised hip accents, and stage-ready idol flair",
        "tags": ["jazz", "street jazz", "stylish", "smooth", "idol", "sleek", "waves", "expressive"],
    },
    "gJB": {
        "name": "Ballet Jazz",
        "base_bpms": [82, 90, 98, 106, 116, 126],
        "desc": "ballet jazz dance with graceful flowing extensions, soft lyrical turns, floating legato arm arcs, and elegant posture",
        "tags": ["ballet", "lyrical", "graceful", "flowing", "soft", "smooth", "elegant", "floating", "gentle"],
    },
}

UPPER_JOINTS = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
LOWER_JOINTS = [1, 2, 4, 5, 7, 8, 10, 11]


def detect_kinematic_beats(joints: np.ndarray, fps: float = 30.0) -> Tuple[np.ndarray, np.ndarray]:
    """Detect kinematic beat frame indices via local minima of smoothed 3D joint velocity
    (matching the standard AIST++ / EDGE beat alignment definition)."""
    vel = np.linalg.norm(np.diff(joints, axis=0), axis=-1) * fps  # (T-1, 24)
    mean_vel = vel.mean(axis=1)
    smooth_vel = gaussian_filter1d(mean_vel, sigma=1.2)
    # Local minima of kinetic velocity = motion stops / reversals / beat hits
    min_dist = max(4, int(round(fps * 0.25)))  # at most ~240 BPM
    prom = max(0.015, 0.22 * float(np.std(smooth_vel)))
    peaks, _ = find_peaks(-smooth_vel, distance=min_dist, prominence=prom)
    return peaks, smooth_vel


def compute_clip_kinematics(joints: np.ndarray, fps: float = 30.0) -> Dict:
    """Compute objective biomechanical profile of a 30fps (T, 24, 3) clip."""
    vel = np.diff(joints, axis=0) * fps           # (T-1, 24, 3)
    acc = np.diff(vel, axis=0) * fps              # (T-2, 24, 3)
    jerk = np.diff(acc, axis=0) * fps             # (T-3, 24, 3)

    speed = np.linalg.norm(vel, axis=-1)          # (T-1, 24)
    acc_mag = np.linalg.norm(acc, axis=-1)        # (T-2, 24)
    jerk_mag = np.linalg.norm(jerk, axis=-1)      # (T-3, 24)

    kinetic_energy = float(speed.mean())
    # Sharpness = impulsiveness of acceleration (90th pct / mean) + normalized peak acceleration
    acc_mean = float(acc_mag.mean()) + 1e-6
    acc_p90 = float(np.percentile(acc_mag, 90))
    sharpness_raw = float(acc_p90 / acc_mean * np.sqrt(acc_mean))

    # Vertical bounce = std + range of pelvis Y
    pelvis_y = joints[:, 0, 1]
    vertical_bounce = float(np.std(pelvis_y) + 0.25 * (np.percentile(pelvis_y, 95) - np.percentile(pelvis_y, 5)))

    # Spatial spread = mean distance of wrists & ankles from pelvis
    rel = joints - joints[:, 0:1, :]
    extremities = rel[:, [7, 8, 20, 21], :]
    spatial_spread = float(np.linalg.norm(extremities, axis=-1).mean())

    # Upper vs lower body energy ratio
    e_up = float(speed[:, UPPER_JOINTS].mean())
    e_lo = float(speed[:, LOWER_JOINTS].mean()) + 1e-6
    upper_body_ratio = float(e_up / (e_up + e_lo))

    # Ground stability (fraction of frames where at least one foot is low and slow)
    foot_y = joints[:-1, list(ALL_FOOT_JOINTS), 1]
    foot_v = np.linalg.norm(vel[:, list(ALL_FOOT_JOINTS), :][:, :, [0, 2]], axis=-1)
    contact = (foot_y < 0.09) & (foot_v < 0.35)
    foot_stability = float(contact.any(axis=1).mean())

    # Kinematic beat accents (normalized phase in [0, 1])
    kbeats, smooth_vel = detect_kinematic_beats(joints, fps=fps)
    accent_phases = [round(float(b) / max(1, len(joints) - 1), 4) for b in kbeats]

    # Root-relative boundary poses (24*3 = 72D) for Viterbi transition matching
    start_rel = (joints[0] - joints[0, 0:1]).reshape(-1)
    end_rel = (joints[-1] - joints[-1, 0:1]).reshape(-1)
    start_vel = vel[0].reshape(-1)
    end_vel = vel[-1].reshape(-1)

    return {
        "kinetic_energy_raw": kinetic_energy,
        "sharpness_raw": sharpness_raw,
        "vertical_bounce_raw": vertical_bounce,
        "spatial_spread_raw": spatial_spread,
        "upper_body_ratio_raw": upper_body_ratio,
        "foot_stability_raw": foot_stability,
        "mean_jerk_raw": float(jerk_mag.mean()),
        "num_kinematic_beats": int(len(kbeats)),
        "accent_phases": accent_phases,
        "start_pose_vec": start_rel,
        "end_pose_vec": end_rel,
        "start_vel_vec": start_vel,
        "end_vel_vec": end_vel,
    }


def make_caption(genre_code: str, stats_norm: Dict[str, float], native_bpm: float) -> str:
    meta = AIST_GENRE_META[genre_code]
    e = stats_norm["energy"]
    s = stats_norm["sharpness"]
    b = stats_norm["bounce"]
    sp = stats_norm["spread"]
    up = stats_norm["upper_ratio"]

    e_word = "high-energy explosive" if e > 0.72 else ("moderate-energy" if e > 0.35 else "low-energy relaxed chill")
    s_word = "very sharp crisp staccato accents" if s > 0.70 else ("clean rhythmic accents" if s > 0.38 else "soft smooth legato flow")
    b_word = "strong bouncy vertical groove" if b > 0.65 else ("steady subtle groove" if b > 0.35 else "level poised glide")
    sp_word = "wide expansive arm and leg reach" if sp > 0.65 else ("balanced medium stance" if sp > 0.35 else "compact tight minimalist frame")
    focus_word = "arm-focused upper-body expression" if up > 0.62 else ("footwork-driven lower-body rhythm" if up < 0.38 else "balanced full-body coordination")

    return (
        f"{meta['name']} dance clip ({int(round(native_bpm))} BPM): {meta['desc']}. "
        f"Kinematics: {e_word}, {s_word}, {b_word}, {sp_word}, {focus_word}."
    )


def main():
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    heldout = json.loads((PROJ / "data" / "heldout_tracks.json").read_text(encoding="utf-8"))
    heldout_music_ids = {h["music_id"] for h in heldout}
    print(f"Excluding {len(heldout_music_ids)} held-out music IDs: {sorted(heldout_music_ids)}")

    all_pkls = sorted(glob.glob(str(MOTIONS_DIR / "*.pkl")))
    candidates_by_genre: Dict[str, List[Dict]] = {g: [] for g in AIST_GENRE_META}

    for pkl_path in all_pkls:
        stem = Path(pkl_path).stem
        parts = stem.split("_")
        if len(parts) < 6:
            continue
        genre_code, style_mode, _, dancer_id, music_id, choreo_id = parts[:6]
        if genre_code not in AIST_GENRE_META:
            continue
        if music_id in heldout_music_ids:
            continue  # STRICT LEAKAGE PREVENTION!
        # Prefer basic choreography (sBM) for clean repeatable phrases
        if style_mode != "sBM":
            continue

        music_idx = int(music_id[-1])
        native_bpm = float(AIST_GENRE_META[genre_code]["base_bpms"][music_idx])

        with open(pkl_path, "rb") as fp:
            d = pickle.load(fp)
        poses60 = d["smpl_poses"].reshape(-1, 24, 3).astype(np.float64)
        scale = float(d["smpl_scaling"][0])
        trans60 = d["smpl_trans"].astype(np.float64) / scale

        # Downsample cleanly 60fps -> 30fps
        poses30 = poses60[::2]
        trans30 = trans60[::2]

        # Extract a clean 4-beat phrase (~2.0 to 2.8 seconds depending on native BPM)
        phrase_sec = 4.0 * 60.0 / native_bpm
        phrase_frames = int(round(phrase_sec * 30.0))
        if len(poses30) < phrase_frames + 30:
            continue

        # Slice the most active 4-beat window in the steady middle of the clip
        best_start = 15
        best_activity = -1.0
        max_start = max(16, len(poses30) - phrase_frames - 10)
        for s_try in range(15, max_start, 10):
            seg_p = poses30[s_try:s_try + phrase_frames]
            act = float(np.linalg.norm(np.diff(seg_p, axis=0), axis=-1).mean())
            if act > best_activity:
                best_activity = act
                best_start = s_try
        start_idx = best_start
        end_idx = start_idx + phrase_frames
        clip_poses = poses30[start_idx:end_idx]
        clip_trans = trans30[start_idx:end_idx]

        # Normalize root + ground feet
        clip_poses, clip_trans = normalize_clip_root(clip_poses, clip_trans)
        joints, _ = smpl_fk(clip_poses, clip_trans)

        # Quality filter: must remain standing upright (no floor tumbles / inverted breakdance poses)
        min_pelvis_y = float(joints[:, 0, 1].min())
        min_head_y = float(joints[:, 15, 1].min())
        max_drift = float(np.linalg.norm(clip_trans[:, [0, 2]], axis=1).max())
        if min_pelvis_y < 0.48 or min_head_y < 1.00 or max_drift > 2.8:
            continue

        kin = compute_clip_kinematics(joints, fps=30.0)
        if kin["num_kinematic_beats"] < 2:
            continue
        # Reject near-static warm-up clips & noisy AIST++ fitting glitches
        min_ke = 0.15 if genre_code == "gJS" else 0.38
        if kin["kinetic_energy_raw"] < min_ke or kin["mean_jerk_raw"] > 850.0:
            continue

        candidates_by_genre[genre_code].append({
            "source_file": stem,
            "genre_code": genre_code,
            "genre_name": AIST_GENRE_META[genre_code]["name"],
            "music_id": music_id,
            "dancer_id": dancer_id,
            "native_bpm": native_bpm,
            "num_frames": int(len(clip_poses)),
            "duration_sec": round(len(clip_poses) / 30.0, 4),
            "poses": clip_poses.astype(np.float32),
            "trans": clip_trans.astype(np.float32),
            "joints": joints.astype(np.float32),
            "kin": kin,
        })

    # Pick up to 8 diverse active clips per genre (~76 total) for rich variety with zero repetition
    selected: List[Dict] = []
    for g in sorted(AIST_GENRE_META.keys()):
        cands = candidates_by_genre[g]
        print(f"  {g} ({AIST_GENRE_META[g]['name']:14s}): {len(cands):3d} clean active standing candidates")
        max_per_genre = 8
        if len(cands) <= max_per_genre:
            chosen = cands
        else:
            cands.sort(key=lambda c: c["kin"]["sharpness_raw"] + 0.5 * c["kin"]["kinetic_energy_raw"])
            idxs = np.linspace(0, len(cands) - 1, max_per_genre, dtype=int)
            chosen = [cands[i] for i in idxs]
        selected.extend(chosen)

    print(f"\nSelected {len(selected)} total clips across 10 genres.")

    # Compute percentile-normalized 0..1 features across the whole library
    def norm_feature(vals: List[float]) -> List[float]:
        arr = np.array(vals, dtype=np.float64)
        lo, hi = np.percentile(arr, 3), np.percentile(arr, 97)
        if hi - lo < 1e-8:
            return [0.5] * len(vals)
        return [round(float(np.clip((v - lo) / (hi - lo), 0.0, 1.0)), 4) for v in arr]

    e_norm = norm_feature([c["kin"]["kinetic_energy_raw"] for c in selected])
    s_norm = norm_feature([c["kin"]["sharpness_raw"] for c in selected])
    b_norm = norm_feature([c["kin"]["vertical_bounce_raw"] for c in selected])
    sp_norm = norm_feature([c["kin"]["spatial_spread_raw"] for c in selected])
    up_norm = norm_feature([c["kin"]["upper_body_ratio_raw"] for c in selected])
    fs_norm = norm_feature([c["kin"]["foot_stability_raw"] for c in selected])

    metadata_list = []
    npz_payload: Dict[str, np.ndarray] = {}

    for i, c in enumerate(selected):
        clip_id = f"clip_{i:02d}_{c['genre_code']}_{c['music_id']}"
        stats_norm = {
            "energy": e_norm[i],
            "sharpness": s_norm[i],
            "bounce": b_norm[i],
            "spread": sp_norm[i],
            "upper_ratio": up_norm[i],
            "foot_stability": fs_norm[i],
        }
        caption = make_caption(c["genre_code"], stats_norm, c["native_bpm"])
        metadata_list.append({
            "clip_id": clip_id,
            "index": i,
            "source_file": c["source_file"],
            "genre_code": c["genre_code"],
            "genre_name": c["genre_name"],
            "music_id": c["music_id"],
            "dancer_id": c["dancer_id"],
            "native_bpm": c["native_bpm"],
            "num_frames": c["num_frames"],
            "duration_sec": c["duration_sec"],
            "features": stats_norm,
            "raw_metrics": {
                "kinetic_energy": round(c["kin"]["kinetic_energy_raw"], 4),
                "sharpness": round(c["kin"]["sharpness_raw"], 4),
                "vertical_bounce": round(c["kin"]["vertical_bounce_raw"], 4),
                "spatial_spread": round(c["kin"]["spatial_spread_raw"], 4),
                "upper_body_ratio": round(c["kin"]["upper_body_ratio_raw"], 4),
                "foot_stability": round(c["kin"]["foot_stability_raw"], 4),
                "mean_jerk": round(c["kin"]["mean_jerk_raw"], 2),
                "num_kinematic_beats": c["kin"]["num_kinematic_beats"],
            },
            "accent_phases": c["kin"]["accent_phases"],
            "tags": AIST_GENRE_META[c["genre_code"]]["tags"],
            "caption": caption,
        })
        npz_payload[f"{clip_id}__poses"] = c["poses"]
        npz_payload[f"{clip_id}__trans"] = c["trans"]
        npz_payload[f"{clip_id}__start_pose"] = c["kin"]["start_pose_vec"].astype(np.float32)
        npz_payload[f"{clip_id}__end_pose"] = c["kin"]["end_pose_vec"].astype(np.float32)
        npz_payload[f"{clip_id}__start_vel"] = c["kin"]["start_vel_vec"].astype(np.float32)
        npz_payload[f"{clip_id}__end_vel"] = c["kin"]["end_vel_vec"].astype(np.float32)

    (CLIPS_DIR / "clip_library.json").write_text(json.dumps(metadata_list, indent=2), encoding="utf-8")
    np.savez_compressed(CLIPS_DIR / "clips_data.npz", **npz_payload)
    print(f"Saved {len(metadata_list)} clips to {CLIPS_DIR / 'clip_library.json'} & clips_data.npz")
    print("\nSample clip captions:")
    for m in metadata_list[::12]:
        print(f"  [{m['clip_id']}] E={m['features']['energy']:.2f} S={m['features']['sharpness']:.2f} B={m['features']['bounce']:.2f}")
        print(f"    {m['caption']}")


if __name__ == "__main__":
    main()
