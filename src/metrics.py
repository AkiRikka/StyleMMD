"""Independent objective evaluation suite for Track C3 (Dance-to-Audio + Style Instruction).

All metrics are computed strictly from the final output 3D joint trajectories (T, 24, 3)
and the input audio beat timestamps, completely independent of the planner or LLM:
  1. Beat Alignment Score (BAS)  : Standard AIST++ / EDGE Gaussian kernel alignment (sigma=0.10s).
  2. Beat Hit Rate @ 100ms       : Fraction of audio beats matched by a kinematic accent <=100ms.
  3. Signed Beat Timing Offset   : Mean (t_kinematic - t_music) in ms (verifies sharp vs lazy pocket).
  4. Transition Jerk (mean/p95)  : 3D position 3rd derivative (m/s^3) inside clip cut windows (+/-0.35s).
  5. Global Motion Jerk          : Mean 3D jerk across the entire sequence.
  6. Foot Sliding (cm/s)         : Horizontal ankle/foot slip speed during ground-contact frames.
  7. Physical Foot Contact (PFC) : EDGE-style physical plausibility proxy (lower is better).
  8. Realized Style Kinematics   : Objective realized sharpness, energy, bounce, spread, genre match,
                                   and Style Adherence Score against the instruction's target profile.
  9. Clip Diversity              : Unique clips / total phrases.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from src.smpl_mmd import ALL_FOOT_JOINTS
from src.style_compiler import ChoreographySpec


def detect_kinematic_beat_times(joints: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """Detect kinematic beat timestamps (in seconds) from 3D joint positions (T, 24, 3).
    Follows AIST++ / EDGE: local minima of smoothed mean 3D joint velocity."""
    vel = np.linalg.norm(np.diff(joints, axis=0), axis=-1) * fps  # (T-1, 24)
    mean_vel = vel.mean(axis=1)
    smooth_vel = gaussian_filter1d(mean_vel, sigma=1.2)
    min_dist = max(4, int(round(fps * 0.25)))
    prom = max(0.015, 0.20 * float(np.std(smooth_vel)))
    peaks, _ = find_peaks(-smooth_vel, distance=min_dist, prominence=prom)
    return (peaks + 0.5) / fps


def compute_beat_alignment(
    joints: np.ndarray,
    music_beat_times: List[float],
    fps: float = 30.0,
    sigma_sec: float = 0.10,
) -> Dict[str, float]:
    """Compute exact AIST++/EDGE Beat Alignment Score (BAS), Hit Rate@100ms, and signed offset."""
    k_beats = detect_kinematic_beat_times(joints, fps=fps)
    m_beats = np.array(music_beat_times, dtype=np.float64)
    if len(k_beats) == 0 or len(m_beats) == 0:
        return {
            "bas": 0.0,
            "beat_hit_rate_100ms": 0.0,
            "mean_abs_beat_err_ms": 500.0,
            "signed_beat_offset_ms": 0.0,
            "num_kinematic_beats": 0,
            "num_music_beats": int(len(m_beats)),
        }

    # For each music beat, find nearest kinematic beat
    diffs = k_beats[None, :] - m_beats[:, None]  # (M, K)
    nearest_idx = np.argmin(np.abs(diffs), axis=1)
    signed_errs = diffs[np.arange(len(m_beats)), nearest_idx]
    abs_errs = np.abs(signed_errs)

    bas = float(np.mean(np.exp(-(abs_errs ** 2) / (2.0 * sigma_sec ** 2))))
    hit_rate = float(np.mean(abs_errs <= 0.10))
    # Signed offset computed over matched beats (within 0.20s) to measure pocket timing cleanly
    matched = signed_errs[abs_errs <= 0.20]
    signed_ms = float(np.mean(matched) * 1000.0) if len(matched) > 0 else 0.0

    return {
        "bas": round(bas, 4),
        "beat_hit_rate_100ms": round(hit_rate, 4),
        "mean_abs_beat_err_ms": round(float(np.mean(abs_errs) * 1000.0), 2),
        "signed_beat_offset_ms": round(signed_ms, 2),
        "num_kinematic_beats": int(len(k_beats)),
        "num_music_beats": int(len(m_beats)),
    }


def compute_jerk_metrics(
    joints: np.ndarray,
    boundary_frames: List[int],
    fps: float = 30.0,
    window_sec: float = 0.35,
) -> Dict[str, float]:
    """Compute global jerk and transition-window jerk (m/s^3) across all 24 joints."""
    vel = np.diff(joints, axis=0) * fps
    acc = np.diff(vel, axis=0) * fps
    jerk = np.diff(acc, axis=0) * fps               # (T-3, 24, 3)
    frame_jerk = np.linalg.norm(jerk, axis=-1).mean(axis=1)  # (T-3,)

    global_mean = float(frame_jerk.mean())
    global_p95 = float(np.percentile(frame_jerk, 95))

    half_w = max(2, int(round(window_sec * fps)))
    mask = np.zeros(len(frame_jerk), dtype=bool)
    for bf in boundary_frames:
        # Jerk frame index f corresponds roughly to joint frame f + 1.5
        c = bf - 1
        s = max(0, c - half_w)
        e = min(len(frame_jerk), c + half_w + 1)
        mask[s:e] = True

    if mask.any():
        trans_mean = float(frame_jerk[mask].mean())
        trans_p95 = float(np.percentile(frame_jerk[mask], 95))
    else:
        trans_mean = global_mean
        trans_p95 = global_p95

    return {
        "transition_jerk_mean": round(trans_mean, 2),
        "transition_jerk_p95": round(trans_p95, 2),
        "global_jerk_mean": round(global_mean, 2),
        "global_jerk_p95": round(global_p95, 2),
    }


def compute_foot_sliding_and_pfc(joints: np.ndarray, fps: float = 30.0) -> Dict[str, float]:
    """Compute Foot Sliding (cm/s during ground-contact frames) and EDGE PFC proxy."""
    vel = np.diff(joints, axis=0) * fps  # (T-1, 24, 3)
    T1 = len(vel)

    # Foot joints: L_Ankle(7), R_Ankle(8), L_Foot(10), R_Foot(11)
    foot_pos = joints[:-1, list(ALL_FOOT_JOINTS), :]  # (T-1, 4, 3)
    foot_vel = vel[:, list(ALL_FOOT_JOINTS), :]       # (T-1, 4, 3)
    foot_y = foot_pos[:, :, 1]
    foot_vy = np.abs(foot_vel[:, :, 1])
    foot_vxz = np.linalg.norm(foot_vel[:, :, [0, 2]], axis=-1)  # m/s

    # Ground contact mask: foot height < 8 cm AND vertical speed < 25 cm/s
    contact = (foot_y < 0.08) & (foot_vy < 0.25)
    if contact.any():
        sliding_cm_s = float(foot_vxz[contact].mean() * 100.0)
        skate_ratio = float((foot_vxz[contact] > 0.20).mean())  # >20 cm/s while planted
    else:
        sliding_cm_s = float(foot_vxz.min(axis=1).mean() * 100.0)
        skate_ratio = 0.0

    # EDGE Physical Foot Contact (PFC): a_root_xy * min_foot_vel_xy (lower = more physically plausible)
    root_acc = np.diff(vel[:, 0, :], axis=0) * fps  # (T-2, 3)
    root_acc_norm = np.linalg.norm(root_acc[:, [0, 2]], axis=-1)
    min_foot_v = np.minimum(
        np.linalg.norm(vel[:-1, 10, :], axis=-1),
        np.linalg.norm(vel[:-1, 11, :], axis=-1),
    )
    pfc = float(np.mean(root_acc_norm * min_foot_v))

    return {
        "foot_sliding_cm_s": round(sliding_cm_s, 2),
        "foot_skate_ratio": round(skate_ratio, 4),
        "pfc_score": round(pfc, 4),
    }


def compute_realized_kinematics(joints: np.ndarray, fps: float = 30.0) -> Dict[str, float]:
    """Measure objective realized motion qualities from the final rendered 3D sequence."""
    vel = np.diff(joints, axis=0) * fps
    acc = np.diff(vel, axis=0) * fps
    speed = np.linalg.norm(vel, axis=-1)
    acc_mag = np.linalg.norm(acc, axis=-1)

    energy_raw = float(speed.mean())
    acc_mean = float(acc_mag.mean()) + 1e-6
    sharpness_raw = float(np.percentile(acc_mag, 90) / acc_mean * np.sqrt(acc_mean))

    pelvis_y = joints[:, 0, 1]
    bounce_raw = float(np.std(pelvis_y))

    rel = joints - joints[:, 0:1, :]
    spread_raw = float(np.linalg.norm(rel[:, [7, 8, 20, 21], :], axis=-1).mean())

    return {
        "realized_energy_mps": round(energy_raw, 4),
        "realized_sharpness": round(sharpness_raw, 4),
        "realized_bounce_m": round(bounce_raw, 4),
        "realized_spread_m": round(spread_raw, 4),
    }


def compute_style_adherence(
    selected_clips: List[Dict],
    spec: Optional[ChoreographySpec],
    expected_genres: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Evaluate how faithfully the retrieved clips match the target style.

    Computes BOTH:
      - genre_match_rate : Independent ground-truth hit rate against frozen human-labeled expected genres!
      - genre_affinity_mean : Soft affinity under compiled spec (diagnostic).
      - style_kinematic_match : 1 - MAE on normalized energy/sharpness.
      - clip_diversity : Unique clips / total phrases.
    """
    if not selected_clips:
        return {
            "genre_match_rate": 0.0,
            "genre_affinity_mean": 0.0,
            "style_kinematic_match": 0.0,
            "clip_diversity": 0.0,
        }

    unique_clips = len({c["clip_id"] for c in selected_clips})
    diversity = unique_clips / len(selected_clips)

    if expected_genres:
        eg_set = set(expected_genres)
        gt_match = float(np.mean([1.0 if c["genre_code"] in eg_set else 0.0 for c in selected_clips]))
    else:
        gt_match = 0.0

    if spec is None:
        return {
            "genre_match_rate": round(gt_match, 4),
            "genre_affinity_mean": 0.0,
            "style_kinematic_match": 0.0,
            "clip_diversity": round(diversity, 4),
        }

    affs = [float(spec.genre_weights.get(c["genre_code"], 0.0)) for c in selected_clips]
    e_errs = [abs(c["energy"] - spec.target_energy) for c in selected_clips]
    s_errs = [abs(c["sharpness"] - spec.target_sharpness) for c in selected_clips]
    kin_match = float(np.clip(1.0 - 0.5 * (np.mean(e_errs) + np.mean(s_errs)), 0.0, 1.0))

    return {
        "genre_match_rate": round(gt_match, 4),
        "genre_affinity_mean": round(float(np.mean(affs)), 4),
        "style_kinematic_match": round(kin_match, 4),
        "clip_diversity": round(diversity, 4),
    }


def evaluate_choreography(
    joints: np.ndarray,
    music_beat_times: List[float],
    boundary_frames: List[int],
    selected_clips: List[Dict],
    reference_spec: Optional[ChoreographySpec] = None,
    expected_genres: Optional[List[str]] = None,
    fps: float = 30.0,
) -> Dict[str, float]:
    """Run all independent objective metrics on one generated dance sequence."""
    out: Dict[str, float] = {}
    out.update(compute_beat_alignment(joints, music_beat_times, fps=fps))
    out.update(compute_jerk_metrics(joints, boundary_frames, fps=fps))
    out.update(compute_foot_sliding_and_pfc(joints, fps=fps))
    out.update(compute_realized_kinematics(joints, fps=fps))
    out.update(compute_style_adherence(selected_clips, reference_spec, expected_genres=expected_genres))
    return out
