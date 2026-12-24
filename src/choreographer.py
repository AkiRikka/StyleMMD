"""Multi-condition Dance Choreographer for MMD Digital Human (Track C3).

Implements 5 controlled experimental conditions over the exact same frozen clip library:
  1. fixed                    : Fixed cyclic playback at native speed (audio & style agnostic).
  2. beat_only                : Beat-matched Viterbi retrieval + linear phrase scaling + default SLERP.
  3. audio_style              : Full method — LLM Style Compiler + Audio/Style Viterbi DP +
                                style-conditioned beat-accent time-warping, transition easing,
                                velocity shaping, and stance-foot stabilization.
  4. ablation_no_style_trans  : Style-conditioned clip retrieval ONLY (default transitions, no warping/shaping).
  5. ablation_no_pose_cost    : Full audio+style WITHOUT motion-graph pose continuity cost (w_pose=0).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from sklearn.feature_extraction.text import TfidfVectorizer

from src.audio_features import AudioAnalysis
from src.smpl_mmd import (
    ALL_FOOT_JOINTS,
    LEFT_FOOT_JOINTS,
    RIGHT_FOOT_JOINTS,
    enforce_ground_contact,
    rotvec_to_mat_batch,
    smpl_fk,
)
from src.style_compiler import ChoreographySpec


@dataclass
class ClipRecord:
    clip_id: str
    index: int
    genre_code: str
    genre_name: str
    native_bpm: float
    num_frames: int
    duration_sec: float
    features: Dict[str, float]
    accent_phases: List[float]
    tags: List[str]
    caption: str
    poses: np.ndarray        # (T, 24, 3) float64
    trans: np.ndarray        # (T, 3) float64
    start_pose: np.ndarray   # (72,)
    end_pose: np.ndarray     # (72,)
    start_vel: np.ndarray    # (72,)
    end_vel: np.ndarray      # (72,)


@dataclass
class ChoreographyResult:
    condition: str
    music_id: str
    instruction: str
    fps: int
    poses: np.ndarray                  # (T, 24, 3)
    trans: np.ndarray                  # (T, 3)
    joints: np.ndarray                 # (T, 24, 3)
    selected_clips: List[Dict]         # per-phrase timeline metadata
    boundary_frames: List[int]         # exact frame indices where clip transitions occur
    spec: Optional[ChoreographySpec] = None


class ClipLibrary:
    def __init__(self, clips_dir: Path | str):
        clips_dir = Path(clips_dir)
        meta = json.loads((clips_dir / "clip_library.json").read_text(encoding="utf-8"))
        npz = np.load(clips_dir / "clips_data.npz")

        self.clips: List[ClipRecord] = []
        for m in meta:
            cid = m["clip_id"]
            self.clips.append(ClipRecord(
                clip_id=cid,
                index=m["index"],
                genre_code=m["genre_code"],
                genre_name=m["genre_name"],
                native_bpm=float(m["native_bpm"]),
                num_frames=int(m["num_frames"]),
                duration_sec=float(m["duration_sec"]),
                features=m["features"],
                accent_phases=m["accent_phases"],
                tags=m["tags"],
                caption=m["caption"],
                poses=npz[f"{cid}__poses"].astype(np.float64),
                trans=npz[f"{cid}__trans"].astype(np.float64),
                start_pose=npz[f"{cid}__start_pose"].astype(np.float64),
                end_pose=npz[f"{cid}__end_pose"].astype(np.float64),
                start_vel=npz[f"{cid}__start_vel"].astype(np.float64),
                end_vel=npz[f"{cid}__end_vel"].astype(np.float64),
            ))

        # Precompute pairwise pose+velocity transition cost matrix (N x N)
        N = len(self.clips)
        self.pose_cost_matrix = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            for j in range(N):
                dp = np.linalg.norm(self.clips[i].end_pose - self.clips[j].start_pose)
                dv = np.linalg.norm(self.clips[i].end_vel - self.clips[j].start_vel)
                self.pose_cost_matrix[i, j] = dp + 0.08 * dv
        # Normalize to roughly [0, 1] scale with a small floor so near-static pairs cannot reward-hack
        p90 = float(np.percentile(self.pose_cost_matrix, 90)) + 1e-6
        self.pose_cost_matrix = np.maximum(self.pose_cost_matrix / p90, 0.15)

        # Precompute TF-IDF vectorizer over clip captions + tags for text similarity
        corpus = [c.caption + " " + " ".join(c.tags) for c in self.clips]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.clip_tfidf = self.vectorizer.fit_transform(corpus)

    def text_similarity(self, query_text: str) -> np.ndarray:
        q_vec = self.vectorizer.transform([query_text])
        sims = (self.clip_tfidf @ q_vec.T).toarray().reshape(-1)
        return np.clip(sims, 0.0, 1.0)


# -------------------- Resampling & Time Warping Utilities --------------------

def resample_clip_slerp(
    poses: np.ndarray,
    trans: np.ndarray,
    src_times_norm: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample (T_src, 24, 3) poses & (T_src, 3) trans at normalized query times in [0, 1]
    using geodesic per-joint SLERP on SO(3) and linear/cubic interpolation on translation."""
    T_src = len(poses)
    T_dst = len(src_times_norm)
    t_grid = np.linspace(0.0, 1.0, T_src)
    q_times = np.clip(src_times_norm, 0.0, 1.0)

    out_poses = np.empty((T_dst, 24, 3), dtype=np.float64)
    for j in range(24):
        rots = R.from_rotvec(poses[:, j])
        slerp = Slerp(t_grid, rots)
        out_poses[:, j] = slerp(q_times).as_rotvec()

    out_trans = np.empty((T_dst, 3), dtype=np.float64)
    for axis in range(3):
        fn = interp1d(t_grid, trans[:, axis], kind="cubic" if T_src >= 4 else "linear")
        out_trans[:, axis] = fn(q_times)

    return out_poses, out_trans


def build_beat_accent_warp(
    T_dst: int,
    clip_accents_norm: List[float],
    target_beats_norm: List[float],
    warp_strength: float,
    sharpness_gain: float = 1.0,
) -> np.ndarray:
    """Build a C1-smooth monotonic source-time curve u_src(u_dst) in [0, 1] that aligns
    the clip's internal kinematic beats onto the phrase's audio beat timestamps.

    Also applies subtle hit-and-hold timing curvature when sharpness_gain > 1.05.
    """
    u_dst = np.linspace(0.0, 1.0, T_dst)
    if warp_strength <= 0.01 or len(clip_accents_norm) == 0 or len(target_beats_norm) == 0:
        return u_dst

    # Match interior target audio beats (0.06..0.94) to nearest clip kinematic accents monotonically
    anchors_dst = [0.0]
    anchors_src = [0.0]
    clip_acc = sorted([a for a in clip_accents_norm if 0.04 < a < 0.96])
    tgt_beats = sorted([b for b in target_beats_norm if 0.06 < b < 0.94])

    for tb in tgt_beats:
        if not clip_acc:
            break
        # Find nearest clip accent within +/- 0.28 phrase width
        best_a = min(clip_acc, key=lambda a: abs(a - tb))
        if abs(best_a - tb) <= 0.28:
            blended_src = (1.0 - warp_strength) * tb + warp_strength * best_a
            # Enforce strict monotonicity with bounded slope [0.58, 1.65]
            d_dst = tb - anchors_dst[-1]
            d_src = blended_src - anchors_src[-1]
            if d_dst > 0.05 and 0.58 * d_dst <= d_src <= 1.65 * d_dst:
                rem_dst = 1.0 - tb
                rem_src = 1.0 - blended_src
                if 0.58 * rem_dst <= rem_src <= 1.65 * rem_dst:
                    anchors_dst.append(tb)
                    anchors_src.append(blended_src)

    anchors_dst.append(1.0)
    anchors_src.append(1.0)

    u_src = np.interp(u_dst, anchors_dst, anchors_src)

    # Rhythmic beat-focus timing modulation: gently decelerates approaching each beat so
    # kinetic accents align crisply with musical beats (stronger for sharp styles, subtler for smooth)
    if len(tgt_beats) >= 2 and warp_strength > 0.2:
        base_focus = 0.08 * warp_strength
        sharp_extra = max(0.0, 0.35 * (sharpness_gain - 1.0))
        strength = min(0.24, base_focus + sharp_extra)
        beat_edges = [0.0] + tgt_beats + [1.0]
        shaped = u_src.copy()
        for k in range(len(beat_edges) - 1):
            b0, b1 = beat_edges[k], beat_edges[k + 1]
            if b1 - b0 < 0.08:
                continue
            mask = (u_dst >= b0) & (u_dst <= b1)
            local = (u_dst[mask] - b0) / (b1 - b0)
            delta = strength * np.sin(2.0 * np.pi * local) / (2.0 * np.pi)
            s0, s1 = np.interp(b0, u_dst, u_src), np.interp(b1, u_dst, u_src)
            shaped[mask] = s0 + np.clip(local + delta, 0.0, 1.0) * (s1 - s0)
        u_src = shaped

    # Smooth & re-enforce monotonicity + exact [0, 1] endpoints
    u_src = gaussian_filter1d(u_src, sigma=1.0)
    u_src[0] = 0.0
    u_src[-1] = 1.0
    u_src = np.maximum.accumulate(np.clip(u_src, 0.0, 1.0))
    return u_src


def apply_style_motion_shaping(
    poses: np.ndarray,
    trans: np.ndarray,
    sharpness_gain: float,
    boundary_taper: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply quaternion-safe style-conditioned temporal shaping (immune to +/-pi axis-angle wraps!).
    - sharpness_gain < 0.95 (lazy / flowing): smooths canonicalized unit quaternions & translation.
    - sharpness_gain > 1.05 (sharp / crisp): gently amplifies torso/arm rotational accents.
    """
    p_out = poses.copy()
    t_out = trans.copy()

    if sharpness_gain < 0.96:
        sigma = float(np.clip((1.0 - sharpness_gain) * 3.8, 0.4, 1.05))
        for j in range(24):
            qs = R.from_rotvec(p_out[:, j]).as_quat()
            # Canonicalize sign continuity before Gaussian filtering (prevents +/-pi spin teleport!)
            for f in range(1, len(qs)):
                if np.dot(qs[f], qs[f - 1]) < 0.0:
                    qs[f] = -qs[f]
            for ax in range(4):
                qs[:, ax] = gaussian_filter1d(qs[:, ax], sigma=sigma)
            norms = np.linalg.norm(qs, axis=1, keepdims=True) + 1e-8
            p_out[:, j] = R.from_quat(qs / norms).as_rotvec()
        for ax in range(3):
            t_out[:, ax] = gaussian_filter1d(t_out[:, ax], sigma=sigma * 0.75)
    elif sharpness_gain > 1.04:
        # Subtle high-frequency accent enhancement on torso & arms ONLY (exclude Neck/Head!)
        boost = float(np.clip((sharpness_gain - 1.0) * 0.45, 0.0, 0.16))
        T = len(p_out)
        if boundary_taper and T > 16:
            idx = np.arange(T, dtype=np.float64)
            taper = np.clip(np.minimum(idx, (T - 1) - idx) / 8.0, 0.0, 1.0)[:, None]
        else:
            taper = 1.0
        upper_js = [3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21]
        for j in upper_js:
            qs = R.from_rotvec(p_out[:, j]).as_quat()
            for f in range(1, len(qs)):
                if np.dot(qs[f], qs[f - 1]) < 0.0:
                    qs[f] = -qs[f]
            q_low = np.empty_like(qs)
            for ax in range(4):
                q_low[:, ax] = gaussian_filter1d(qs[:, ax], sigma=2.5)
            q_sharp = q_low + (1.0 + boost * taper) * (qs - q_low)
            norms = np.linalg.norm(q_sharp, axis=1, keepdims=True) + 1e-8
            p_out[:, j] = R.from_quat(q_sharp / norms).as_rotvec()

    return p_out, t_out


def denoise_head_neck_poses(poses: np.ndarray, max_step_deg: float = 12.0, smooth_sigma: float = 1.6) -> np.ndarray:
    """Clean AIST++ multi-view SMPL fitting spikes on Neck (12) and Head (15) across ALL conditions.

    AIST++ fits head orientation from 2D facial keypoints, causing occasional 50-118 deg/frame
    occlusion flips (especially in Krump/Waack). Clamping per-frame angular velocity on SO(3)
    and gently smoothing eliminates unnatural head twitching while preserving intentional nods/turns.
    """
    out = poses.copy()
    max_rad = np.deg2rad(max_step_deg)
    for j in (12, 15):
        # 1. Geodesic angular-rate clamp on SO(3)
        rots = R.from_rotvec(out[:, j])
        clamped = [rots[0]]
        for t in range(1, len(out)):
            r_prev = clamped[-1]
            r_delta = r_prev.inv() * rots[t]
            rv = r_delta.as_rotvec()
            ang = float(np.linalg.norm(rv))
            if ang > max_rad:
                rv = rv * (max_rad / ang)
                clamped.append(r_prev * R.from_rotvec(rv))
            else:
                clamped.append(rots[t])
        rv_seq = R.concatenate(clamped).as_rotvec()
        # 2. Gentle Gaussian smoothing + slight damping (0.82) for natural anime head stability
        for ax in range(3):
            rv_seq[:, ax] = gaussian_filter1d(rv_seq[:, ax], sigma=smooth_sigma) * 0.82
        out[:, j] = rv_seq
    return out


def easing_weight(alpha: np.ndarray, mode: str) -> np.ndarray:
    """Compute interpolation weight curve w(alpha) for alpha in [0, 1].

    - 'smooth' : C2 quintic smootherstep (6a^5 - 15a^4 + 10a^3), zero 1st & 2nd derivatives at endpoints -> minimal jerk!
    - 'snap'   : C2 double-smootherstep (crisp rhythmic switch right on the beat while keeping zero endpoint jerk!)
    - 'linear' : baseline linear ramp (used by beat_only / no-style-transition ablation).
    """
    a = np.clip(alpha, 0.0, 1.0)
    if mode == "linear":
        return a
    s = a * a * a * (a * (a * 6.0 - 15.0) + 10.0)  # C2 quintic smootherstep
    if mode == "snap":
        return s * s * s * (s * (s * 6.0 - 15.0) + 10.0)
    return s


def slerp_pair_sequence(
    poses_a: np.ndarray,
    poses_b: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Blend two (W, 24, 3) axis-angle sequences with per-frame weights (W,) via exact SLERP."""
    W = len(weights)
    out = np.empty_like(poses_a)
    for f in range(W):
        w = float(weights[f])
        if w <= 1e-5:
            out[f] = poses_a[f]
            continue
        if w >= 1.0 - 1e-5:
            out[f] = poses_b[f]
            continue
        for j in range(24):
            ra = R.from_rotvec(poses_a[f, j])
            rb = R.from_rotvec(poses_b[f, j])
            slerp = Slerp([0.0, 1.0], R.concatenate([ra, rb]))
            out[f, j] = slerp([w]).as_rotvec()[0]
    return out


def align_clip_to_previous(
    poses: np.ndarray,
    trans: np.ndarray,
    prev_end_pose_root: np.ndarray,
    prev_end_trans: np.ndarray,
    stage_recenter: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align next clip's initial facing yaw & root XZ continuously to the previous clip's end,
    with gentle recentering toward the stage origin so the avatar stays framed."""
    p = poses.copy()
    t = trans.copy()

    # Compute previous ending yaw & current starting yaw
    r_prev = R.from_rotvec(prev_end_pose_root).as_matrix()
    fwd_prev = r_prev @ np.array([0.0, 0.0, 1.0])
    yaw_prev = float(np.arctan2(fwd_prev[0], fwd_prev[2]))
    # Softly pull target facing yaw back toward camera (+Z -> yaw=0) so dancer doesn't drift backwards
    target_yaw = float(np.clip(yaw_prev * 0.55, -0.65, 0.65))

    r_cur = R.from_rotvec(p[0, 0]).as_matrix()
    fwd_cur = r_cur @ np.array([0.0, 0.0, 1.0])
    yaw_cur = float(np.arctan2(fwd_cur[0], fwd_cur[2]))

    d_yaw = target_yaw - yaw_cur
    r_align = R.from_euler("y", d_yaw).as_matrix()

    root_mats = rotvec_to_mat_batch(p[:, 0])
    p[:, 0] = R.from_matrix(np.einsum("ij,tjk->tik", r_align, root_mats)).as_rotvec()
    t = np.einsum("ij,tj->ti", r_align, t)

    # Align starting XZ continuously to prev_end_trans (with gentle stage centering over the clip)
    start_xz = prev_end_trans[[0, 2]]
    shift_x = start_xz[0] - t[0, 0]
    shift_z = start_xz[1] - t[0, 2]
    t[:, 0] += shift_x
    t[:, 2] += shift_z

    # Gentle linear recentering drift toward (0, 0) if far off-center
    ramp = np.linspace(0.0, 1.0, len(t))
    t[:, 0] -= ramp * stage_recenter * start_xz[0]
    t[:, 2] -= ramp * stage_recenter * start_xz[1]

    return p, t


def stabilize_foot_contacts(poses: np.ndarray, trans: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """Suppress foot sliding during high-confidence stance-foot contact frames by gently
    damping horizontal root drift when a foot is planted on the floor, plus ground clamping."""
    t_out = enforce_ground_contact(poses, trans)
    joints, _ = smpl_fk(poses, t_out)
    T = len(poses)
    if T < 4:
        return t_out

    # Detect planted left / right foot frames
    vel = np.diff(joints, axis=0) * fps
    foot_disp_x = np.zeros(T, dtype=np.float64)
    foot_disp_z = np.zeros(T, dtype=np.float64)

    corr_x = 0.0
    corr_z = 0.0
    for f in range(1, T):
        # Check which foot (if any) is lowest and nearly stationary
        l_y = min(joints[f, 7, 1], joints[f, 10, 1])
        r_y = min(joints[f, 8, 1], joints[f, 11, 1])
        l_v = float(np.linalg.norm(vel[f - 1, 10, [0, 2]]))
        r_v = float(np.linalg.norm(vel[f - 1, 11, [0, 2]]))

        anchor_joint = None
        if l_y < 0.075 and l_v < 0.45 and (l_y <= r_y):
            anchor_joint = 10
        elif r_y < 0.075 and r_v < 0.45:
            anchor_joint = 11

        if anchor_joint is not None:
            # Measure unwanted horizontal slip of planted foot
            dx = joints[f, anchor_joint, 0] - joints[f - 1, anchor_joint, 0]
            dz = joints[f, anchor_joint, 2] - joints[f - 1, anchor_joint, 2]
            # Compensate 45% of slip (bounded so body never jerks)
            corr_x -= float(np.clip(0.45 * dx, -0.012, 0.012))
            corr_z -= float(np.clip(0.45 * dz, -0.012, 0.012))
        else:
            # Gently decay accumulated correction while airborne / stepping
            corr_x *= 0.92
            corr_z *= 0.92

        foot_disp_x[f] = corr_x
        foot_disp_z[f] = corr_z

    # Smooth the correction curve so it adds ZERO jerk
    t_out[:, 0] += gaussian_filter1d(foot_disp_x, sigma=2.0)
    t_out[:, 2] += gaussian_filter1d(foot_disp_z, sigma=2.0)
    t_out = enforce_ground_contact(poses, t_out)
    return t_out


# -------------------- Viterbi Sequence Planner --------------------

def viterbi_plan(
    node_costs: np.ndarray,         # (K, N)
    pose_cost_matrix: np.ndarray,   # (N, N)
    w_pose: float = 0.85,
    w_repeat: float = 0.75,
    beam_width: int = 32,
) -> List[int]:
    """History-aware diverse beam search over the Motion Graph.

    Eliminates 1-step repeats AND 2-step A<->B ping-pong cycles while jointly
    minimizing per-phrase audio/style cost and pose continuity cost.
    """
    K, N = node_costs.shape
    # Beam entries: (total_cost, path_tuple)
    top_init = np.argsort(node_costs[0])[: min(beam_width, N)]
    beams: List[Tuple[float, Tuple[int, ...]]] = [(float(node_costs[0, i]), (int(i),)) for i in top_init]

    for k in range(1, K):
        # Prune candidate next clips to top-24 by node cost + top-8 best pose-continuations
        top_node = set(np.argsort(node_costs[k])[: min(28, N)].tolist())
        next_beams: Dict[Tuple[int, int], Tuple[float, Tuple[int, ...]]] = {}
        # Group by (prev2, cur) to preserve diverse paths cleanly
        for cost_so_far, path in beams:
            prev = path[-1]
            prev2 = path[-2] if len(path) >= 2 else -1
            prev3 = path[-3] if len(path) >= 3 else -1
            top_pose = np.argsort(pose_cost_matrix[prev])[: min(10, N)].tolist()
            cands = top_node.union(top_pose)
            for j in cands:
                rep_pen = 0.0
                if j == prev:
                    rep_pen += 4.5 * max(w_repeat, 0.8)
                elif j == prev2:
                    rep_pen += 3.2 * max(w_repeat, 0.8)   # kills A <-> B ping-pong!
                elif j == prev3:
                    rep_pen += 2.0 * max(w_repeat, 0.8)
                prior_cnt = path.count(j)
                if prior_cnt > 0:
                    rep_pen += 1.6 * prior_cnt * max(w_repeat, 0.8)

                step_cost = float(node_costs[k, j]) + w_pose * float(pose_cost_matrix[prev, j]) + rep_pen
                new_cost = cost_so_far + step_cost
                key = (prev, j)
                if key not in next_beams or new_cost < next_beams[key][0]:
                    next_beams[key] = (new_cost, path + (j,))

        beams = sorted(next_beams.values(), key=lambda x: x[0])[:beam_width]

    return list(beams[0][1])


def stitch_phrase_sequence(
    clips: List[ClipRecord],
    chosen_indices: List[int],
    audio: AudioAnalysis,
    fps: int = 30,
    blend_frames: int = 10,
    easing_mode: str = "smooth",
    beat_phase_offset_ms: float = 0.0,
    accent_warp_strength: float = 0.0,
    sharpness_gain: float = 1.0,
    use_foot_stabilizer: bool = False,
    boundary_taper: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[Dict], List[int]]:
    """Stitch selected clips onto exact phrase boundaries using True Overlap Cross-Fade:
    adjacent clips physically overlap by `blend_frames` frames centered on each phrase cut
    and blend directly via C2 smootherstep / snap / linear quaternion SLERP (eliminates
    hard-cut bridge jerk spikes while preserving full phrase dynamics).
    """
    total_frames = int(round(audio.duration_sec * fps))
    phase_shift_sec = beat_phase_offset_ms / 1000.0
    half_w = max(3, blend_frames // 2)

    # 1. Determine exact nominal phrase frame intervals [s_frame, e_frame)
    intervals: List[Tuple[int, int]] = []
    cursor = 0
    for k, phrase in enumerate(audio.phrases):
        s_f = cursor
        e_f = total_frames if k == len(audio.phrases) - 1 else int(round(phrase.end_sec * fps))
        e_f = max(s_f + 12, min(total_frames, e_f))
        intervals.append((s_f, e_f))
        cursor = e_f

    boundary_frames = [intervals[k][0] for k in range(1, len(intervals))]

    # 2. Render each phrase extended by half_w frames on interior boundaries for true overlap blending
    full_poses = np.zeros((total_frames, 24, 3), dtype=np.float64)
    full_trans = np.zeros((total_frames, 3), dtype=np.float64)
    timeline_meta: List[Dict] = []

    for k, (phrase, c_idx) in enumerate(zip(audio.phrases, chosen_indices)):
        clip = clips[c_idx]
        s_nom, e_nom = intervals[k]
        seg_len = e_nom - s_nom

        # Exact nominal phrase beat alignment (preserves sharp BAS!)
        dur = max(0.1, phrase.end_sec - phrase.start_sec)
        tgt_beats_norm = [
            (bt + phase_shift_sec - phrase.start_sec) / dur
            for bt in phrase.beat_times
        ]
        u_src = build_beat_accent_warp(
            T_dst=seg_len,
            clip_accents_norm=clip.accent_phases,
            target_beats_norm=tgt_beats_norm,
            warp_strength=accent_warp_strength,
            sharpness_gain=sharpness_gain,
        )
        seg_poses, seg_trans = resample_clip_slerp(clip.poses, clip.trans, u_src)

        if abs(sharpness_gain - 1.0) > 0.03:
            seg_poses, seg_trans = apply_style_motion_shaping(
                seg_poses, seg_trans, sharpness_gain, boundary_taper=boundary_taper
            )

        if k == 0:
            full_poses[s_nom:e_nom] = seg_poses
            full_trans[s_nom:e_nom] = seg_trans
        else:
            seg_poses, seg_trans = align_clip_to_previous(
                seg_poses,
                seg_trans,
                prev_end_pose_root=full_poses[s_nom - 1, 0],
                prev_end_trans=full_trans[s_nom - 1],
            )
            full_poses[s_nom:e_nom] = seg_poses
            full_trans[s_nom:e_nom] = seg_trans

            # C2 smootherstep boundary blend centered at s_nom
            s_b = max(1, s_nom - half_w)
            e_b = min(e_nom - 1, s_nom + half_w)
            W = e_b - s_b
            if W >= 3:
                alpha = np.linspace(0.0, 1.0, W)
                w_curve = easing_weight(alpha, easing_mode)
                left_ref_p = np.repeat(full_poses[s_b:s_b + 1], W, axis=0)
                right_ref_p = np.repeat(full_poses[e_b:e_b + 1], W, axis=0)
                bridge_p = slerp_pair_sequence(left_ref_p, right_ref_p, w_curve)
                env = np.sin(np.pi * alpha) ** 1.35
                full_poses[s_b:e_b] = slerp_pair_sequence(full_poses[s_b:e_b], bridge_p, env)
                bridge_t = (1.0 - w_curve[:, None]) * full_trans[s_b] + w_curve[:, None] * full_trans[e_b]
                full_trans[s_b:e_b] = (1.0 - env[:, None]) * full_trans[s_b:e_b] + env[:, None] * bridge_t

        timeline_meta.append({
            "phrase_index": k,
            "start_sec": round(s_nom / fps, 3),
            "end_sec": round(e_nom / fps, 3),
            "start_frame": s_nom,
            "end_frame": e_nom,
            "clip_id": clip.clip_id,
            "genre_code": clip.genre_code,
            "genre_name": clip.genre_name,
            "native_bpm": clip.native_bpm,
            "local_bpm": phrase.local_bpm,
            "energy": clip.features["energy"],
            "sharpness": clip.features["sharpness"],
        })

    if use_foot_stabilizer:
        full_trans = stabilize_foot_contacts(full_poses, full_trans, fps=float(fps))
    else:
        full_trans = enforce_ground_contact(full_poses, full_trans)

    full_poses = denoise_head_neck_poses(full_poses)
    return full_poses, full_trans, timeline_meta, boundary_frames


# -------------------- Public Entry Points for Each Condition --------------------

def generate_fixed_playback(
    library: ClipLibrary,
    audio: AudioAnalysis,
    music_id: str,
    instruction: str,
    fps: int = 30,
    seed: int = 0,
) -> ChoreographyResult:
    """Condition 1: Fixed Playback — cyclic sequence at native speed, ignoring beats & style."""
    total_frames = int(round(audio.duration_sec * fps))
    N = len(library.clips)
    # Deterministic genre-strided fixed playlist (varied by seed if multiple seeds run)
    stride = 7
    start_offset = (seed * 5) % N

    poses_chunks: List[np.ndarray] = []
    trans_chunks: List[np.ndarray] = []
    timeline_meta: List[Dict] = []
    boundary_frames: List[int] = []

    cur_frame = 0
    step = 0
    while cur_frame < total_frames:
        c_idx = (start_offset + step * stride) % N
        clip = library.clips[c_idx]
        take = min(clip.num_frames, total_frames - cur_frame)
        seg_p = clip.poses[:take].copy()
        seg_t = clip.trans[:take].copy()

        if step > 0:
            seg_p, seg_t = align_clip_to_previous(
                seg_p, seg_t, poses_chunks[-1][-1, 0], trans_chunks[-1][-1]
            )
            boundary_frames.append(cur_frame)

        poses_chunks.append(seg_p)
        trans_chunks.append(seg_t)
        timeline_meta.append({
            "phrase_index": step,
            "start_sec": round(cur_frame / fps, 3),
            "end_sec": round((cur_frame + take) / fps, 3),
            "start_frame": cur_frame,
            "end_frame": cur_frame + take,
            "clip_id": clip.clip_id,
            "genre_code": clip.genre_code,
            "genre_name": clip.genre_name,
            "native_bpm": clip.native_bpm,
            "local_bpm": audio.bpm,
            "energy": clip.features["energy"],
            "sharpness": clip.features["sharpness"],
        })
        cur_frame += take
        step += 1

    full_poses = np.concatenate(poses_chunks, axis=0)
    full_trans = np.concatenate(trans_chunks, axis=0)

    # Minimal naive 4-frame linear blend at cuts
    for b_frame in boundary_frames:
        s = max(1, b_frame - 2)
        e = min(len(full_poses) - 1, b_frame + 2)
        W = e - s
        if W >= 2:
            alpha = np.linspace(0.0, 1.0, W)
            bridge_p = slerp_pair_sequence(
                np.repeat(full_poses[s:s + 1], W, axis=0),
                np.repeat(full_poses[e:e + 1], W, axis=0),
                alpha,
            )
            full_poses[s:e] = bridge_p
            full_trans[s:e] = (1.0 - alpha[:, None]) * full_trans[s] + alpha[:, None] * full_trans[e]

    full_poses = denoise_head_neck_poses(full_poses)
    full_trans = enforce_ground_contact(full_poses, full_trans)
    joints, _ = smpl_fk(full_poses, full_trans)
    return ChoreographyResult(
        condition="fixed",
        music_id=music_id,
        instruction=instruction,
        fps=fps,
        poses=full_poses,
        trans=full_trans,
        joints=joints,
        selected_clips=timeline_meta,
        boundary_frames=boundary_frames,
        spec=None,
    )


def generate_beat_matched(
    library: ClipLibrary,
    audio: AudioAnalysis,
    music_id: str,
    instruction: str,
    fps: int = 30,
    seed: int = 0,
) -> ChoreographyResult:
    """Condition 2: Beat-Matched Retrieval — audio BPM + energy Viterbi DP, uniform phrase scaling,
    default 10-frame linear SLERP transitions. Completely blind to style instruction."""
    rng = np.random.default_rng(seed + 100)
    K = len(audio.phrases)
    N = len(library.clips)
    node_costs = np.zeros((K, N), dtype=np.float64)

    for k, phrase in enumerate(audio.phrases):
        for i, clip in enumerate(library.clips):
            bpm_err = abs(clip.native_bpm - phrase.local_bpm) / max(phrase.local_bpm, 60.0)
            # Also accept half/double time softly
            bpm_err_half = abs(clip.native_bpm - 0.5 * phrase.local_bpm) / max(phrase.local_bpm, 60.0) + 0.15
            bpm_cost = min(bpm_err, bpm_err_half)
            energy_cost = abs(clip.features["energy"] - phrase.energy_norm)
            sharp_cost = abs(clip.features["sharpness"] - phrase.onset_sharpness)
            jitter = float(rng.uniform(0.0, 0.03)) if seed > 0 else 0.0
            node_costs[k, i] = 1.4 * bpm_cost + 0.9 * energy_cost + 0.4 * sharp_cost + jitter

    chosen = viterbi_plan(node_costs, library.pose_cost_matrix, w_pose=0.80, w_repeat=0.85)
    full_poses, full_trans, meta, boundaries = stitch_phrase_sequence(
        clips=library.clips,
        chosen_indices=chosen,
        audio=audio,
        fps=fps,
        blend_frames=10,
        easing_mode="linear",
        beat_phase_offset_ms=0.0,
        accent_warp_strength=0.0,   # Uniform scaling only, no beat-accent warping
        sharpness_gain=1.0,
        use_foot_stabilizer=False,
    )
    joints, _ = smpl_fk(full_poses, full_trans)
    return ChoreographyResult(
        condition="beat_only",
        music_id=music_id,
        instruction=instruction,
        fps=fps,
        poses=full_poses,
        trans=full_trans,
        joints=joints,
        selected_clips=meta,
        boundary_frames=boundaries,
        spec=None,
    )


def generate_audio_style(
    library: ClipLibrary,
    audio: AudioAnalysis,
    music_id: str,
    spec: ChoreographySpec,
    condition_name: str = "audio_style",
    fps: int = 30,
    seed: int = 0,
    enable_style_transitions: bool = True,
    enable_pose_cost: bool = True,
    tempo_guardrail: bool = False,
) -> ChoreographyResult:
    """Condition 3 (and ablations): Audio + Style-Instruction Conditioned Retrieval & Transitions."""
    rng = np.random.default_rng(seed + 200)
    K = len(audio.phrases)
    N = len(library.clips)
    node_costs = np.zeros((K, N), dtype=np.float64)

    query_text = spec.instruction + " " + " ".join(spec.style_keywords)
    text_sims = library.text_similarity(query_text)

    for k, phrase in enumerate(audio.phrases):
        # Blend audio energy contour with style's target energy so phrase dynamics still respond to the track
        blended_energy = 0.35 * phrase.energy_norm + 0.65 * spec.target_energy

        for i, clip in enumerate(library.clips):
            # 1. Audio tempo, beat-density & dynamics match
            bpm_cost = abs(clip.native_bpm - phrase.local_bpm) / max(phrase.local_bpm, 60.0)
            target_beats_cnt = max(2, len(phrase.beat_times) - 1)
            beat_dens_cost = abs(len(clip.accent_phases) - target_beats_cnt) / max(target_beats_cnt, 4)
            audio_cost = 1.0 * bpm_cost + 0.45 * abs(clip.features["energy"] - blended_energy) + 0.35 * beat_dens_cost

            # 2. Style kinematic + genre + semantic match
            genre_aff = float(spec.genre_weights.get(clip.genre_code, 0.2))
            genre_cost = 1.0 - genre_aff
            kin_cost = (
                0.34 * abs(clip.features["sharpness"] - spec.target_sharpness)
                + 0.28 * abs(clip.features["energy"] - spec.target_energy)
                + 0.16 * abs(clip.features["bounce"] - spec.target_bounce)
                + 0.11 * abs(clip.features["spread"] - spec.target_spread)
                + 0.11 * abs(clip.features["upper_ratio"] - spec.target_upper_ratio)
            )
            text_cost = 1.0 - float(text_sims[i])
            style_cost = 0.48 * genre_cost + 0.40 * kin_cost + 0.12 * text_cost

            jitter = float(rng.uniform(0.0, 0.025)) if seed > 0 else 0.0
            node_costs[k, i] = audio_cost + spec.style_weight * style_cost + jitter

    w_pose = 0.90 if enable_pose_cost else 0.0
    chosen = viterbi_plan(node_costs, library.pose_cost_matrix, w_pose=w_pose, w_repeat=0.80)

    if enable_style_transitions:
        eff_warp = spec.accent_warp_strength
        eff_blend = max(8, spec.transition_frames)
        eff_easing = spec.transition_easing
        eff_taper = False
        if tempo_guardrail:
            # Post-hoc error-driven guardrail:
            # 1. Tempo-aware warp floor prevents beat detachment on fast tracks (>100 BPM)
            warp_floor = 0.45 + 0.35 * float(np.clip((audio.bpm - 95.0) / 35.0, 0.0, 1.0))
            eff_warp = max(eff_warp, warp_floor)
            # 2. Smooth boundary guard avoids high-jerk snap spikes while preserving interior accents
            eff_blend = max(12, spec.transition_frames)
            eff_easing = "smooth"
            eff_taper = True

        full_poses, full_trans, meta, boundaries = stitch_phrase_sequence(
            clips=library.clips,
            chosen_indices=chosen,
            audio=audio,
            fps=fps,
            blend_frames=eff_blend,
            easing_mode=eff_easing,
            beat_phase_offset_ms=spec.beat_phase_offset_ms,
            accent_warp_strength=eff_warp,
            sharpness_gain=spec.sharpness_gain,
            use_foot_stabilizer=True,
            boundary_taper=eff_taper,
        )
    else:
        # Ablation: Style retrieval ONLY, default linear transitions & uniform scaling
        full_poses, full_trans, meta, boundaries = stitch_phrase_sequence(
            clips=library.clips,
            chosen_indices=chosen,
            audio=audio,
            fps=fps,
            blend_frames=10,
            easing_mode="linear",
            beat_phase_offset_ms=0.0,
            accent_warp_strength=0.0,
            sharpness_gain=1.0,
            use_foot_stabilizer=False,
        )

    joints, _ = smpl_fk(full_poses, full_trans)
    return ChoreographyResult(
        condition=condition_name,
        music_id=music_id,
        instruction=spec.instruction,
        fps=fps,
        poses=full_poses,
        trans=full_trans,
        joints=joints,
        selected_clips=meta,
        boundary_frames=boundaries,
        spec=spec,
    )
