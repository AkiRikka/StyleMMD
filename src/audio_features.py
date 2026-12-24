"""Audio beat tracking, phrase segmentation, and rhythmic feature extraction via librosa."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import librosa
import numpy as np


@dataclass
class PhraseSegment:
    index: int
    start_sec: float
    end_sec: float
    beat_times: List[float]
    energy_norm: float       # 0..1 relative RMS energy
    onset_sharpness: float   # 0..1 onset peakiness
    local_bpm: float


@dataclass
class AudioAnalysis:
    wav_path: str
    duration_sec: float
    bpm: float
    beat_times: List[float]
    onset_times: List[float]
    mean_energy: float
    mean_onset_sharpness: float
    phrases: List[PhraseSegment]


def analyze_audio(wav_path: str | Path, beats_per_phrase: int = 4) -> AudioAnalysis:
    """Extract beats, tempo, RMS energy, onset sharpness, and 4-beat phrases from an audio track."""
    wav_path = str(wav_path)
    y, sr = librosa.load(wav_path, sr=22050, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))

    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=hop_length, trim=False
    )
    bpm = float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo)
    # Keep BPM in sensible dance range (75..155)
    if bpm < 70.0:
        bpm *= 2.0
    elif bpm > 165.0:
        bpm /= 2.0

    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length).tolist()
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=hop_length, backtrack=False
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_length).tolist()

    # Build a complete, clean beat grid covering [0, duration]
    beat_period = 60.0 / max(bpm, 60.0)
    if len(beat_times) < 4:
        beat_times = np.arange(0.0, duration, beat_period).tolist()
    else:
        # Extrapolate backward to near 0.0 and forward to duration if needed
        while beat_times[0] - beat_period >= 0.0:
            beat_times.insert(0, beat_times[0] - beat_period)
        while beat_times[-1] + beat_period <= duration + 0.05:
            beat_times.append(beat_times[-1] + beat_period)

    # Frame-level RMS and onset envelope
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
    onset_times_grid = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=hop_length)

    rms_p10, rms_p95 = float(np.percentile(rms, 10)), float(np.percentile(rms, 95)) + 1e-6
    ons_p10, ons_p95 = float(np.percentile(onset_env, 10)), float(np.percentile(onset_env, 95)) + 1e-6

    # Build contiguous phrases aligned to beat boundaries covering [0, duration]
    boundaries: List[Tuple[float, float, List[float]]] = []
    idx = 0
    while idx < len(beat_times) - 1:
        end_idx = min(idx + beats_per_phrase, len(beat_times) - 1)
        s_t = 0.0 if len(boundaries) == 0 else boundaries[-1][1]
        e_t = min(duration, float(beat_times[end_idx]))
        if e_t - s_t < 0.8 and len(boundaries) > 0:
            # Merge tiny trailing sliver into previous phrase
            prev_s, _, prev_bt = boundaries[-1]
            extra_bt = [t for t in beat_times if prev_s <= t <= duration]
            boundaries[-1] = (prev_s, duration, extra_bt)
            break
        seg_bt = [t for t in beat_times if s_t - 0.01 <= t <= e_t + 0.01]
        boundaries.append((s_t, e_t, seg_bt))
        idx = end_idx
        if e_t >= duration - 0.05:
            break

    # Ensure last boundary reaches exact track duration
    if boundaries and boundaries[-1][1] < duration - 0.02:
        prev_s, _, _ = boundaries[-1]
        seg_bt = [t for t in beat_times if prev_s - 0.01 <= t <= duration + 0.01]
        boundaries[-1] = (prev_s, duration, seg_bt)

    phrases: List[PhraseSegment] = []
    for p_idx, (s_t, e_t, seg_bt) in enumerate(boundaries):
        rms_mask = (rms_times >= s_t) & (rms_times <= e_t)
        ons_mask = (onset_times_grid >= s_t) & (onset_times_grid <= e_t)
        seg_rms = float(rms[rms_mask].mean()) if rms_mask.any() else float(rms.mean())
        seg_ons = onset_env[ons_mask] if ons_mask.any() else onset_env
        e_norm = float(np.clip((seg_rms - rms_p10) / (rms_p95 - rms_p10), 0.0, 1.0))
        # Onset sharpness = ratio of peak onset to mean onset, normalized
        ons_peak = float(np.percentile(seg_ons, 92))
        o_norm = float(np.clip((ons_peak - ons_p10) / (ons_p95 - ons_p10), 0.0, 1.0))
        if len(seg_bt) >= 2:
            diffs = np.diff(seg_bt)
            med_diff = float(np.median(diffs))
            local_bpm = 60.0 / max(med_diff, 0.25)
        else:
            local_bpm = bpm
        phrases.append(PhraseSegment(
            index=p_idx,
            start_sec=round(s_t, 4),
            end_sec=round(e_t, 4),
            beat_times=[round(float(t), 4) for t in seg_bt],
            energy_norm=round(e_norm, 4),
            onset_sharpness=round(o_norm, 4),
            local_bpm=round(local_bpm, 2),
        ))

    return AudioAnalysis(
        wav_path=wav_path,
        duration_sec=round(duration, 4),
        bpm=round(bpm, 2),
        beat_times=[round(float(t), 4) for t in beat_times if 0.0 <= t <= duration],
        onset_times=[round(float(t), 4) for t in onset_times if 0.0 <= t <= duration],
        mean_energy=round(float(np.mean([p.energy_norm for p in phrases])), 4),
        mean_onset_sharpness=round(float(np.mean([p.onset_sharpness for p in phrases])), 4),
        phrases=phrases,
    )
