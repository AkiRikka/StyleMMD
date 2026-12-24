"""Download the 10 frozen held-out full-length AIST++ sFM music tracks (1 per genre,
spanning slow ~85 BPM to fast ~135 BPM), trimmed cleanly to 16.0 seconds each.

Split hygiene (ZERO data leakage):
  - Held-out test music IDs (10 tracks, excluded completely from the motion clip library):
      mBR0 (Break), mPO1 (Pop), mLO2 (Lock), mMH3 (Middle Hip-hop), mLH4 (LA Hip-hop),
      mHO5 (House), mWA0 (Waack), mKR2 (Krump), mJS3 (Street Jazz), mJB5 (Ballet Jazz)
  - Motion clip library is built strictly from the remaining 50 AIST++ music IDs.
"""

import json
import subprocess
import urllib.request
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
AUDIO_WAV_DIR = PROJ / "data" / "audio" / "heldout_wav"
AUDIO_MP3_DIR = PROJ / "web" / "public" / "audio"
TMP_DIR = PROJ / "data" / "audio" / "_tmp_mp4"

# 10 held-out full-choreography (sFM) tracks — 1 per genre, covering mXX0..mXX5 tempos
HELDOUT_TRACKS = [
    ("mBR0", "Break",          "gBR", "gBR_sFM_c01_d04_mBR0_ch01"),
    ("mPO1", "Pop",            "gPO", "gPO_sFM_c01_d10_mPO1_ch02"),
    ("mLO2", "Lock",           "gLO", "gLO_sFM_c01_d13_mLO2_ch03"),
    ("mMH3", "Middle Hip-hop", "gMH", "gMH_sFM_c01_d22_mMH3_ch04"),
    ("mLH4", "LA Hip-hop",     "gLH", "gLH_sFM_c01_d16_mLH4_ch05"),
    ("mHO5", "House",          "gHO", "gHO_sFM_c01_d19_mHO5_ch06"),
    ("mWA0", "Waack",          "gWA", "gWA_sFM_c01_d25_mWA0_ch01"),
    ("mKR2", "Krump",          "gKR", "gKR_sFM_c01_d28_mKR2_ch03"),
    ("mJS3", "Street Jazz",    "gJS", "gJS_sFM_c01_d01_mJS3_ch04"),
    ("mJB5", "Ballet Jazz",    "gJB", "gJB_sFM_c01_d07_mJB5_ch06"),
]

BASE_URL = "https://storage.repository.aist.go.jp/1095/v1.0.0/video/10M/{video_name}.mp4"
CLIP_DURATION_SEC = 16.0


def main():
    AUDIO_WAV_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_MP3_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # Remove old 8s files from earlier draft
    for p in list(AUDIO_WAV_DIR.glob("*.wav")) + list(AUDIO_MP3_DIR.glob("*.mp3")):
        p.unlink()

    import librosa

    manifest = []
    for music_id, genre_name, genre_code, video_name in HELDOUT_TRACKS:
        wav_path = AUDIO_WAV_DIR / f"{music_id}.wav"
        mp3_path = AUDIO_MP3_DIR / f"{music_id}.mp3"
        url = BASE_URL.format(video_name=video_name)

        tmp_mp4 = TMP_DIR / f"{music_id}.mp4"
        print(f"[{music_id}] Downloading {video_name}.mp4 ...")
        urllib.request.urlretrieve(url, tmp_mp4)
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(tmp_mp4),
                "-t", str(CLIP_DURATION_SEC),
                "-vn", "-ac", "1", "-ar", "22050",
                str(wav_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(tmp_mp4),
                "-t", str(CLIP_DURATION_SEC),
                "-vn", "-ac", "2", "-ar", "44100", "-b:a", "128k",
                str(mp3_path),
            ],
            check=True,
        )
        tmp_mp4.unlink(missing_ok=True)

        y, sr = librosa.load(str(wav_path), sr=22050)
        dur = float(librosa.get_duration(y=y, sr=sr))
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo[0]) if hasattr(tempo, "__len__") else float(tempo)
        beat_times = librosa.frames_to_time(beats, sr=sr).tolist()
        manifest.append({
            "music_id": music_id,
            "genre_code": genre_code,
            "genre_name": genre_name,
            "source_video": video_name,
            "source_url": url,
            "duration_sec": round(dur, 3),
            "estimated_bpm": round(bpm, 2),
            "num_beats": int(len(beats)),
            "beat_times": [round(t, 4) for t in beat_times],
            "wav_rel": f"data/audio/heldout_wav/{music_id}.wav",
            "mp3_rel": f"web/public/audio/{music_id}.mp3",
        })
        print(f"[{music_id}] {genre_name:14s} | {dur:5.1f}s | {bpm:6.1f} BPM | {len(beats):2d} beats")

    manifest_path = PROJ / "data" / "heldout_tracks.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {len(manifest)} held-out 16s tracks to {manifest_path}")


if __name__ == "__main__":
    main()
