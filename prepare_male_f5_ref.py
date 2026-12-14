import json
import os
import subprocess

import librosa
import numpy as np
import scipy.signal as signal
import soundfile as sf
import torch
from ruaccent import RUAccent
from transformers import pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, "voice_ref")
PREVIEW_DIR = os.path.join(BASE_DIR, "samples_preview")
VOCALS_PATH = os.path.join(REF_DIR, "her_vocals_44k.wav")
OUT_WAV = os.path.join(REF_DIR, "male_f5_ref.wav")
OUT_JSON = os.path.join(REF_DIR, "male_f5_ref.json")
PREVIEW_WAV = os.path.join(PREVIEW_DIR, "ref_male_f5.wav")

# Cleanest single-speaker male opening segments (Theodore, Her trailer, both F0=111.6 Hz)
TARGET_SPANS = [
    (1.58, 9.75),
    (10.71, 12.89),
]


def compute_median_f0(wav: np.ndarray, sr: int = 24000) -> float:
    rms = librosa.feature.rms(y=wav, frame_length=2048, hop_length=512)[0]
    f0 = librosa.yin(wav, fmin=65, fmax=380, sr=sr, frame_length=2048, hop_length=512)
    thresh = max(0.008, float(np.max(rms)) * 0.20)
    valid = f0[(rms >= thresh) & (f0 >= 65) & (f0 <= 380)]
    if len(valid) == 0:
        return 0.0
    return float(np.median(valid))


def pick_whisper_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            util = float(parts[0])
            mem_mb = float(parts[1])
            if util > 70.0 or mem_mb > 1800.0:
                print(f"GPU busy (util={util:.0f}%, mem={mem_mb:.0f} MiB) -> running Whisper on CPU to avoid contention")
                return "cpu"
    except Exception:
        pass
    return "cuda:0"


def main() -> None:
    os.makedirs(REF_DIR, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    if not os.path.exists(VOCALS_PATH):
        raise FileNotFoundError(f"Missing isolated vocals: {VOCALS_PATH}")

    sr = 24000
    y, _ = librosa.load(VOCALS_PATH, sr=sr, mono=True)

    fade_len = int(0.02 * sr)
    gap = np.zeros(int(0.15 * sr), dtype=np.float32)
    pieces: list[np.ndarray] = []
    for i, (st_s, en_s) in enumerate(TARGET_SPANS):
        clip = y[int(st_s * sr) : int(en_s * sr)].copy()
        if len(clip) > 2 * fade_len:
            clip[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            clip[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        c_rms = float(np.sqrt(np.mean(clip ** 2)))
        if c_rms > 1e-4:
            clip = clip * (0.08 / c_rms)
        pieces.append(clip)
        if i + 1 < len(TARGET_SPANS):
            pieces.append(gap)

    combined = np.concatenate(pieces)
    sos = signal.butter(4, 65.0, btype="high", fs=sr, output="sos")
    combined = signal.sosfilt(sos, combined).astype(np.float32)
    peak = float(np.max(np.abs(combined)))
    if peak > 1e-6:
        combined = combined * ((10 ** (-1.0 / 20.0)) / peak)

    sf.write(OUT_WAV, combined, sr, subtype="PCM_16")
    sf.write(PREVIEW_WAV, combined, sr, subtype="PCM_16")

    dur = len(combined) / sr
    med_f0 = compute_median_f0(combined, sr)
    print(f"Saved {OUT_WAV} (duration={dur:.2f}s, median_f0={med_f0:.1f} Hz)")
    assert 8.0 <= dur <= 13.0, f"Unexpected duration {dur:.2f}s"
    assert 85.0 <= med_f0 <= 155.0, f"Unexpected median F0 {med_f0:.1f} Hz"

    device = pick_whisper_device()
    print(f"Transcribing male reference with openai/whisper-small on {device}...")
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",
        device=device,
    )
    audio_16k = librosa.resample(combined, orig_sr=sr, target_sr=16000)
    res = asr(
        {"array": audio_16k, "sampling_rate": 16000},
        generate_kwargs={"language": "russian", "task": "transcribe"},
    )
    raw_text = res["text"].strip()
    print(f"Raw Whisper transcript: {raw_text!r}")

    accentizer = RUAccent()
    accentizer.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False)
    accented_text = accentizer.process_all(raw_text)
    print(f"Accented transcript:    {accented_text!r}")

    payload = {
        "wav_path": OUT_WAV,
        "duration_s": round(dur, 3),
        "median_f0_hz": round(med_f0, 1),
        "raw_text": raw_text,
        "accented_text": accented_text,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved transcript JSON -> {OUT_JSON}")


if __name__ == "__main__":
    main()
