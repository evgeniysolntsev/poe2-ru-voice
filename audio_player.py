import threading
import time

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 24000


def time_stretch_wsola(wav_f32: np.ndarray, speed: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Pure-NumPy pitch-preserving WSOLA time-stretch using normalized cross-correlation."""
    arr = np.asarray(wav_f32, dtype=np.float32).reshape(-1)
    if abs(speed - 1.0) < 0.01 or len(arr) < 1024:
        return arr

    spd = float(np.clip(speed, 0.65, 2.0))
    win_len = int(0.032 * sr)
    if win_len % 2 == 1:
        win_len += 1
    syn_hop = win_len // 2
    ana_hop = max(1, int(round(syn_hop * spd)))
    search = int(0.012 * sr)
    win = np.hanning(win_len).astype(np.float32)

    est_frames = int(np.ceil(max(1, len(arr) - win_len) / ana_hop)) + 2
    out_len = est_frames * syn_hop + win_len
    out = np.zeros(out_len, dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)

    out[:win_len] += arr[:win_len] * win
    norm[:win_len] += win
    prev_in = 0
    out_pos = syn_hop
    target_in = ana_hop

    while target_in + win_len <= len(arr) and out_pos + win_len <= out_len:
        ref_start = prev_in + syn_hop
        if ref_start + win_len <= len(arr):
            ref = arr[ref_start : ref_start + syn_hop]
            lo = max(0, target_in - search)
            hi = min(len(arr) - win_len, target_in + search)
            ref_energy = float(np.dot(ref, ref))
            if hi > lo and ref_energy > 1e-8:
                cand_slice = arr[lo : hi + syn_hop]
                cc = np.correlate(cand_slice, ref, mode="valid")
                sq = cand_slice.astype(np.float64) ** 2
                csum = np.concatenate(([0.0], np.cumsum(sq)))
                cand_energy = csum[syn_hop:] - csum[:-syn_hop]
                ncc = cc / (np.sqrt(cand_energy * ref_energy) + 1e-8)
                in_pos = lo + int(np.argmax(ncc))
            else:
                in_pos = target_in
        else:
            in_pos = target_in

        frame = arr[in_pos : in_pos + win_len]
        out[out_pos : out_pos + win_len] += frame * win
        norm[out_pos : out_pos + win_len] += win
        prev_in = in_pos
        out_pos += syn_hop
        target_in += ana_hop

    valid_len = min(out_pos + win_len - syn_hop, out_len)
    out = out[:valid_len]
    norm = norm[:valid_len]
    mask = norm > 1e-4
    out[mask] /= norm[mask]
    out = np.clip(out, -0.99, 0.99)

    fade = min(int(0.006 * sr), len(out) // 4)
    if fade > 1:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    return out.astype(np.float32)


class AudioPlayer:
    """Thread-safe 24 kHz mono audio player with live volume, pause, mute, and click-free skip."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, volume: float = 0.90):
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._volume = float(np.clip(volume, 0.0, 1.5))
        self._paused = False
        self._muted = False
        self._skip_generation = 0

    @property
    def volume(self) -> float:
        with self._lock:
            return self._volume

    def set_volume(self, value: float) -> None:
        with self._lock:
            self._volume = float(np.clip(value, 0.0, 1.5))

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    def pause(self) -> None:
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False

    def toggle_pause(self) -> bool:
        with self._lock:
            self._paused = not self._paused
            return self._paused

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    def mute(self) -> None:
        with self._lock:
            self._muted = True

    def unmute(self) -> None:
        with self._lock:
            self._muted = False

    def toggle_mute(self) -> bool:
        with self._lock:
            self._muted = not self._muted
            return self._muted

    def stop_current(self) -> None:
        with self._lock:
            self._skip_generation += 1

    def current_generation(self) -> int:
        with self._lock:
            return self._skip_generation

    def play_chunk(
        self,
        wav_f32: np.ndarray,
        cancel_event: threading.Event | None = None,
        generation: int | None = None,
    ) -> bool:
        """Play a 24 kHz mono float32 array. Returns False if cancelled/skipped before completion."""
        if wav_f32 is None or len(wav_f32) == 0:
            return True

        data = np.asarray(wav_f32, dtype=np.float32).reshape(-1)
        block_size = 1024
        fade_samples = min(int(0.010 * self.sample_rate), block_size)
        pos = 0
        total = len(data)
        target_gen = self.current_generation() if generation is None else generation

        with sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="float32", blocksize=block_size) as stream:
            while pos < total:
                if cancel_event is not None and cancel_event.is_set():
                    return False

                with self._lock:
                    paused = self._paused
                    muted = self._muted
                    vol = 0.0 if muted else self._volume
                    gen = self._skip_generation

                if gen != target_gen:
                    # 10 ms fade-out tail to avoid click on skip
                    tail_end = min(total, pos + fade_samples)
                    tail = data[pos:tail_end].copy() * vol
                    if len(tail) > 1:
                        tail *= np.linspace(1.0, 0.0, len(tail), dtype=np.float32)
                        stream.write(tail.reshape(-1, 1))
                    return False

                if paused:
                    stream.write(np.zeros((block_size, 1), dtype=np.float32))
                    time.sleep(0.01)
                    continue

                end = min(total, pos + block_size)
                block = data[pos:end] * vol
                if len(block) < block_size:
                    padded = np.zeros(block_size, dtype=np.float32)
                    padded[: len(block)] = block
                    block = padded
                block = np.clip(block, -0.99, 0.99)
                stream.write(block.reshape(-1, 1))
                pos = end

        return True
