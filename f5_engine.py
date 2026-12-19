import contextlib
import hashlib
import io
import json
import math
import os
import re
import threading
from typing import Iterator

import numpy as np
import soundfile as sf

SAMPLE_RATE = 24000

CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")

ROMAN_MAP = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
    "X": 10,
}

DIGRAPH_MAP = [
    ("shch", "щ"),
    ("sch", "щ"),
    ("sh", "ш"),
    ("ch", "ч"),
    ("th", "т"),
    ("ph", "ф"),
    ("ck", "к"),
    ("qu", "кв"),
    ("ae", "э"),
    ("oe", "э"),
    ("zh", "ж"),
    ("kh", "х"),
    ("ts", "ц"),
]

SINGLE_LATIN_MAP = {
    "a": "а",
    "b": "б",
    "c": "к",
    "d": "д",
    "e": "е",
    "f": "ф",
    "g": "г",
    "h": "х",
    "i": "и",
    "j": "дж",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "o": "о",
    "p": "п",
    "q": "к",
    "r": "р",
    "s": "с",
    "t": "т",
    "u": "у",
    "v": "в",
    "w": "в",
    "x": "кс",
    "y": "и",
    "z": "з",
}


def normalize_for_cache(text: str) -> str:
    """Canonical normalization shared by extractor, pre-cacher, and runtime lookup."""
    s = re.sub(r"<<[^<>]*>>", " ", text)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def cache_key(text: str) -> str:
    return hashlib.sha1(normalize_for_cache(text).encode("utf-8")).hexdigest()


def ogg_cache_path(cache_dir: str, digest: str) -> str:
    return os.path.join(cache_dir, digest[:2], f"{digest}.ogg")


def save_ogg_atomic(path: str, wav_f32: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.ogg"
    arr = np.asarray(wav_f32, dtype=np.float32).reshape(-1)
    try:
        # Use OPUS in OGG container to avoid libsndfile libvorbis 0xc00000fd stack overflow on long (>30s) lines
        sf.write(tmp, arr, sr, format="OGG", subtype="OPUS")
    except Exception:
        import subprocess
        import imageio_ffmpeg

        ff = imageio_ffmpeg.get_ffmpeg_exe()
        res = subprocess.run(
            [ff, "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0", "-c:a", "libvorbis", "-q:a", "5", tmp],
            input=arr.tobytes(),
            capture_output=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"OGG encode failed: {res.stderr.decode(errors='replace')}")
    os.replace(tmp, path)


def lookup_cached_audio(cache_dir: str, text: str) -> tuple[np.ndarray, str] | None:
    """Zero-GPU fast lookup (<2 ms) for pre-cached OGG Vorbis dialogue audio."""
    if not cache_dir or not os.path.isdir(cache_dir):
        return None
    digest = cache_key(text)
    path = ogg_cache_path(cache_dir, digest)
    if not (os.path.exists(path) and os.path.getsize(path) > 200):
        return None
    try:
        wav, sr = sf.read(path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
        return np.asarray(wav, dtype=np.float32).reshape(-1), path
    except Exception:
        return None


def count_cached_audio(cache_dir: str) -> int:
    if not cache_dir or not os.path.isdir(cache_dir):
        return 0
    total = 0
    try:
        with os.scandir(cache_dir) as it:
            for entry in it:
                if entry.is_dir():
                    with os.scandir(entry.path) as sub:
                        for f in sub:
                            if f.name.endswith(".ogg") and f.is_file():
                                total += 1
                elif entry.name.endswith(".ogg") and entry.is_file():
                    total += 1
    except OSError:
        pass
    return total


def _transliterate_latin(match: re.Match) -> str:
    w = match.group(0).lower()
    out: list[str] = []
    i = 0
    while i < len(w):
        matched = False
        for dg, ru in DIGRAPH_MAP:
            if w.startswith(dg, i):
                out.append(ru)
                i += len(dg)
                matched = True
                break
        if not matched:
            out.append(SINGLE_LATIN_MAP.get(w[i], ""))
            i += 1
    return "".join(out)


def _replace_roman(match: re.Match, num2words_fn) -> str:
    prefix = match.group(1) or ""
    roman = match.group(2)
    val = ROMAN_MAP.get(roman)
    if val is None:
        return match.group(0)
    try:
        word = num2words_fn(val, lang="ru")
    except Exception:
        word = str(val)
    return f"{prefix}{word}"


def _replace_number(match: re.Match, num2words_fn) -> str:
    full = match.group(0)
    m_ord = re.match(r"^(\d+)-([а-яА-ЯёЁ]+)$", full)
    if m_ord:
        num = int(m_ord.group(1))
        try:
            return num2words_fn(num, to="ordinal", lang="ru")
        except Exception:
            return num2words_fn(num, lang="ru")
    if "." in full or "," in full:
        num_str = full.replace(",", ".")
        try:
            return num2words_fn(float(num_str), lang="ru")
        except Exception:
            pass
    try:
        return num2words_fn(int(full), lang="ru")
    except Exception:
        return full


def prepare_for_f5(text: str) -> str:
    from num2words import num2words

    s = text.strip()
    s = re.sub(
        r"\b((?:Акт|Глава|Часть|Уровень|Этап)\s+)(X|IX|VIII|VII|VI|V|IV|III|II|I)\b",
        lambda m: _replace_roman(m, num2words),
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"(?:^|\s)(X|IX|VIII|VII|VI|IV|III|II)\b",
        lambda m: " " + num2words(ROMAN_MAP[m.group(1)], lang="ru"),
        s,
    )
    s = re.sub(r"\d+(?:-[а-яА-ЯёЁ]+|[.,]\d+)?", lambda m: _replace_number(m, num2words), s)
    s = re.sub(r"[A-Za-z]+", _transliterate_latin, s)
    s = re.sub(r"\s*[—–]\s*", ", ", s)
    s = s.replace("…", "...")
    s = re.sub(r"[^а-яА-ЯёЁ0-9\s.,!?;:\-()]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def has_cyrillic(s: str) -> bool:
    return bool(CYRILLIC_RE.search(s))


def split_chunks(text: str, max_len: int = 210) -> list[str]:
    text = text.strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?;])\s+", text)
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_len:
            if cur:
                chunks.append(cur)
                cur = ""
            parts = re.split(r"(?<=,)\s+", sent)
            sub_cur = ""
            for p in parts:
                if len(sub_cur) + len(p) + 1 <= max_len:
                    sub_cur = (sub_cur + " " + p).strip()
                else:
                    if sub_cur:
                        chunks.append(sub_cur)
                    while len(p) > max_len:
                        cut = p.rfind(" ", 0, max_len)
                        if cut <= 0:
                            cut = max_len
                        chunks.append(p[:cut].strip())
                        p = p[cut:].strip()
                    sub_cur = p
            if sub_cur:
                chunks.append(sub_cur)
        elif len(cur) + len(sent) + 1 <= max_len:
            cur = (cur + " " + sent).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)

    out: list[str] = []
    for c in chunks:
        if not has_cyrillic(c):
            continue
        if c[-1] not in ".!?…":
            c = c + "."
        out.append(c)
    return out


def accent_and_split(raw_text: str, accentizer, allowed_chars: set[str], max_len: int = 210) -> list[str]:
    prep = prepare_for_f5(raw_text)
    if not prep or not has_cyrillic(prep):
        return []
    stressed = accentizer.process_all(prep)
    filtered = "".join(ch if (ch in allowed_chars or ch in " .,!?;:-+") else " " for ch in stressed)
    filtered = re.sub(r"\s+", " ", filtered).strip()
    return split_chunks(filtered, max_len=max_len)


def _low_shelf_biquad(fc: float, gain_db: float, sr: int, slope: float = 0.707) -> tuple[np.ndarray, np.ndarray]:
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(A) * alpha

    b0 = A * ((A + 1.0) - (A - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) - (A - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (A + 1.0) + (A - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0)
    a2 = (A + 1.0) + (A - 1.0) * cos_w0 - two_sqrt_a_alpha

    return (
        np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64),
        np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64),
    )


def apply_narrator_fx(wav_f32: np.ndarray, sr: int = SAMPLE_RATE, enabled: bool = True) -> np.ndarray:
    """Apply clean narrator mastering: 65 Hz HPF, +1.5 dB low-shelf @ 130 Hz, RMS=0.14, -1 dB soft limit."""
    arr = np.asarray(wav_f32, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return arr

    if enabled:
        import scipy.signal as signal

        sos_hp = signal.butter(4, 65.0, btype="high", fs=sr, output="sos")
        arr = signal.sosfilt(sos_hp, arr).astype(np.float64)
        b_ls, a_ls = _low_shelf_biquad(fc=130.0, gain_db=1.5, sr=sr)
        arr = signal.lfilter(b_ls, a_ls, arr).astype(np.float32)

    active = arr[np.abs(arr) > 0.005]
    if len(active) > 100:
        cur_rms = float(np.sqrt(np.mean(active ** 2)))
        if cur_rms > 1e-4:
            gain = max(0.35, min(0.14 / cur_rms, 3.0))
            arr = arr * gain

    ceiling = 10.0 ** (-1.0 / 20.0)
    arr = ceiling * np.tanh(arr / ceiling)

    fade = min(int(0.008 * sr), len(arr) // 4)
    if fade > 1:
        arr[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        arr[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    return arr.astype(np.float32)


class _SilentTqdm:
    def __init__(self, iterable=None, *args, **kwargs):
        self.iterable = iterable or []

    def __iter__(self):
        return iter(self.iterable)

    @staticmethod
    def tqdm(iterable=None, *args, **kwargs):
        return iterable or []


_TORCHAUDIO_PATCHED = False


def _patch_torchaudio_soundfile() -> None:
    global _TORCHAUDIO_PATCHED
    if _TORCHAUDIO_PATCHED:
        return
    import torch
    import torchaudio

    def _sf_load(
        uri,
        frame_offset=0,
        num_frames=-1,
        normalize=True,
        channels_first=True,
        format=None,
        buffer_size=4096,
        backend=None,
    ):
        data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
        if frame_offset:
            data = data[frame_offset:]
        if num_frames > 0:
            data = data[:num_frames]
        t = torch.from_numpy(data.T.copy() if channels_first else data.copy())
        return t, int(sr)

    def _sf_save(
        uri,
        src,
        sample_rate,
        channels_first=True,
        format=None,
        encoding=None,
        bits_per_sample=None,
        buffer_size=4096,
        backend=None,
        compression=None,
    ):
        arr = src.detach().cpu().numpy()
        if channels_first and arr.ndim == 2:
            arr = arr.T
        sf.write(str(uri), arr, int(sample_rate))

    torchaudio.load = _sf_load
    torchaudio.save = _sf_save
    _TORCHAUDIO_PATCHED = True


class F5Narrator:
    """F5-TTS_RUSSIAN + RUAccent narrator with lazy CUDA loading and OGG Vorbis caching."""

    def __init__(self, ref_json_path: str, cache_dir: str, device: str = "cuda"):
        self.ref_json_path = ref_json_path
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.requested_device = device
        self.device = device

        self._lock = threading.Lock()
        self._f5tts = None
        self._accentizer = None
        self._allowed_chars: set[str] = set()
        self._ref_wav = ""
        self._ref_text = ""

    @property
    def is_loaded(self) -> bool:
        return self._f5tts is not None

    @property
    def allowed_chars(self) -> set[str]:
        return self._allowed_chars

    @property
    def accentizer(self):
        return self._accentizer

    def load(self) -> None:
        _patch_torchaudio_soundfile()
        import torch
        from f5_tts.api import F5TTS
        from huggingface_hub import hf_hub_download
        from ruaccent import RUAccent

        dev = self.requested_device
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"
        self.device = dev

        if not os.path.exists(self.ref_json_path):
            raise FileNotFoundError(f"Missing F5 reference JSON: {self.ref_json_path}")
        with open(self.ref_json_path, "r", encoding="utf-8") as f:
            ref_info = json.load(f)
        self._ref_wav = ref_info["wav_path"]
        self._ref_text = ref_info["accented_text"]
        if not os.path.exists(self._ref_wav):
            raise FileNotFoundError(f"Missing F5 reference WAV: {self._ref_wav}")

        ckpt_path = hf_hub_download("Misha24-10/F5-TTS_RUSSIAN", "F5TTS_v1_Base_v2/model_last_inference.safetensors")
        vocab_path = hf_hub_download("Misha24-10/F5-TTS_RUSSIAN", "F5TTS_v1_Base/vocab.txt")
        with open(vocab_path, "r", encoding="utf-8") as f:
            self._allowed_chars = {line.rstrip("\n") for line in f}

        accentizer = RUAccent()
        accentizer.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False)

        f5tts = F5TTS(
            model="F5TTS_v1_Base",
            ckpt_file=ckpt_path,
            vocab_file=vocab_path,
            device=self.device,
        )

        with self._lock:
            self._accentizer = accentizer
            self._f5tts = f5tts

    def set_voice_reference(self, wav_path: str, ref_text: str | None = None) -> None:
        if not os.path.exists(wav_path):
            raise FileNotFoundError(f"Voice reference not found: {wav_path}")
        sibling_json = os.path.splitext(wav_path)[0] + ".json"
        if ref_text is None and os.path.exists(sibling_json):
            with open(sibling_json, "r", encoding="utf-8") as f:
                info = json.load(f)
            ref_text = info.get("accented_text") or info.get("raw_text")
        with self._lock:
            self._ref_wav = wav_path
            if ref_text:
                self._ref_text = ref_text

    def _infer_chunk(self, chunk_text: str, speed: float) -> np.ndarray:
        import librosa

        spd = max(0.70, min(1.30, float(speed) * (0.90 if len(chunk_text) < 25 else 1.0)))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            wav, sr, _spec = self._f5tts.infer(
                ref_file=self._ref_wav,
                ref_text=self._ref_text,
                gen_text=chunk_text,
                show_info=lambda *_: None,
                progress=_SilentTqdm,
                nfe_step=32,
                cfg_strength=2.0,
                speed=spd,
                remove_silence=False,
                seed=42,
            )
        arr = np.asarray(wav, dtype=np.float32)
        if sr != SAMPLE_RATE:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=SAMPLE_RATE)
        if len(arr) > 0:
            trimmed, _ = librosa.effects.trim(arr, top_db=35)
            if len(trimmed) > int(0.10 * SAMPLE_RATE):
                arr = trimmed
        if len(arr) < int(0.10 * SAMPLE_RATE):
            raise RuntimeError(f"F5-TTS returned empty/short audio for chunk: {chunk_text!r}")
        return arr

    def synthesize_chunks(
        self,
        raw_text: str,
        speed: float = 1.0,
        cinematic_fx: bool = True,
        use_cache: bool = True,
        cancel_event: threading.Event | None = None,
        pre_stressed_chunks: list[str] | None = None,
        **kwargs,
    ) -> Iterator[tuple[int, int, np.ndarray, bool]]:
        if use_cache:
            cached = lookup_cached_audio(self.cache_dir, raw_text)
            if cached is not None:
                yield (0, 1, cached[0], True)
                return

        if not self.is_loaded:
            raise RuntimeError("F5Narrator is not loaded. Call load() first.")

        chunks = (
            pre_stressed_chunks
            if pre_stressed_chunks is not None
            else accent_and_split(raw_text, self._accentizer, self._allowed_chars)
        )
        if not chunks:
            return

        total = len(chunks)
        accumulated: list[np.ndarray] = []
        head_pad = np.zeros(int(0.03 * SAMPLE_RATE), dtype=np.float32)
        tail_pad = np.zeros(int(0.06 * SAMPLE_RATE), dtype=np.float32)
        mid_gap = np.zeros(int(0.10 * SAMPLE_RATE), dtype=np.float32)

        for idx, ch_txt in enumerate(chunks):
            if cancel_event is not None and cancel_event.is_set():
                return

            with self._lock:
                raw_wav = self._infer_chunk(ch_txt, speed=speed)

            processed = apply_narrator_fx(raw_wav, sr=SAMPLE_RATE, enabled=cinematic_fx)
            padded = np.concatenate([head_pad, processed, tail_pad])
            accumulated.append(padded)
            if idx + 1 < total:
                accumulated.append(mid_gap)

            yield (idx, total, padded, False)

        if use_cache and accumulated and (cancel_event is None or not cancel_event.is_set()):
            full_wav = np.concatenate(accumulated) if len(accumulated) > 1 else accumulated[0]
            save_ogg_atomic(ogg_cache_path(self.cache_dir, cache_key(raw_text)), full_wav, SAMPLE_RATE)

    def synthesize_line(
        self,
        raw_text: str,
        speed: float = 1.0,
        cinematic_fx: bool = True,
        pre_stressed_chunks: list[str] | None = None,
        use_cache: bool = False,
    ) -> tuple[np.ndarray, str]:
        if not self.is_loaded:
            raise RuntimeError("F5Narrator is not loaded. Call load() first.")
        chunks = (
            pre_stressed_chunks
            if pre_stressed_chunks is not None
            else accent_and_split(raw_text, self._accentizer, self._allowed_chars)
        )
        if not chunks:
            raise RuntimeError(f"No speakable chunks from {raw_text!r}")

        pieces: list[np.ndarray] = []
        head_pad = np.zeros(int(0.03 * SAMPLE_RATE), dtype=np.float32)
        tail_pad = np.zeros(int(0.06 * SAMPLE_RATE), dtype=np.float32)
        mid_gap = np.zeros(int(0.10 * SAMPLE_RATE), dtype=np.float32)

        for ci, ch_txt in enumerate(chunks):
            with self._lock:
                raw_wav = self._infer_chunk(ch_txt, speed=speed)
            processed = apply_narrator_fx(raw_wav, sr=SAMPLE_RATE, enabled=cinematic_fx)
            pieces.append(np.concatenate([head_pad, processed, tail_pad]))
            if ci + 1 < len(chunks):
                pieces.append(mid_gap)

        full = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        if use_cache:
            save_ogg_atomic(ogg_cache_path(self.cache_dir, cache_key(raw_text)), full, SAMPLE_RATE)
        return full, " ".join(chunks)

    def release_cuda_cache(self) -> None:
        if self.device == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
