import json
import os
import sys
import tempfile
import threading
import time

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from audio_player import time_stretch_wsola
from f5_engine import SAMPLE_RATE, cache_key, lookup_cached_audio, ogg_cache_path, save_ogg_atomic
from log_parser import ClientLogTailer, DialogueFilter

DIALOGUES_JSON = os.path.join(BASE_DIR, "data", "poe2_dialogues.json")


def test_parser() -> None:
    print("[1/3] Running parser unit tests...")
    flt = DialogueFilter(require_cyrillic=True, dedup_window_sec=2.5)

    ev1 = flt.parse_line(
        "2026/12/12 18:00:01 123456 bdfe0bdf [INFO Client 8664] : Капитан: Держи курс на берег, изгнанник!",
        now=10.0,
    )
    assert ev1 is not None and ev1.speaker == "Капитан" and "Держи курс" in ev1.text

    ev2 = flt.parse_line(
        "2026/12/12 18:00:02 123456 bdfe0bdf [INFO Client 8664] Рассказчик: <white>{Тьма} сгущается над Рэкластом.",
        now=10.5,
    )
    assert ev2 is not None and ev2.speaker == "Рассказчик" and ev2.text == "Тьма сгущается над Рэкластом."

    ev_dup = flt.parse_line(
        "2026/12/12 18:00:02 123456 bdfe0bdf [INFO Client 8664] : Капитан: Держи курс на берег, изгнанник!",
        now=11.0,
    )
    assert ev_dup is None

    ev_after = flt.parse_line(
        "2026/12/12 18:00:05 123456 bdfe0bdf [INFO Client 8664] : Капитан: Держи курс на берег, изгнанник!",
        now=13.0,
    )
    assert ev_after is not None

    rejected_lines = [
        "2026/12/12 18:00:01 123456 bdfe0bdf [INFO Client 8664] #GlobalPlayer: Привет всем!",
        "2026/12/12 18:00:01 123456 bdfe0bdf [INFO Client 8664] $TradeBot: Продам сферу",
        "2026/12/12 18:00:01 123456 bdfe0bdf [INFO Client 8664] %PartyMate: Бегу к боссу",
        "2026/12/12 18:00:01 123456 bdfe0bdf [INFO Client 8664] &GuildMate: Привет гильдии",
        "2026/12/12 18:00:01 123456 bdfe0bdf [INFO Client 8664] @From <TAG> Player: Хочу купить",
        "2026/12/12 18:00:01 123456 bdfe0bdf [INFO Client 8664] <GUILD> Игрок: тест локального чата",
        "2026/12/12 18:00:01 123456 bdfe0bdf [INFO Client 8664] : Вы вошли в область Берег.",
        "2026/12/12 18:00:01 123456 bdfe0bdf [INFO Client 8664] [D3D12] Allow Tearing: true",
        "2026/12/12 18:00:01 123456 bdfe0bdf [INFO Client 8664] Async connecting to sto.login.pathofexile2.com:21261",
    ]
    for bad in rejected_lines:
        assert flt.parse_line(bad, now=20.0) is None, f"Should reject: {bad}"

    print("  Parser unit tests PASSED.")


def test_tailer() -> None:
    print("[2/3] Running live ClientLogTailer test...")
    with tempfile.TemporaryDirectory() as tmpdir:
        log_path = os.path.join(tmpdir, "Client.txt")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("2026/12/12 18:00:00 100 abc [INFO Client 1] : Старая строка: не должна читаться\n")

        tailer = ClientLogTailer(log_path, poll_interval=0.03)
        captured: list[str] = []

        def _reader():
            for line in tailer.follow(from_beginning=False):
                captured.append(line)
                if len(captured) >= 2:
                    tailer.stop()
                    break

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        time.sleep(0.15)

        with open(log_path, "a", encoding="utf-8") as f:
            f.write("2026/12/12 18:00:01 101 abc [INFO Client 1] : Новая реплика: Привет!\n")
            f.flush()
        time.sleep(0.15)

        with open(log_path, "w", encoding="utf-8") as f:
            f.write("2026/12/12 18:00:02 102 abc [INFO Client 2] : После рестарта: Всё работает!\n")
            f.flush()

        t.join(timeout=3.0)
        tailer.stop()

        assert len(captured) == 2
        assert "Новая реплика" in captured[0]
        assert "После рестарта" in captured[1]

    print("  Live ClientLogTailer test PASSED.")


def test_ogg_cache_zero_gpu() -> None:
    print("[3/3] Running Zero-GPU OGG cache & extracted dialogues test...")
    assert "torch" not in sys.modules, "Zero-GPU cache lookup must NOT import torch!"
    assert os.path.exists(DIALOGUES_JSON), f"Missing {DIALOGUES_JSON}"
    with open(DIALOGUES_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["poe2_count"] > 10000, f"Expected >10000 PoE 2 lines, got {data['poe2_count']}"

    with tempfile.TemporaryDirectory() as tmp_cache:
        sample_txt = "Странник, этот мир прогнил до самого основания."
        h = cache_key(sample_txt)
        p = ogg_cache_path(tmp_cache, h)
        tone = 0.25 * np.sin(2.0 * np.pi * 120.0 * np.arange(SAMPLE_RATE) / SAMPLE_RATE).astype(np.float32)
        save_ogg_atomic(p, tone, SAMPLE_RATE)

        t0 = time.perf_counter()
        hit = lookup_cached_audio(tmp_cache, "  странник,   этот мир   прогнил до самого основания. ")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert hit is not None
        wav, hit_path = hit
        assert hit_path == p
        assert len(wav) == SAMPLE_RATE
        assert dt_ms < 25.0, f"Cache lookup too slow: {dt_ms:.2f} ms"
        assert "torch" not in sys.modules, "torch should still not be imported!"
        print(f"  Zero-GPU OGG lookup verified in {dt_ms:.2f} ms | PoE 2 lines={data['poe2_count']}")

    print("  Zero-GPU OGG cache test PASSED.")


def test_wsola_speed() -> None:
    print("[4/4] Running Zero-GPU WSOLA speed-stretch test...")
    dur_s = 3.0
    t = np.arange(int(SAMPLE_RATE * dur_s), dtype=np.float32) / SAMPLE_RATE
    # 120 Hz harmonic male-like test signal
    sig = (0.35 * np.sin(2.0 * np.pi * 120.0 * t) + 0.15 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)

    out_1 = time_stretch_wsola(sig, 1.0, SAMPLE_RATE)
    assert len(out_1) == len(sig)

    for spd in (1.2, 1.5):
        t0 = time.perf_counter()
        out = time_stretch_wsola(sig, spd, SAMPLE_RATE)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert len(out) > 0 and np.all(np.isfinite(out))
        ratio = len(sig) / len(out)
        assert abs(ratio - spd) < 0.08, f"Unexpected ratio {ratio:.3f} for speed {spd}"
        print(f"  WSOLA {spd:.1f}x: ratio={ratio:.3f} in {dt_ms:.1f} ms")

    assert "torch" not in sys.modules, "WSOLA speed test must NOT import torch!"
    print("  Zero-GPU WSOLA speed-stretch test PASSED.")


if __name__ == "__main__":
    test_parser()
    test_tailer()
    test_ogg_cache_zero_gpu()
    test_wsola_speed()
    print("\nALL ZERO-GPU PIPELINE TESTS PASSED.")
