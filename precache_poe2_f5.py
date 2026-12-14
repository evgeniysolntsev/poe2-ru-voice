import argparse
import json
import os
import subprocess
import time

import librosa
import numpy as np
import soundfile as sf

from f5_engine import (
    SAMPLE_RATE,
    F5Narrator,
    accent_and_split,
    lookup_cached_audio,
    ogg_cache_path,
    save_ogg_atomic,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_OGG_DIR = os.path.join(BASE_DIR, "cache_ogg")
PREVIEW_DIR = os.path.join(BASE_DIR, "samples_preview")
REF_JSON = os.path.join(BASE_DIR, "voice_ref", "male_f5_ref.json")

DIALOGUES_JSON = os.path.join(DATA_DIR, "poe2_dialogues.json")
STRESSED_JSON = os.path.join(DATA_DIR, "poe2_dialogues_stressed.json")
PROGRESS_LOG = os.path.join(BASE_DIR, "precache_progress.log")
ERRORS_LOG = os.path.join(DATA_DIR, "precache_errors.log")


def query_gpu_telemetry() -> tuple[float, float, float] | None:
    """Return (temp_c, util_pct, power_w) or None if nvidia-smi fails."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            return float(parts[0]), float(parts[1]), float(parts[2])
    except Exception:
        pass
    return None


def log_line(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def other_python_using_gpu() -> list[int]:
    """Return PIDs of other python processes currently registered on the GPU."""
    my_pid = os.getpid()
    pids: list[int] = []
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and "python" in parts[1].lower():
                    try:
                        pid = int(parts[0])
                        if pid != my_pid:
                            pids.append(pid)
                    except ValueError:
                        pass
    except Exception:
        pass
    return pids


def wait_for_gpu_free(threshold_util: float = 75.0) -> None:
    """Poll nvidia-smi every 10s while another Python GPU job or >=75% GPU load is active."""
    logged_wait = False
    while True:
        other_pids = other_python_using_gpu()
        telem = query_gpu_telemetry()
        util = telem[1] if telem is not None else 0.0
        if not other_pids and util < threshold_util:
            if logged_wait:
                log_line("GPU is now free; starting CUDA synthesis.")
            return
        if not logged_wait:
            reason = f"other python GPU pid(s)={other_pids}" if other_pids else f"util={util:.0f}%"
            temp_str = f", temp={telem[0]:.1f}C, power={telem[2]:.0f}W" if telem else ""
            log_line(f"Waiting for GPU to become free ({reason}{temp_str})...")
            logged_wait = True
        time.sleep(10.0)


def compute_median_f0(wav: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    rms = librosa.feature.rms(y=wav, frame_length=2048, hop_length=512)[0]
    f0 = librosa.yin(wav, fmin=65, fmax=380, sr=sr, frame_length=2048, hop_length=512)
    thresh = max(0.008, float(np.max(rms)) * 0.20)
    valid = f0[(rms >= thresh) & (f0 >= 65) & (f0 <= 380)]
    if len(valid) == 0:
        return 0.0
    return float(np.median(valid))


def run_smoke_test(wait_gpu: bool) -> None:
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    if wait_gpu:
        wait_for_gpu_free()

    narrator = F5Narrator(ref_json_path=REF_JSON, cache_dir=CACHE_OGG_DIR, device="cuda")
    t_load = time.perf_counter()
    narrator.load()
    print(f"F5-TTS_RUSSIAN + RUAccent loaded in {time.perf_counter() - t_load:.2f}s on {narrator.device}")

    smoke_lines = [
        (
            "f5_preview_1_narrator.wav",
            "Странник, этот мир прогнил до самого основания. Скверна пробуждается вновь, и лишь сталь укажет путь во тьме.",
        ),
        (
            "f5_preview_2_npc.wav",
            "Здравствуй, изгнанник. Присядь у костра — дорога впереди длинна, а ночь в Рэкласте не прощает ошибок.",
        ),
        (
            "f5_preview_3_boss.wav",
            "Ты осмелился переступить порог моей обители? Тогда познай цену своего высокомерия!",
        ),
    ]

    for idx, (fname, txt) in enumerate(smoke_lines):
        out_wav = os.path.join(PREVIEW_DIR, fname)
        t0 = time.perf_counter()
        wav, stressed = narrator.synthesize_line(txt, speed=1.0, cinematic_fx=True, use_cache=False)
        synth_dt = time.perf_counter() - t0
        sf.write(out_wav, wav, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        dur = len(wav) / SAMPLE_RATE
        med_f0 = compute_median_f0(wav, SAMPLE_RATE)
        print(f"  {fname}: dur={dur:.2f}s | synth={synth_dt:.2f}s | med_F0={med_f0:.1f} Hz")
        print(f"    stressed: {stressed!r}")
        assert 2.0 <= dur <= 15.0, f"Unexpected duration {dur:.2f}s"
        assert 80.0 <= med_f0 <= 175.0, f"Unexpected male F0 {med_f0:.1f} Hz"

        if idx == 0:
            # Verify OGG save + zero-GPU lookup latency
            save_ogg_atomic(ogg_cache_path(CACHE_OGG_DIR, __import__("f5_engine").cache_key(txt)), wav, SAMPLE_RATE)
            t_c0 = time.perf_counter()
            hit = lookup_cached_audio(CACHE_OGG_DIR, txt)
            c_ms = (time.perf_counter() - t_c0) * 1000.0
            assert hit is not None and len(hit[0]) > 0
            print(f"    OGG cache save & lookup verified in {c_ms:.2f} ms")

    print("F5_SMOKE_OK")


def ensure_stressed_dialogues() -> list[dict]:
    if not os.path.exists(DIALOGUES_JSON):
        raise FileNotFoundError(f"Missing extracted dialogues JSON: {DIALOGUES_JSON}. Run extract_poe2_dialogues.py first.")

    with open(DIALOGUES_JSON, "r", encoding="utf-8") as f:
        src = json.load(f)
    src_items = src["items"]
    src_total = len(src_items)

    if os.path.exists(STRESSED_JSON):
        try:
            with open(STRESSED_JSON, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("source_total") == src_total and cached.get("items"):
                print(f"Using cached stressed dialogues: {STRESSED_JSON} ({len(cached['items'])} speakable items)")
                return cached["items"]
        except Exception:
            pass

    log_line(f"Pre-stressing {src_total} PoE 2 dialogues on CPU with RUAccent (turbo3.1)...")
    from huggingface_hub import hf_hub_download
    from ruaccent import RUAccent

    vocab_path = hf_hub_download("Misha24-10/F5-TTS_RUSSIAN", "F5TTS_v1_Base/vocab.txt")
    with open(vocab_path, "r", encoding="utf-8") as f:
        allowed_chars = {line.rstrip("\n") for line in f}

    accentizer = RUAccent()
    accentizer.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False)

    stressed_items: list[dict] = []
    skipped = 0
    t0 = time.perf_counter()
    for i, item in enumerate(src_items, 1):
        chunks = accent_and_split(item["text"], accentizer, allowed_chars, max_len=210)
        if not chunks:
            skipped += 1
            continue
        stressed_items.append(
            {
                "hash": item["hash"],
                "text": item["text"],
                "chunks": chunks,
                "id": item["id"],
                "priority": item["priority"],
                "row_index": item["row_index"],
            }
        )
        if i % 1000 == 0 or i == src_total:
            log_line(f"RUAccent: {i}/{src_total} (kept={len(stressed_items)}, skipped={skipped}) in {time.perf_counter()-t0:.1f}s")

    payload = {
        "source_total": src_total,
        "speakable_total": len(stressed_items),
        "skipped": skipped,
        "items": stressed_items,
    }
    tmp = STRESSED_JSON + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, STRESSED_JSON)
    log_line(f"Saved {STRESSED_JSON} ({len(stressed_items)} speakable items)")
    return stressed_items


def load_stressed_or_raw(limit: int, poe2_only: bool) -> tuple[list[dict], bool]:
    """Return (items, already_stressed). If limit > 0 and stressed cache isn't ready yet, return raw items."""
    if os.path.exists(STRESSED_JSON):
        try:
            with open(STRESSED_JSON, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("items"):
                items = cached["items"]
                if poe2_only:
                    items = [x for x in items if x["priority"] == 1]
                return items, True
        except Exception:
            pass

    if limit > 0:
        with open(DIALOGUES_JSON, "r", encoding="utf-8") as f:
            raw_items = json.load(f)["items"]
        if poe2_only:
            raw_items = [x for x in raw_items if x["priority"] == 1]
        return raw_items, False

    items = ensure_stressed_dialogues()
    if poe2_only:
        items = [x for x in items if x["priority"] == 1]
    return items, True


def run_precache(duty_cycle: float, max_temp: int, poe2_only: bool, wait_gpu: bool, limit: int) -> None:
    os.makedirs(CACHE_OGG_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    # If a background pre-stressing process already exists and hasn't finished yet, wait or use raw for --limit
    items, already_stressed = load_stressed_or_raw(limit=limit, poe2_only=poe2_only)

    if wait_gpu:
        wait_for_gpu_free()

    # Re-check stressed JSON in case it finished while we waited for GPU
    if not already_stressed and os.path.exists(STRESSED_JSON):
        items, already_stressed = load_stressed_or_raw(limit=limit, poe2_only=poe2_only)

    import torch

    narrator = F5Narrator(ref_json_path=REF_JSON, cache_dir=CACHE_OGG_DIR, device="cuda")
    narrator.load()
    log_line(
        f"Started pre-cache: items={len(items)}, pre_stressed={already_stressed}, duty_cycle={duty_cycle:.2f}, "
        f"max_temp={max_temp}C, poe2_only={poe2_only}, limit={limit}"
    )

    total = len(items)
    already_cached = 0
    synthesized = 0
    errors = 0
    t_start = time.perf_counter()
    last_telem = query_gpu_telemetry()

    for idx, item in enumerate(items, 1):
        h = item["hash"]
        out_ogg = ogg_cache_path(CACHE_OGG_DIR, h)
        if os.path.exists(out_ogg) and os.path.getsize(out_ogg) > 200:
            already_cached += 1
            continue

        if limit > 0 and synthesized >= limit:
            break

        try:
            t0 = time.perf_counter()
            chunks = item.get("chunks") if already_stressed else None
            wav, _ = narrator.synthesize_line(
                item["text"],
                speed=1.0,
                cinematic_fx=True,
                pre_stressed_chunks=chunks,
                use_cache=False,
            )
            if narrator.device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            synth_dt = time.perf_counter() - t0
            save_ogg_atomic(out_ogg, wav, SAMPLE_RATE)
            synthesized += 1
        except Exception as exc:
            errors += 1
            synth_dt = 0.2
            with open(ERRORS_LOG, "a", encoding="utf-8") as ef:
                ef.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] id={item['id']} hash={h} err={exc}\n")
            continue

        # 50% duty-cycle cooldown + thermal guard
        sleep_dt = synth_dt * (1.0 - duty_cycle) / max(duty_cycle, 0.10)

        if synthesized % 5 == 0:
            telem = query_gpu_telemetry()
            if telem is not None:
                last_telem = telem
                temp_c, util_pct, power_w = telem
                if temp_c >= max_temp + 4:
                    log_line(
                        f"THERMAL PAUSE: GPU temp={temp_c:.1f}C >= {max_temp + 4}C, cooling down to <= {max_temp - 6}C..."
                    )
                    while True:
                        time.sleep(3.0)
                        cur = query_gpu_telemetry()
                        if cur is None or cur[0] <= max_temp - 6:
                            last_telem = cur or last_telem
                            break
                elif temp_c >= max_temp:
                    sleep_dt *= 1.5

        if sleep_dt > 0.01:
            time.sleep(sleep_dt)

        if synthesized % 100 == 0:
            narrator.release_cuda_cache()

        if synthesized % 25 == 0 or idx == total or (limit > 0 and synthesized == limit):
            elapsed = time.perf_counter() - t_start
            rate_lpm = (synthesized / max(elapsed, 0.1)) * 60.0
            remaining_target = (limit - synthesized) if limit > 0 else (total - idx)
            eta_min = remaining_target / max(rate_lpm, 0.01)
            pct = (idx / max(total, 1)) * 100.0
            telem_str = (
                f"GPU {last_telem[0]:.0f}C / {last_telem[1]:.0f}% / {last_telem[2]:.0f}W"
                if last_telem is not None
                else "GPU n/a"
            )
            log_line(
                f"Progress {idx}/{total} ({pct:.1f}%) | p{item['priority']} | new={synthesized} cached={already_cached} err={errors} | "
                f"{rate_lpm:.1f} lines/min | ETA={eta_min/60:.1f}h | {telem_str}"
            )

    log_line(
        f"Finished pre-cache run: synthesized={synthesized}, already_cached={already_cached}, errors={errors}, "
        f"elapsed={(time.perf_counter()-t_start)/60:.1f}m"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-cache PoE 2 Russian dialogues with F5-TTS_RUSSIAN (50% GPU throttle).")
    parser.add_argument("--smoke-only", action="store_true", help="Run 3-line F5-TTS preview smoke test and exit")
    parser.add_argument("--duty-cycle", type=float, default=0.50, help="Target GPU duty cycle (0.50 = 50%% active, 50%% sleep)")
    parser.add_argument("--max-temp", type=int, default=68, help="GPU temperature soft limit in Celsius")
    parser.add_argument("--poe2-only", action="store_true", help="Synthesize only PoE 2 priority=1 lines")
    parser.add_argument("--wait-gpu", dest="wait_gpu", action="store_true", default=True, help="Wait if another job uses >=75%% GPU")
    parser.add_argument("--no-wait-gpu", dest="wait_gpu", action="store_false", help="Do not wait for GPU utilization to drop")
    parser.add_argument("--limit", type=int, default=0, help="Max new lines to synthesize in this run (0 = all)")
    args = parser.parse_args()

    if args.smoke_only:
        run_smoke_test(wait_gpu=args.wait_gpu)
    else:
        run_precache(
            duty_cycle=args.duty_cycle,
            max_temp=args.max_temp,
            poe2_only=args.poe2_only,
            wait_gpu=args.wait_gpu,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
