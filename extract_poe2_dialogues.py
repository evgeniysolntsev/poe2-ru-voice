import hashlib
import json
import os
import re
import struct

import ooz

POE2_BUNDLES_DIR = r"C:\Program Files (x86)\Steam\steamapps\common\Path of Exile 2\Bundles2"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_JSON = os.path.join(DATA_DIR, "poe2_dialogues.json")

TARGET_FILE = "data/balance/russian/npctextaudio.datc64"
MURMUR_SEED = 0x1337B33F

CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
GENDER_BRANCH_RE = re.compile(r"<if:MS>\{([^{}]*)\}<elif:FS>\{([^{}]*)\}")


def murmur64a(key: bytes, seed: int = MURMUR_SEED) -> int:
    m = 0xC6A4A7935BD1E995
    r = 47
    mask = 0xFFFFFFFFFFFFFFFF
    length = len(key)
    h = (seed ^ ((length * m) & mask)) & mask
    nblocks = length // 8
    for i in range(nblocks):
        (k,) = struct.unpack_from("<Q", key, i * 8)
        k = (k * m) & mask
        k ^= k >> r
        k = (k * m) & mask
        h ^= k
        h = (h * m) & mask
    rem = key[nblocks * 8 :]
    for idx in range(len(rem) - 1, -1, -1):
        h ^= rem[idx] << (8 * idx)
    if rem:
        h = (h * m) & mask
    h ^= h >> r
    h = (h * m) & mask
    h ^= h >> r
    return h


def read_bundle_full(path: str) -> bytes:
    with open(path, "rb") as f:
        _uncomp_sz, _total_pay, _head_pay = struct.unpack("<3I", f.read(12))
        _enc, _unk10, uncomp2, _pay2, blk_cnt, gran = struct.unpack("<2I2Q2I", f.read(32))
        f.read(16)
        blk_sizes = struct.unpack(f"<{blk_cnt}I", f.read(4 * blk_cnt))
        chunks: list[bytes] = []
        rem = uncomp2
        for bsz in blk_sizes:
            out_sz = min(gran, rem)
            chunks.append(ooz.decompress(f.read(bsz), out_sz))
            rem -= out_sz
        return b"".join(chunks)


def read_bundle_slice(bundle_rel: str, foff: int, fsz: int) -> bytes:
    bp = os.path.join(POE2_BUNDLES_DIR, bundle_rel.replace("/", os.sep) + ".bundle.bin")
    with open(bp, "rb") as f:
        struct.unpack("<3I", f.read(12))
        _enc, _unk10, uncomp2, _pay2, blk_cnt, gran = struct.unpack("<2I2Q2I", f.read(32))
        f.read(16)
        blk_sizes = struct.unpack(f"<{blk_cnt}I", f.read(4 * blk_cnt))
        data_start = f.tell()
        first_blk = foff // gran
        last_blk = (foff + fsz - 1) // gran
        f.seek(data_start + sum(blk_sizes[:first_blk]))
        out = bytearray()
        for bi in range(first_blk, last_blk + 1):
            out.extend(ooz.decompress(f.read(blk_sizes[bi]), min(gran, uncomp2 - bi * gran)))
        rel = foff - first_blk * gran
        return bytes(out[rel : rel + fsz])


def locate_file_in_index(target_rel_path: str) -> tuple[str, int, int]:
    index_path = os.path.join(POE2_BUNDLES_DIR, "_.index.bin")
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"PoE 2 index not found: {index_path}")

    data = read_bundle_full(index_path)
    off = 0
    (bcnt,) = struct.unpack_from("<I", data, off)
    off += 4
    bundles: list[str] = []
    for _ in range(bcnt):
        (nlen,) = struct.unpack_from("<I", data, off)
        off += 4
        name = data[off : off + nlen].decode("utf-8")
        off += nlen
        off += 4  # uncompressed bundle size
        bundles.append(name)

    (fcnt,) = struct.unpack_from("<I", data, off)
    off += 4
    target_hash = murmur64a(target_rel_path.lower().encode("utf-8"))
    for i in range(fcnt):
        h, bidx, foff, fsz = struct.unpack_from("<QIII", data, off + i * 20)
        if h == target_hash:
            return bundles[bidx], foff, fsz

    raise FileNotFoundError(f"{target_rel_path} not found in _.index.bin")


def normalize_for_cache(text: str) -> str:
    s = re.sub(r"<[^>]+>", " ", text)
    s = re.sub(r"\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def cache_key(text: str) -> str:
    return hashlib.sha1(normalize_for_cache(text).encode("utf-8")).hexdigest()


def clean_dialogue_text(text: str) -> str:
    s = re.sub(r"<[^>]+>", " ", text)
    s = re.sub(r"\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def expand_gender_variants(raw_text: str) -> list[str]:
    if "<if:MS>" in raw_text and "<elif:FS>" in raw_text:
        male_text = GENDER_BRANCH_RE.sub(r"\1", raw_text)
        female_text = GENDER_BRANCH_RE.sub(r"\2", raw_text)
        variants = [clean_dialogue_text(male_text), clean_dialogue_text(female_text)]
    else:
        variants = [clean_dialogue_text(raw_text)]

    out: list[str] = []
    seen: set[str] = set()
    for v in variants:
        if v and CYRILLIC_RE.search(v):
            k = v.lower()
            if k not in seen:
                seen.add(k)
                out.append(v)
    return out


def read_utf16(var_data: bytes, off: int) -> str:
    if off < 8 or off >= len(var_data) - 2 or off % 2 != 0:
        return ""
    end = var_data.find(b"\x00\x00", off)
    while end != -1 and (end - off) % 2 != 0:
        end = var_data.find(b"\x00\x00", end + 1)
    if end == -1:
        return ""
    return var_data[off:end].decode("utf-16le", errors="replace")


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    bundle_rel, foff, fsz = locate_file_in_index(TARGET_FILE)
    print(f"Located {TARGET_FILE} -> {bundle_rel} (off={foff}, sz={fsz})")

    raw = read_bundle_slice(bundle_rel, foff, fsz)
    (row_cnt,) = struct.unpack_from("<I", raw, 0)
    magic_pos = raw.find(b"\xbb" * 8)
    if magic_pos < 4 or row_cnt <= 0:
        raise RuntimeError(f"Invalid datc64 layout: row_cnt={row_cnt}, magic_pos={magic_pos}")
    row_size = (magic_pos - 4) // row_cnt
    var_data = raw[magic_pos:]
    print(f"Parsed npctextaudio.datc64: rows={row_cnt}, row_size={row_size}")

    entries_by_hash: dict[str, dict] = {}
    for r in range(row_cnt):
        base = 4 + r * row_size
        row_id = read_utf16(var_data, struct.unpack_from("<Q", raw, base + 0)[0]).strip()
        audio_path = read_utf16(var_data, struct.unpack_from("<Q", raw, base + 16)[0]).strip()
        ru_raw = read_utf16(var_data, struct.unpack_from("<Q", raw, base + 24)[0]).strip()
        if not ru_raw or not CYRILLIC_RE.search(ru_raw):
            continue

        priority = 1 if (r >= 5832 or "4.0/" in audio_path) else 2
        variants = expand_gender_variants(ru_raw)
        for v_idx, text in enumerate(variants):
            h = cache_key(text)
            prev = entries_by_hash.get(h)
            if prev is None or priority < prev["priority"]:
                entries_by_hash[h] = {
                    "hash": h,
                    "text": text,
                    "id": f"{row_id}#f" if v_idx == 1 else row_id,
                    "priority": priority,
                    "row_index": r,
                }

    items = sorted(entries_by_hash.values(), key=lambda x: (x["priority"], x["row_index"]))
    poe2_cnt = sum(1 for x in items if x["priority"] == 1)
    legacy_cnt = sum(1 for x in items if x["priority"] == 2)
    avg_chars = sum(len(x["text"]) for x in items) / max(1, len(items))

    payload = {
        "source": TARGET_FILE,
        "total_unique": len(items),
        "poe2_count": poe2_cnt,
        "legacy_count": legacy_cnt,
        "avg_chars": round(avg_chars, 2),
        "items": items,
    }
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, OUT_JSON)

    print(
        f"Saved {OUT_JSON}: total_unique={len(items)} "
        f"(PoE 2 priority=1: {poe2_cnt}, legacy priority=2: {legacy_cnt}, avg_chars={avg_chars:.1f})"
    )
    print("Sample PoE 2 entries:")
    for item in [x for x in items if x["priority"] == 1][:5]:
        print(f"  [{item['row_index']}] {item['id']}: {item['text'][:90]!r}")


if __name__ == "__main__":
    main()
