import os
import re
import time
from dataclasses import dataclass
from typing import Iterator

# Standard PoE / PoE 2 Client.txt log format:
# 2026/12/12 17:31:52 136925640 bdfe0bdf [INFO Client 8664] : Speaker: Text
LOG_LINE_RE = re.compile(
    r"^(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})\s+\d+\s+[0-9a-fA-F]+\s+\[INFO Client\s+\d+\]\s+(.*)$"
)

TS_START_RE = re.compile(r"^\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2} ")
SPEAKER_MSG_RE = re.compile(r"^([А-ЯЁA-Z][^:\[\]<>@#$%&/\\]{1,45}):\s+(.+)$")
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")

# Engine / technical log noise that must never be spoken
ENGINE_NOISE_PATTERNS = (
    "Async connecting",
    "Connected to ",
    "Closing game",
    "Generating level",
    "Got Instance Details",
    "Preload",
    "Steam stat",
    "Failed to",
    "Unable to",
    "http://",
    "https://",
    ".dll",
    ".exe",
    ".fxgraph",
)
ENGINE_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")

# PoE / PoE 2 system & area messages (Russian & English)
SYSTEM_MSG_PATTERNS = (
    "Вы вошли в",
    "You have entered",
    "присоединился",
    "покинул",
    "совершил самоубийство",
    "был убит",
    "has been slain",
    "Вы умерли",
    "Осталось монстров",
    "monsters remain",
    "Вы получили",
    "достиг",
    "подключился",
    "отключился",
    "в сети",
    "не в сети",
    "АФК",
    "AFK",
    "Не беспокоить",
    "DND",
    "is now the first",
    "joined the area",
    "left the area",
    "Trade accepted",
    "Торговля",
)


@dataclass
class DialogueEvent:
    timestamp: str
    speaker: str
    text: str
    raw_line: str


def clean_poe_markup(text: str) -> str:
    """Strip PoE inline markup tags (<...>, {...}) while keeping inner readable text where appropriate."""
    # Tags like <white>{Text} or {Text} -> keep inner text; standalone <tag> -> space
    s = re.sub(r"<<[^<>]*>>", " ", text)  # PoE 2 flags like <<set:M>><<set:MS>>
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class DialogueFilter:
    """Stateless parser + short-window deduplicator for PoE 2 Client.txt dialogue lines."""

    def __init__(self, require_cyrillic: bool = True, dedup_window_sec: float = 2.5):
        self.require_cyrillic = require_cyrillic
        self.dedup_window_sec = dedup_window_sec
        self._recent: dict[str, float] = {}

    def _is_duplicate(self, key: str, now: float) -> bool:
        # Prune stale keys periodically
        if len(self._recent) > 64:
            cutoff = now - self.dedup_window_sec
            self._recent = {k: ts for k, ts in self._recent.items() if ts >= cutoff}

        prev = self._recent.get(key)
        if prev is not None and (now - prev) < self.dedup_window_sec:
            return True
        self._recent[key] = now
        return False

    def parse_line(self, raw_line: str, now: float | None = None) -> DialogueEvent | None:
        line = raw_line.strip()
        if not line:
            return None

        m = LOG_LINE_RE.match(line)
        if not m:
            return None

        timestamp, payload = m.group(1), m.group(2).strip()
        if not payload:
            return None

        # Reject chat channels (#Global, $Trade, %Party, &Guild, @Whispers), engine tags [...], or guild-tagged players <...>
        if payload[0] in "#$%&@[<":
            return None

        # Optional leading ': ' used by PoE for system/NPC/local messages
        if payload.startswith(":"):
            payload = payload[1:].lstrip()
            if not payload or payload[0] in "#$%&@[<":
                return None

        # Reject engine/technical log lines
        for pat in ENGINE_NOISE_PATTERNS:
            if pat in payload:
                return None
        if ENGINE_HEX_RE.search(payload) or "=" in payload:
            return None

        # Reject PoE system messages
        for pat in SYSTEM_MSG_PATTERNS:
            if pat in payload:
                return None

        sm = SPEAKER_MSG_RE.match(payload)
        if not sm:
            return None

        speaker = clean_poe_markup(sm.group(1))
        dialogue = clean_poe_markup(sm.group(2))
        if not speaker or not dialogue:
            return None

        if self.require_cyrillic and not CYRILLIC_RE.search(dialogue):
            return None

        cur_time = time.monotonic() if now is None else now
        dedup_key = f"{speaker}\n{dialogue}"
        if self._is_duplicate(dedup_key, cur_time):
            return None

        return DialogueEvent(
            timestamp=timestamp,
            speaker=speaker,
            text=dialogue,
            raw_line=line,
        )


class ClientLogTailer:
    """Resilient real-time tailer for PoE 2 Client.txt handling missing files and log truncation."""

    def __init__(self, file_path: str, poll_interval: float = 0.08):
        self.file_path = file_path
        self.poll_interval = poll_interval
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def follow(self, from_beginning: bool = False) -> Iterator[str]:
        fh = None
        last_size = 0
        partial = ""
        pending: str | None = None
        initialized = False

        try:
            while not self._stop:
                if not os.path.exists(self.file_path):
                    if fh is not None:
                        fh.close()
                        fh = None
                    initialized = False
                    partial = ""
                    time.sleep(self.poll_interval)
                    continue

                try:
                    cur_size = os.path.getsize(self.file_path)
                except OSError:
                    time.sleep(self.poll_interval)
                    continue

                if fh is None:
                    try:
                        fh = open(self.file_path, "r", encoding="utf-8", errors="replace")
                        if not from_beginning and not initialized:
                            fh.seek(0, os.SEEK_END)
                            last_size = fh.tell()
                        else:
                            last_size = 0
                        initialized = True
                    except OSError:
                        fh = None
                        time.sleep(self.poll_interval)
                        continue

                # Handle log truncation/rotation when PoE 2 restarts and shrinks Client.txt
                if cur_size < last_size:
                    fh.close()
                    try:
                        fh = open(self.file_path, "r", encoding="utf-8", errors="replace")
                        last_size = 0
                        partial = ""
                    except OSError:
                        fh = None
                        time.sleep(self.poll_interval)
                        continue

                chunk = fh.read()
                if chunk:
                    last_size = fh.tell()
                    buf = partial + chunk
                    lines = buf.splitlines(keepends=True)
                    partial = ""
                    for item in lines:
                        if item.endswith("\n") or item.endswith("\r"):
                            text_line = item.rstrip("\r\n")
                            # Client.txt hard-wraps long lines: glue continuation lines
                            # (those without a timestamp) back to the previous record.
                            if TS_START_RE.match(text_line):
                                if pending is not None:
                                    yield pending
                                pending = text_line
                            elif pending is not None:
                                pending += text_line
                        else:
                            partial = item
                else:
                    if pending is not None:
                        yield pending
                        pending = None
                    time.sleep(self.poll_interval)
        finally:
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
