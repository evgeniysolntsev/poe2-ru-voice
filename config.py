import json
import os
import re
import shutil
from dataclasses import asdict, dataclass

import psutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_JSON_PATH = os.path.join(BASE_DIR, "config.json")

DEFAULT_CLIENT_TXT = r"C:\Program Files (x86)\Steam\steamapps\common\Path of Exile 2\logs\Client.txt"
DEFAULT_POE2_INI = os.path.join(
    os.path.expanduser("~"),
    "Documents",
    "My Games",
    "Path of Exile 2",
    "poe2_production_Config.ini",
)
DEFAULT_VOICE_REF = os.path.join(BASE_DIR, "voice_ref", "male_f5_ref.wav")
DEFAULT_F5_REF_JSON = os.path.join(BASE_DIR, "voice_ref", "male_f5_ref.json")
DEFAULT_CACHE_OGG_DIR = os.path.join(BASE_DIR, "cache_ogg")
DEFAULT_MISSING_LOG = os.path.join(BASE_DIR, "data", "missing_lines.txt")


@dataclass
class AppConfig:
    client_txt_path: str = DEFAULT_CLIENT_TXT
    poe2_config_path: str = DEFAULT_POE2_INI
    voice_ref_path: str = DEFAULT_VOICE_REF
    f5_ref_json: str = DEFAULT_F5_REF_JSON
    cache_ogg_dir: str = DEFAULT_CACHE_OGG_DIR
    missing_log_path: str = DEFAULT_MISSING_LOG
    cache_only_mode: bool = True
    volume: float = 0.90
    speed: float = 1.0
    temperature: float = 0.55
    speak_npc_name: bool = False
    cinematic_fx: bool = True
    interrupt_on_new_line: bool = False
    require_cyrillic: bool = True
    cache_enabled: bool = True
    max_queue_size: int = 6
    device: str = "cuda"


def load_config(path: str = CONFIG_JSON_PATH) -> AppConfig:
    cfg = AppConfig()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for key, val in data.items():
                    if hasattr(cfg, key):
                        setattr(cfg, key, val)
        except Exception:
            pass
    return cfg


def save_config(cfg: AppConfig, path: str = CONFIG_JSON_PATH) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def read_poe2_dialogue_to_chat_setting(ini_path: str) -> bool | None:
    """Return True/False for output_all_dialogue_to_chat in poe2_production_Config.ini, or None if missing."""
    if not ini_path or not os.path.exists(ini_path):
        return None
    try:
        with open(ini_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = re.match(r"^\s*output_all_dialogue_to_chat\s*=\s*(\S+)", line, re.IGNORECASE)
                if m:
                    return m.group(1).strip().lower() == "true"
    except Exception:
        return None
    return None


def enable_poe2_dialogue_to_chat(ini_path: str) -> bool:
    """Safely enable output_all_dialogue_to_chat=true in poe2_production_Config.ini with a .bak backup."""
    if not ini_path or not os.path.exists(ini_path):
        raise FileNotFoundError(f"PoE 2 config file not found: {ini_path}")

    bak_path = ini_path + ".bak"
    if not os.path.exists(bak_path):
        shutil.copy2(ini_path, bak_path)

    with open(ini_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    replaced = False
    new_lines: list[str] = []
    in_ui = False
    ui_insert_idx: int | None = None

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if in_ui and not replaced and ui_insert_idx is None:
                ui_insert_idx = len(new_lines)
            in_ui = stripped.upper() == "[UI]"
            new_lines.append(line)
            continue

        if re.match(r"^\s*output_all_dialogue_to_chat\s*=", line, re.IGNORECASE):
            new_lines.append("output_all_dialogue_to_chat=true\n")
            replaced = True
        else:
            new_lines.append(line)

    if not replaced:
        if ui_insert_idx is not None:
            new_lines.insert(ui_insert_idx, "output_all_dialogue_to_chat=true\n")
        elif in_ui:
            new_lines.append("output_all_dialogue_to_chat=true\n")
        else:
            new_lines.append("\n[UI]\noutput_all_dialogue_to_chat=true\n")

    tmp_path = ini_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    os.replace(tmp_path, ini_path)
    return True


def is_poe2_running() -> bool:
    target_names = {"pathofexilesteam.exe", "pathofexile.exe", "pathofexile_x64.exe", "pathofexile2.exe"}
    try:
        for proc in psutil.process_iter(["name"]):
            name = (proc.info.get("name") or "").lower()
            if name in target_names:
                return True
    except Exception:
        pass
    return False
