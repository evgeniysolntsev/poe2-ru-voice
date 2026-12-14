import argparse
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from audio_player import AudioPlayer, time_stretch_wsola
from config import (
    AppConfig,
    enable_poe2_dialogue_to_chat,
    is_poe2_running,
    load_config,
    read_poe2_dialogue_to_chat_setting,
    save_config,
)
from f5_engine import F5Narrator, count_cached_audio, lookup_cached_audio
from hotkeys import GlobalHotkeys
from log_parser import ClientLogTailer, DialogueEvent, DialogueFilter


class VoiceoverController:
    """Orchestrates Client.txt tailing, Zero-GPU OGG cache lookup, optional F5-TTS_RUSSIAN live synthesis, and playback."""

    def __init__(self, cfg: AppConfig, ui_callback=None):
        self.cfg = cfg
        self.ui_callback = ui_callback or (lambda kind, payload: None)

        self.player = AudioPlayer(volume=cfg.volume)
        self.narrator = F5Narrator(
            ref_json_path=cfg.f5_ref_json,
            cache_dir=cfg.cache_ogg_dir,
            device=cfg.device,
        )
        self.dialogue_filter = DialogueFilter(require_cyrillic=cfg.require_cyrillic)

        self.dialogue_queue: queue.Queue[DialogueEvent] = queue.Queue(maxsize=max(1, cfg.max_queue_size))
        self.audio_queue: queue.Queue[tuple[int, DialogueEvent, object, bool, bool, str] | None] = queue.Queue(maxsize=16)

        self._stop_event = threading.Event()
        self._cancel_synth = threading.Event()
        self._tailer: ClientLogTailer | None = None
        self._threads: list[threading.Thread] = []
        self._hotkeys: GlobalHotkeys | None = None
        self._running = False
        self._model_loading = False
        self._seq_counter = 0
        self._seq_lock = threading.Lock()
        self._active_seq = 0
        self._missing_seen: set[str] = set()

    def _emit(self, kind: str, payload) -> None:
        try:
            self.ui_callback(kind, payload)
        except Exception:
            pass

    def refresh_cache_badge(self) -> None:
        if self.cfg.cache_only_mode:
            cnt = count_cached_audio(self.cfg.cache_ogg_dir)
            self._emit("model_status", (f"Кэш: {cnt} фраз • 0% GPU", "#63c76a"))

    def set_cache_only_mode(self, enabled: bool) -> None:
        self.cfg.cache_only_mode = bool(enabled)
        if enabled:
            self.refresh_cache_badge()
            self._emit("log_info", "Режим «Только кэш» включён: 0% GPU/VRAM.")
        else:
            if not self.narrator.is_loaded and not self._model_loading:
                self.load_model_async()
            elif self.narrator.is_loaded:
                dev_label = "CUDA" if self.narrator.device == "cuda" else "CPU"
                self._emit("model_status", (f"F5-TTS готова ({dev_label})", "#63c76a"))

    def load_model_async(self) -> None:
        if self._model_loading or self.narrator.is_loaded:
            return
        self._model_loading = True

        def _worker():
            self._emit("model_status", ("Загрузка F5-TTS_RUSSIAN...", "#e6b84c"))
            try:
                self.narrator.load()
                dev_label = "CUDA (RTX 3080)" if self.narrator.device == "cuda" else "CPU"
                self._emit("model_status", (f"F5-TTS готова ({dev_label})", "#63c76a"))
                self._emit("log_info", f"F5-TTS_RUSSIAN + RUAccent загружены ({dev_label})")
            except Exception as exc:
                self._emit("model_status", (f"Ошибка F5-TTS: {exc}", "#e05a5a"))
                self._emit("log_info", f"Ошибка загрузки F5-TTS_RUSSIAN: {exc}")
            finally:
                self._model_loading = False

        threading.Thread(target=_worker, name="ModelLoader", daemon=True).start()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._cancel_synth.clear()

        if self.cfg.cache_only_mode:
            self.refresh_cache_badge()
        elif not self.narrator.is_loaded:
            self.load_model_async()

        self._tailer = ClientLogTailer(self.cfg.client_txt_path, poll_interval=0.08)
        t_tail = threading.Thread(target=self._tail_worker, name="ClientLogTailer", daemon=True)
        t_synth = threading.Thread(target=self._synth_worker, name="SynthWorker", daemon=True)
        t_play = threading.Thread(target=self._play_worker, name="PlayWorker", daemon=True)
        self._threads = [t_tail, t_synth, t_play]
        for t in self._threads:
            t.start()

        self._hotkeys = GlobalHotkeys(
            on_skip=self.skip_all,
            on_pause=self.toggle_pause,
            on_mute=self.toggle_mute,
            logger=lambda msg: self._emit("log_info", msg),
        )
        self._hotkeys.start()
        self._emit("watch_status", ("Слушаю Client.txt", "#63c76a"))

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._stop_event.set()
        self._cancel_synth.set()
        self.player.stop_current()

        if self._tailer is not None:
            self._tailer.stop()
        if self._hotkeys is not None:
            self._hotkeys.stop()

        self._clear_queue(self.dialogue_queue)
        self._clear_queue(self.audio_queue)
        try:
            self.audio_queue.put_nowait(None)
        except queue.Full:
            pass

        for t in self._threads:
            t.join(timeout=1.5)
        self._threads.clear()
        self._emit("watch_status", ("Остановлен", "#a89f91"))

    @staticmethod
    def _clear_queue(q: queue.Queue) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def skip_all(self) -> None:
        with self._seq_lock:
            self._active_seq += 1
        self._cancel_synth.set()
        self.player.stop_current()
        self._clear_queue(self.dialogue_queue)
        self._clear_queue(self.audio_queue)
        self._emit("log_info", "[F9] Очередь озвучки очищена / пропуск")

    def toggle_pause(self) -> bool:
        paused = self.player.toggle_pause()
        self._emit("pause_state", paused)
        self._emit("log_info", "[F10] Пауза" if paused else "[F10] Возобновлено")
        return paused

    def toggle_mute(self) -> bool:
        muted = self.player.toggle_mute()
        self._emit("mute_state", muted)
        self._emit("log_info", "[F11] Звук выключен" if muted else "[F11] Звук включён")
        return muted

    def enqueue_test_line(self, speaker: str, text: str) -> None:
        ev = DialogueEvent(
            timestamp=time.strftime("%Y/%m/%d %H:%M:%S"),
            speaker=speaker.strip() or "Рассказчик",
            text=text.strip(),
            raw_line="TEST",
        )
        self._enqueue_event(ev)

    def _enqueue_event(self, ev: DialogueEvent) -> None:
        if self.cfg.interrupt_on_new_line:
            with self._seq_lock:
                self._active_seq += 1
            self._cancel_synth.set()
            self.player.stop_current()
            self._clear_queue(self.dialogue_queue)
            self._clear_queue(self.audio_queue)

        while self.dialogue_queue.full():
            try:
                self.dialogue_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.dialogue_queue.put_nowait(ev)
        except queue.Full:
            pass

    def _record_missing_line(self, ev: DialogueEvent) -> None:
        norm = ev.text.strip()
        if not norm or norm in self._missing_seen:
            return
        self._missing_seen.add(norm)
        try:
            os.makedirs(os.path.dirname(self.cfg.missing_log_path), exist_ok=True)
            with open(self.cfg.missing_log_path, "a", encoding="utf-8") as f:
                f.write(f"[{ev.timestamp}] {ev.speaker}: {norm}\n")
        except OSError:
            pass

    def _tail_worker(self) -> None:
        if self._tailer is None:
            return
        for line in self._tailer.follow(from_beginning=False):
            if self._stop_event.is_set():
                break
            self.dialogue_filter.require_cyrillic = self.cfg.require_cyrillic
            ev = self.dialogue_filter.parse_line(line)
            if ev is not None:
                self._enqueue_event(ev)

    def _synth_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                ev = self.dialogue_queue.get(timeout=0.25)
            except queue.Empty:
                if not self.cfg.cache_only_mode and self.narrator.is_loaded:
                    self.narrator.release_cuda_cache()
                continue

            self._cancel_synth.clear()
            with self._seq_lock:
                self._seq_counter += 1
                seq_id = self._seq_counter
                self._active_seq = max(self._active_seq, seq_id)

            speak_text = f"{ev.speaker}. {ev.text}" if self.cfg.speak_npc_name else ev.text
            t0 = time.perf_counter()

            # 1) Always check pre-cached OGG audio first (Zero-GPU, ~1-2 ms)
            if self.cfg.cache_enabled or self.cfg.cache_only_mode:
                hit = lookup_cached_audio(self.cfg.cache_ogg_dir, speak_text)
                if hit is None and self.cfg.speak_npc_name:
                    hit = lookup_cached_audio(self.cfg.cache_ogg_dir, ev.text)
                if hit is not None:
                    wav_f32, _ = hit
                    spd = float(self.cfg.speed)
                    if abs(spd - 1.0) >= 0.01:
                        wav_f32 = time_stretch_wsola(wav_f32, spd)
                    ms = (time.perf_counter() - t0) * 1000.0
                    spd_tag = f" • {spd:.2g}x" if abs(spd - 1.0) >= 0.01 else ""
                    self.audio_queue.put((seq_id, ev, wav_f32, True, True, f"КЭШ 0% GPU{spd_tag} • {ms:.1f}мс"))
                    continue

            # 2) In Cache-Only Mode, never load/run GPU model
            if self.cfg.cache_only_mode:
                self._record_missing_line(ev)
                self._emit("dialogue", (ev, "нет в кэше"))
                continue

            # 3) Live F5-TTS_RUSSIAN synthesis
            if not self.narrator.is_loaded:
                self._emit("dialogue", (ev, "ожидание F5-TTS"))
                if not self._model_loading:
                    self.load_model_async()
                while not self._stop_event.is_set() and not self.narrator.is_loaded:
                    if self.cfg.cache_only_mode:
                        break
                    time.sleep(0.2)
                if self._stop_event.is_set() or self.cfg.cache_only_mode:
                    continue

            self._emit("dialogue", (ev, "синтез F5..."))
            try:
                for idx, total, chunk_wav, from_cache in self.narrator.synthesize_chunks(
                    speak_text,
                    speed=1.0,
                    cinematic_fx=self.cfg.cinematic_fx,
                    use_cache=self.cfg.cache_enabled,
                    cancel_event=self._cancel_synth,
                ):
                    if self._stop_event.is_set() or self._cancel_synth.is_set():
                        break
                    spd = float(self.cfg.speed)
                    if abs(spd - 1.0) >= 0.01:
                        chunk_wav = time_stretch_wsola(chunk_wav, spd)
                    dt = time.perf_counter() - t0
                    spd_tag = f" {spd:.2g}x" if abs(spd - 1.0) >= 0.01 else ""
                    status = f"КЭШ{spd_tag}" if from_cache else f"F5{spd_tag} {dt:.2f}с"
                    self.audio_queue.put((seq_id, ev, chunk_wav, idx == 0, idx + 1 >= total, status))
            except Exception as exc:
                self._emit("dialogue", (ev, f"ошибка: {exc}"))

    def _play_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self.audio_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is None:
                break

            seq_id, ev, chunk_wav, is_first, is_last, status = item
            with self._seq_lock:
                active = self._active_seq
            if seq_id < active:
                continue

            if is_first:
                self._emit("dialogue", (ev, f"озвучка ({status})"))

            gen = self.player.current_generation()
            ok = self.player.play_chunk(chunk_wav, cancel_event=self._stop_event, generation=gen)
            if ok and is_last:
                self._emit("dialogue", (ev, f"готово ({status})"))


class Poe2VoiceoverApp:
    """Dark PoE-themed Tkinter UI for real-time PoE 2 Russian voiceover (Zero-GPU Cache Mode + F5-TTS_RUSSIAN)."""

    BG = "#141210"
    PANEL = "#1f1b17"
    BORDER = "#3a3126"
    GOLD = "#c8a258"
    TEXT = "#e8dfd1"
    MUTED = "#a89f91"

    def __init__(self, root: tk.Tk, cfg: AppConfig):
        self.root = root
        self.cfg = cfg
        self.ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.controller = VoiceoverController(cfg, ui_callback=lambda k, p: self.ui_queue.put((k, p)))
        self._row_map: dict[tuple[str, str, str], int] = {}

        self._setup_window()
        self._build_ui()
        self._refresh_poe2_status()

        self.root.after(100, self._poll_ui_queue)
        self.root.after(4000, self._periodic_status_check)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.controller.start()

    def _setup_window(self) -> None:
        self.root.title("Path of Exile 2 — Русская озвучка (F5-TTS_RUSSIAN / Кэш 0% GPU)")
        self.root.geometry("900x710")
        self.root.minsize(780, 580)
        self.root.configure(bg=self.BG)

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

    def _build_ui(self) -> None:
        outer = tk.Frame(self.root, bg=self.BG, padx=14, pady=12)
        outer.pack(fill=tk.BOTH, expand=True)

        header = tk.Frame(outer, bg=self.BG)
        header.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            header,
            text="PATH OF EXILE 2 — РУССКАЯ ОЗВУЧКА (F5-TTS)",
            bg=self.BG,
            fg=self.GOLD,
            font=("Segoe UI", 13, "bold"),
        ).pack(side=tk.LEFT)

        badges = tk.Frame(header, bg=self.BG)
        badges.pack(side=tk.RIGHT)

        self.lbl_poe2 = self._make_badge(badges, "PoE 2: проверка...", self.MUTED)
        self.lbl_watch = self._make_badge(badges, "Лог: запуск...", self.MUTED)
        self.lbl_model = self._make_badge(badges, "Кэш: 0 фраз • 0% GPU", "#63c76a")

        self.banner = tk.Frame(outer, bg="#2c1d13", highlightbackground="#8c5828", highlightthickness=1, padx=10, pady=8)
        self.lbl_banner = tk.Label(
            self.banner,
            text=(
                "В настройках PoE 2 отключён «Выводить диалоги в чат» (output_all_dialogue_to_chat=false).\n"
                "Включите его (кнопкой справа или в Настройки → Интерфейс → Чат) и снизьте громкость диалогов в игре до 0–15%."
            ),
            bg="#2c1d13",
            fg="#f2d6a2",
            justify=tk.LEFT,
            font=("Segoe UI", 9),
        )
        self.lbl_banner.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.btn_enable_ini = tk.Button(
            self.banner,
            text="Включить вывод диалогов в PoE 2",
            command=self._on_enable_poe2_dialogue,
            bg="#8c5828",
            fg="#ffffff",
            activebackground="#a86b32",
            relief=tk.FLAT,
            padx=10,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.btn_enable_ini.pack(side=tk.RIGHT, padx=(10, 0))

        self.ctrl_panel = tk.Frame(outer, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1, padx=12, pady=10)
        self.ctrl_panel.pack(fill=tk.X, pady=(0, 8))
        ctrl_panel = self.ctrl_panel

        btn_row = tk.Frame(ctrl_panel, bg=self.PANEL)
        btn_row.pack(fill=tk.X)

        self.btn_toggle_run = self._make_button(btn_row, "Стоп", self._on_toggle_run, bg="#5a2c2c")
        self.btn_toggle_run.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_pause = self._make_button(btn_row, "Пауза (F10)", self._on_pause)
        self.btn_pause.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_skip = self._make_button(btn_row, "Пропустить (F9)", self._on_skip)
        self.btn_skip.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_mute = self._make_button(btn_row, "Без звука (F11)", self._on_mute)
        self.btn_mute.pack(side=tk.LEFT, padx=(0, 6))

        tk.Label(
            btn_row,
            text="0% риска бана: читает только Client.txt",
            bg=self.PANEL,
            fg=self.MUTED,
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT)

        settings_row = tk.Frame(ctrl_panel, bg=self.PANEL)
        settings_row.pack(fill=tk.X, pady=(10, 4))

        self.var_volume = tk.DoubleVar(value=self.cfg.volume)
        self.var_speed = tk.DoubleVar(value=self.cfg.speed)
        self.var_cache_only = tk.BooleanVar(value=self.cfg.cache_only_mode)
        self.var_speak_name = tk.BooleanVar(value=self.cfg.speak_npc_name)
        self.var_interrupt = tk.BooleanVar(value=self.cfg.interrupt_on_new_line)
        self.var_fx = tk.BooleanVar(value=self.cfg.cinematic_fx)
        self.var_cache = tk.BooleanVar(value=self.cfg.cache_enabled)

        tk.Label(settings_row, text="Громкость:", bg=self.PANEL, fg=self.TEXT, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        tk.Scale(
            settings_row,
            from_=0.0,
            to=1.5,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.var_volume,
            command=self._on_settings_change,
            bg=self.PANEL,
            fg=self.TEXT,
            troughcolor=self.BG,
            highlightthickness=0,
            length=130,
        ).pack(side=tk.LEFT, padx=(4, 16))

        tk.Label(settings_row, text="Скорость:", bg=self.PANEL, fg=self.TEXT, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        tk.Scale(
            settings_row,
            from_=0.75,
            to=1.75,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.var_speed,
            command=self._on_settings_change,
            bg=self.PANEL,
            fg=self.TEXT,
            troughcolor=self.BG,
            highlightthickness=0,
            length=110,
        ).pack(side=tk.LEFT, padx=(4, 6))

        self._speed_buttons: dict[float, tk.Button] = {}
        for spd_val in (1.0, 1.2, 1.5):
            btn = tk.Button(
                settings_row,
                text=f"{spd_val:.1f}x",
                command=lambda v=spd_val: self._on_speed_preset(v),
                bg="#2d261e",
                fg=self.TEXT,
                activebackground="#44382b",
                activeforeground=self.GOLD,
                relief=tk.FLAT,
                padx=6,
                pady=2,
                font=("Segoe UI", 8, "bold"),
                cursor="hand2",
            )
            btn.pack(side=tk.LEFT, padx=(0, 4))
            self._speed_buttons[spd_val] = btn
        self._update_speed_preset_buttons()

        tk.Checkbutton(
            settings_row,
            text="Только кэш (0% GPU/VRAM)",
            variable=self.var_cache_only,
            command=self._on_cache_only_toggle,
            bg=self.PANEL,
            fg="#7fc985",
            selectcolor=self.BG,
            activebackground=self.PANEL,
            activeforeground=self.GOLD,
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(10, 0))

        checks_row = tk.Frame(ctrl_panel, bg=self.PANEL)
        checks_row.pack(fill=tk.X, pady=(4, 4))
        for text, var in (
            ("Озвучивать имя NPC", self.var_speak_name),
            ("Прерывать при новой реплике", self.var_interrupt),
            ("Тёплый тембр (EQ)", self.var_fx),
            ("Кэшировать фразы (.ogg)", self.var_cache),
        ):
            tk.Checkbutton(
                checks_row,
                text=text,
                variable=var,
                command=self._on_settings_change,
                bg=self.PANEL,
                fg=self.TEXT,
                selectcolor=self.BG,
                activebackground=self.PANEL,
                activeforeground=self.GOLD,
                font=("Segoe UI", 9),
            ).pack(side=tk.LEFT, padx=(0, 14))

        ref_row = tk.Frame(ctrl_panel, bg=self.PANEL)
        ref_row.pack(fill=tk.X, pady=(6, 0))
        tk.Label(ref_row, text="Референс голоса:", bg=self.PANEL, fg=self.MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.var_ref_path = tk.StringVar(value=self.cfg.voice_ref_path)
        tk.Entry(
            ref_row,
            textvariable=self.var_ref_path,
            bg=self.BG,
            fg=self.TEXT,
            insertbackground=self.GOLD,
            relief=tk.FLAT,
            font=("Consolas", 9),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8, ipady=3)
        self._make_button(ref_row, "Выбрать WAV...", self._on_browse_ref).pack(side=tk.RIGHT)

        test_panel = tk.Frame(outer, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1, padx=12, pady=8)
        test_panel.pack(fill=tk.X, pady=(0, 8))
        tk.Label(test_panel, text="Тест озвучки:", bg=self.PANEL, fg=self.GOLD, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)
        self.var_test_text = tk.StringVar(
            value="Странник, этот мир прогнил до самого основания. Скверна пробуждается вновь, и лишь сталь укажет путь во тьме."
        )
        ent_test = tk.Entry(
            test_panel,
            textvariable=self.var_test_text,
            bg=self.BG,
            fg=self.TEXT,
            insertbackground=self.GOLD,
            relief=tk.FLAT,
            font=("Segoe UI", 10),
        )
        ent_test.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8, ipady=4)
        ent_test.bind("<Return>", lambda _e: self._on_test_speak())
        self._make_button(test_panel, "Озвучить тест", self._on_test_speak, bg="#6b5227").pack(side=tk.RIGHT)

        log_frame = tk.Frame(outer, bg=self.PANEL, highlightbackground=self.BORDER, highlightthickness=1, padx=8, pady=8)
        log_frame.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            log_frame,
            text="Живой журнал диалогов (Время | Персонаж | Реплика | Статус)",
            bg=self.PANEL,
            fg=self.GOLD,
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W, pady=(0, 6))

        self.txt_log = tk.Text(
            log_frame,
            bg="#0e0c0a",
            fg=self.TEXT,
            font=("Consolas", 9),
            wrap=tk.WORD,
            relief=tk.FLAT,
            state=tk.DISABLED,
        )
        scroll = tk.Scrollbar(log_frame, command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.txt_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.txt_log.tag_configure("time", foreground="#8b8275")
        self.txt_log.tag_configure("speaker", foreground=self.GOLD, font=("Consolas", 9, "bold"))
        self.txt_log.tag_configure("status", foreground="#7fc985")
        self.txt_log.tag_configure("info", foreground="#9aa8b8")

    def _make_badge(self, parent: tk.Widget, text: str, fg: str) -> tk.Label:
        lbl = tk.Label(
            parent,
            text=text,
            bg=self.PANEL,
            fg=fg,
            padx=8,
            pady=3,
            font=("Segoe UI", 8, "bold"),
            highlightbackground=self.BORDER,
            highlightthickness=1,
        )
        lbl.pack(side=tk.RIGHT, padx=(6, 0))
        return lbl

    def _make_button(self, parent: tk.Widget, text: str, cmd, bg: str = "#2d261e") -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=self.TEXT,
            activebackground="#44382b",
            activeforeground=self.GOLD,
            relief=tk.FLAT,
            padx=10,
            pady=5,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )

    def _refresh_poe2_status(self) -> None:
        running = is_poe2_running()
        if running:
            self.lbl_poe2.configure(text="PoE 2: запущена", fg="#63c76a")
        else:
            self.lbl_poe2.configure(text="PoE 2: не запущена", fg=self.MUTED)

        ini_state = read_poe2_dialogue_to_chat_setting(self.cfg.poe2_config_path)
        if ini_state is False:
            if not self.banner.winfo_ismapped():
                self.banner.pack(fill=tk.X, pady=(0, 8), before=self.ctrl_panel)
        else:
            if self.banner.winfo_ismapped():
                self.banner.pack_forget()

        self.controller.refresh_cache_badge()

    def _periodic_status_check(self) -> None:
        self._refresh_poe2_status()
        self.root.after(4000, self._periodic_status_check)

    def _on_enable_poe2_dialogue(self) -> None:
        if is_poe2_running():
            proceed = messagebox.askyesno(
                "Path of Exile 2 запущена",
                "Игра сейчас запущена и может перезаписать файл настроек при выходе.\n"
                "Лучше включить «Выводить диалоги в чат» прямо в меню игры (Настройки → Интерфейс → Чат) "
                "или закрыть игру перед изменением .ini.\n\nВсё равно записать в poe2_production_Config.ini?",
            )
            if not proceed:
                return
        try:
            enable_poe2_dialogue_to_chat(self.cfg.poe2_config_path)
            self._append_info("Включено output_all_dialogue_to_chat=true (создана копия .bak). Перезапустите PoE 2, если она была открыта.")
            self._refresh_poe2_status()
        except Exception as exc:
            messagebox.showerror("Ошибка", f"Не удалось обновить конфиг PoE 2:\n{exc}")

    def _on_toggle_run(self) -> None:
        if self.controller._running:
            self.controller.stop()
            self.btn_toggle_run.configure(text="Старт", bg="#2c5a34")
        else:
            self.controller.start()
            self.btn_toggle_run.configure(text="Стоп", bg="#5a2c2c")

    def _on_pause(self) -> None:
        self.controller.toggle_pause()

    def _on_skip(self) -> None:
        self.controller.skip_all()

    def _on_mute(self) -> None:
        self.controller.toggle_mute()

    def _on_cache_only_toggle(self) -> None:
        val = bool(self.var_cache_only.get())
        self.controller.set_cache_only_mode(val)
        save_config(self.cfg)

    def _update_speed_preset_buttons(self) -> None:
        cur = float(self.var_speed.get())
        for val, btn in self._speed_buttons.items():
            if abs(cur - val) < 0.025:
                btn.configure(bg="#6b5227", fg="#ffffff")
            else:
                btn.configure(bg="#2d261e", fg=self.TEXT)

    def _on_speed_preset(self, speed_val: float) -> None:
        self.var_speed.set(speed_val)
        self._on_settings_change()

    def _on_settings_change(self, *_args) -> None:
        self.cfg.volume = float(self.var_volume.get())
        self.cfg.speed = float(self.var_speed.get())
        self.cfg.speak_npc_name = bool(self.var_speak_name.get())
        self.cfg.interrupt_on_new_line = bool(self.var_interrupt.get())
        self.cfg.cinematic_fx = bool(self.var_fx.get())
        self.cfg.cache_enabled = bool(self.var_cache.get())
        self.controller.player.set_volume(self.cfg.volume)
        self._update_speed_preset_buttons()
        save_config(self.cfg)

    def _on_browse_ref(self) -> None:
        path = filedialog.askopenfilename(
            title="Выберите WAV-референс голоса",
            initialdir=os.path.dirname(self.cfg.voice_ref_path),
            filetypes=[("WAV Audio", "*.wav"), ("All files", "*.*")],
        )
        if not path:
            return
        self.var_ref_path.set(path)
        self.cfg.voice_ref_path = path
        save_config(self.cfg)
        self._append_info(f"Переключаю референс голоса на: {path}")

        def _reload_ref():
            try:
                self.controller.narrator.set_voice_reference(path)
                self.ui_queue.put(("log_info", f"Голос обновлён: {os.path.basename(path)}"))
            except Exception as exc:
                self.ui_queue.put(("log_info", f"Ошибка смены голоса: {exc}"))

        threading.Thread(target=_reload_ref, daemon=True).start()

    def _on_test_speak(self) -> None:
        txt = self.var_test_text.get().strip()
        if txt:
            self.controller.enqueue_test_line("Рассказчик", txt)

    def _append_info(self, text: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.insert(tk.END, f"[{ts}] ", "time")
        self.txt_log.insert(tk.END, f"{text}\n", "info")
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _upsert_dialogue(self, ev: DialogueEvent, status: str) -> None:
        short_ts = ev.timestamp.split()[-1] if ev.timestamp else time.strftime("%H:%M:%S")
        key = (ev.timestamp, ev.speaker, ev.text)
        self.txt_log.configure(state=tk.NORMAL)
        if key in self._row_map:
            line_no = self._row_map[key]
            self.txt_log.delete(f"{line_no}.0", f"{line_no}.end")
            self.txt_log.insert(f"{line_no}.0", f"[{short_ts}] ", "time")
            self.txt_log.insert(f"{line_no}.end", f"{ev.speaker}: ", "speaker")
            self.txt_log.insert(f"{line_no}.end", f"{ev.text}  ")
            self.txt_log.insert(f"{line_no}.end", f"[{status}]", "status")
        else:
            line_no = int(self.txt_log.index("end-1c").split(".")[0])
            self._row_map[key] = line_no
            self.txt_log.insert(tk.END, f"[{short_ts}] ", "time")
            self.txt_log.insert(tk.END, f"{ev.speaker}: ", "speaker")
            self.txt_log.insert(tk.END, f"{ev.text}  ")
            self.txt_log.insert(tk.END, f"[{status}]\n", "status")
            self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _poll_ui_queue(self) -> None:
        while True:
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "model_status":
                text, fg = payload
                self.lbl_model.configure(text=text, fg=fg)
            elif kind == "watch_status":
                text, fg = payload
                self.lbl_watch.configure(text=text, fg=fg)
            elif kind == "pause_state":
                self.btn_pause.configure(text="Продолжить (F10)" if payload else "Пауза (F10)")
            elif kind == "mute_state":
                self.btn_mute.configure(text="Вкл. звук (F11)" if payload else "Без звука (F11)")
            elif kind == "log_info":
                self._append_info(str(payload))
            elif kind == "dialogue":
                ev, status = payload
                self._upsert_dialogue(ev, status)

        self.root.after(100, self._poll_ui_queue)

    def _on_close(self) -> None:
        save_config(self.cfg)
        self.controller.stop()
        self.root.destroy()


def run_headless(cfg: AppConfig) -> None:
    def _console_cb(kind: str, payload) -> None:
        if kind in ("model_status", "watch_status"):
            print(f"[{kind}] {payload[0]}", flush=True)
        elif kind == "log_info":
            print(f"[INFO] {payload}", flush=True)
        elif kind == "dialogue":
            ev, status = payload
            print(f"[{ev.timestamp}] {ev.speaker}: {ev.text} [{status}]", flush=True)

    ctrl = VoiceoverController(cfg, ui_callback=_console_cb)
    ctrl.start()
    print(f"Watching {cfg.client_txt_path} (cache_only_mode={cfg.cache_only_mode})", flush=True)
    print("Hotkeys: F9=Skip/Clear | F10=Pause/Resume | F11=Mute | Ctrl+C=Exit", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
        ctrl.stop()


def run_gui_smoke(cfg: AppConfig) -> None:
    root = tk.Tk()
    app = Poe2VoiceoverApp.__new__(Poe2VoiceoverApp)
    app.root = root
    app.cfg = cfg
    app.ui_queue = queue.Queue()
    app.controller = VoiceoverController(cfg, ui_callback=lambda k, p: app.ui_queue.put((k, p)))
    app._row_map = {}
    app._setup_window()
    app._build_ui()
    app._refresh_poe2_status()
    root.update_idletasks()
    root.update()
    root.destroy()
    print("GUI_SMOKE_OK")


def main() -> None:
    parser = argparse.ArgumentParser(description="Path of Exile 2 Russian Real-Time Voiceover (F5-TTS_RUSSIAN / Zero-GPU Cache)")
    parser.add_argument("--headless", action="store_true", help="Run in console mode without GUI")
    parser.add_argument("--smoke-gui", action="store_true", help="Initialize GUI, render once, and exit")
    parser.add_argument("--speed", type=float, default=None, help="Initial playback speed (e.g. 1.0, 1.2, 1.5)")
    args = parser.parse_args()

    cfg = load_config()
    if args.speed is not None:
        cfg.speed = max(0.75, min(1.75, float(args.speed)))
    if args.smoke_gui:
        run_gui_smoke(cfg)
    elif args.headless:
        run_headless(cfg)
    else:
        root = tk.Tk()
        Poe2VoiceoverApp(root, cfg)
        root.mainloop()


if __name__ == "__main__":
    main()
