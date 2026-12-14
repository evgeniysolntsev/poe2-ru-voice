import ctypes
from ctypes import wintypes
import threading
from typing import Callable

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

VK_F9 = 0x78
VK_F10 = 0x79
VK_F11 = 0x7A


class GlobalHotkeys:
    """Global Windows hotkeys via native Win32 RegisterHotKey (no hooks or admin rights)."""

    def __init__(
        self,
        on_skip: Callable[[], None] | None = None,
        on_pause: Callable[[], None] | None = None,
        on_mute: Callable[[], None] | None = None,
        logger: Callable[[str], None] | None = None,
    ):
        self._callbacks = {
            1: on_skip,
            2: on_pause,
            3: on_mute,
        }
        self._keys = {
            1: ("F9", VK_F9),
            2: ("F10", VK_F10),
            3: ("F11", VK_F11),
        }
        self._logger = logger or (lambda msg: None)
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._stop_event = threading.Event()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="GlobalHotkeys", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread_id is not None:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self._thread_id = None

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._thread_id = kernel32.GetCurrentThreadId()

        registered: list[int] = []
        for hk_id, (label, vk) in self._keys.items():
            if user32.RegisterHotKey(None, hk_id, 0, vk):
                registered.append(hk_id)
            else:
                self._logger(f"Не удалось зарегистрировать клавишу {label} (возможно, занята другим приложением)")

        msg = wintypes.MSG()
        try:
            while not self._stop_event.is_set():
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                if msg.message == WM_HOTKEY:
                    hk_id = int(msg.wParam)
                    cb = self._callbacks.get(hk_id)
                    if cb is not None:
                        try:
                            cb()
                        except Exception as exc:
                            self._logger(f"Ошибка горячей клавиши: {exc}")
        finally:
            for hk_id in registered:
                try:
                    user32.UnregisterHotKey(None, hk_id)
                except Exception:
                    pass
