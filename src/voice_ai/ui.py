"""Graphical user interface for the Voice AI assistant."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any, Dict, Optional

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from tkinter import font as tkfont
except ImportError as exc:  # pragma: no cover - handled by caller
    raise

from .barge_in import ConversationLoop, ConversationState
from .hotkeys import create_hotkey_manager, HotkeyAction, HotkeyManager

logger = logging.getLogger(__name__)


class VoiceAIUI:
    """Tkinter-based UI that drives the :class:`ConversationLoop`."""

    STATUS_POLL_INTERVAL = 0.05  # seconds

    def __init__(self, config: Dict[str, Any], stay_open: bool = False, large_font: bool = False) -> None:
        self.config = config
        self.stay_open = stay_open
        self.large_font = large_font

        try:
            self.root = tk.Tk()
        except tk.TclError as exc:  # pragma: no cover - environment specific
            raise ImportError("Tkinter is not available") from exc

        self.root.title("Voice AI Assistant")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close_request)

        if self.large_font:
            self._apply_large_fonts()

        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.conversation_loop: Optional[ConversationLoop] = None
        self.hotkey_manager: Optional[HotkeyManager] = None
        self._session_watch_task: Optional[asyncio.Task] = None
        self._conversation_stopping = False
        self._closed = False
        self._destroyed = False

        self.status_var = tk.StringVar(value="Status: Idle")
        self.wait_button_text = tk.StringVar(value="Enter Waiting Mode")

        self._build_layout()
        self._update_ui_state(running=False)

    # ------------------------------------------------------------------
    # UI construction helpers
    # ------------------------------------------------------------------
    def _apply_large_fonts(self) -> None:
        """Increase default font sizes for better readability."""
        try:
            for name in ("TkDefaultFont", "TkTextFont", "TkFixedFont"):
                try:
                    tkfont.nametofont(name).configure(size=14)
                except tk.TclError:
                    continue
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Failed to apply large fonts: %s", exc)

    def _build_layout(self) -> None:
        """Create and arrange widgets."""
        container = ttk.Frame(self.root, padding=16)
        container.grid(row=0, column=0, sticky="nsew")

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)

        status_label = ttk.Label(container, textvariable=self.status_var, anchor="w")
        status_label.grid(row=0, column=0, columnspan=3, sticky="ew")

        button_frame = ttk.Frame(container)
        button_frame.grid(row=1, column=0, columnspan=3, pady=(12, 8), sticky="ew")
        button_frame.columnconfigure(0, weight=1)
        button_frame.columnconfigure(1, weight=1)
        button_frame.columnconfigure(2, weight=1)

        self.start_button = ttk.Button(button_frame, text="Start Conversation", command=self._on_start_clicked)
        self.start_button.grid(row=0, column=0, padx=4, sticky="ew")

        self.stop_button = ttk.Button(button_frame, text="Stop Conversation", command=self._on_stop_clicked)
        self.stop_button.grid(row=0, column=1, padx=4, sticky="ew")

        self.hold_button = ttk.Button(button_frame, textvariable=self.wait_button_text, command=self._on_wait_clicked)
        self.hold_button.grid(row=0, column=2, padx=4, sticky="ew")

        control_frame = ttk.Frame(container)
        control_frame.grid(row=2, column=0, columnspan=3, pady=(8, 4), sticky="ew")
        control_frame.columnconfigure(1, weight=1)

        mute_label = ttk.Label(control_frame, text="Microphone:")
        mute_label.grid(row=0, column=0, sticky="w", padx=(0, 6))

        self.mute_state_var = tk.StringVar(value="Unmuted")
        self.mute_button = ttk.Button(control_frame, textvariable=self.mute_state_var, command=self._on_mute_clicked)
        self.mute_button.grid(row=0, column=1, sticky="ew")

        typed_frame = ttk.LabelFrame(container, text="Send Typed Input")
        typed_frame.grid(row=3, column=0, columnspan=3, pady=(12, 0), sticky="ew")
        typed_frame.columnconfigure(0, weight=1)
        typed_frame.columnconfigure(1, weight=0)

        self.input_var = tk.StringVar()
        self.input_entry = ttk.Entry(typed_frame, textvariable=self.input_var)
        self.input_entry.grid(row=0, column=0, padx=(0, 8), pady=4, sticky="ew")
        self.input_entry.bind("<Return>", self._on_send_return)

        self.send_button = ttk.Button(typed_frame, text="Send", command=self._on_send_clicked)
        self.send_button.grid(row=0, column=1, pady=4, sticky="ew")

    # ------------------------------------------------------------------
    # Button callbacks (sync wrappers that schedule async work)
    # ------------------------------------------------------------------
    def _on_start_clicked(self) -> None:
        if not self.loop:
            return
        self.start_button.state(["disabled"])
        self.loop.create_task(self._start_conversation())

    def _on_stop_clicked(self) -> None:
        if not self.loop:
            return
        self.loop.create_task(self._stop_conversation(reason="ui_stop"))

    def _on_wait_clicked(self) -> None:
        loop_obj = self.conversation_loop
        if not loop_obj or not loop_obj.running:
            return
        target_state = (ConversationState.WAITING
                        if loop_obj.current_state != ConversationState.WAITING
                        else ConversationState.LISTENING)
        loop_obj._transition_to(target_state, "manual_toggle")
        self._update_hold_button()

    def _on_mute_clicked(self) -> None:
        loop_obj = self.conversation_loop
        if not loop_obj or not loop_obj.running:
            return
        muted = loop_obj.toggle_mute()
        self._update_mute_label(muted)

    def _on_send_clicked(self) -> None:
        if not self.loop:
            return
        text = self.input_var.get().strip()
        if not text:
            return
        loop_obj = self.conversation_loop
        if not loop_obj or not loop_obj.running:
            messagebox.showinfo("Voice AI", "Start the conversation before sending input.")
            return
        self.input_var.set("")
        self.loop.create_task(loop_obj.process_typed_input(text))

    def _on_send_return(self, event: tk.Event) -> None:  # type: ignore[name-defined]
        self._on_send_clicked()

    def _on_close_request(self) -> None:
        if self._closed:
            return
        self._closed = True

    # ------------------------------------------------------------------
    # Conversation lifecycle management
    # ------------------------------------------------------------------
    async def _start_conversation(self) -> None:
        if self.conversation_loop and self.conversation_loop.running:
            return
        try:
            loop_obj = ConversationLoop(self.config)
            await loop_obj.start()
            self.conversation_loop = loop_obj

            self.hotkey_manager = create_hotkey_manager()
            self._register_hotkeys(loop_obj)
            self.hotkey_manager.start(asyncio.get_running_loop())

            if loop_obj.session_manager:
                self._session_watch_task = asyncio.create_task(self._watch_session(loop_obj))

            self._update_ui_state(running=True)
            logger.info("Conversation started via UI")
        except Exception as exc:
            logger.exception("Failed to start conversation: %s", exc)
            messagebox.showerror("Voice AI", f"Failed to start conversation: {exc}")
            self._update_ui_state(running=False)

    async def _stop_conversation(self, reason: str = "manual", request_shutdown: bool = True) -> None:
        loop_obj = self.conversation_loop
        if not loop_obj or self._conversation_stopping:
            return

        self._conversation_stopping = True
        try:
            session_task = self._session_watch_task
            current_task = asyncio.current_task()

            if request_shutdown and loop_obj.session_manager and not loop_obj.session_manager.should_shutdown:
                loop_obj.session_manager.request_shutdown(reason)

            if self.hotkey_manager:
                self.hotkey_manager.stop()

            if loop_obj.running:
                await loop_obj.stop()

            if session_task and session_task is not current_task:
                session_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await session_task

            self._session_watch_task = None
            self.hotkey_manager = None
            self.conversation_loop = None
            self._update_ui_state(running=False)
            logger.info("Conversation stopped (%s)", reason)

            if not self.stay_open:
                self._schedule_close()
        finally:
            self._conversation_stopping = False

    async def _watch_session(self, loop_obj: ConversationLoop) -> None:
        session = loop_obj.session_manager
        if not session:
            return
        try:
            await session.wait_for_shutdown()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Session watch error: %s", exc)
        finally:
            if self.conversation_loop is loop_obj:
                await self._stop_conversation(reason="session_end", request_shutdown=False)

    def _register_hotkeys(self, loop_obj: ConversationLoop) -> None:
        if not self.hotkey_manager:
            return
        manager = self.hotkey_manager
        manager.register_callback(HotkeyAction.MUTE_TOGGLE, loop_obj.toggle_mute)
        manager.register_callback(HotkeyAction.STOP_TTS, loop_obj.stop_tts)
        manager.register_callback(HotkeyAction.RESET_STATE, loop_obj.reset_state)
        manager.register_callback(
            HotkeyAction.HOLD_RESUME,
            lambda: loop_obj._transition_to(
                ConversationState.WAITING
                if loop_obj.current_state != ConversationState.WAITING
                else ConversationState.LISTENING,
                "manual_toggle"
            )
        )
        manager.register_callback(
            HotkeyAction.END_CHAT,
            lambda: loop_obj.session_manager.request_shutdown("hotkey")
            if loop_obj.session_manager else None
        )

    # ------------------------------------------------------------------
    # UI state helpers
    # ------------------------------------------------------------------
    def _update_ui_state(self, running: bool) -> None:
        if running:
            self.start_button.state(["disabled"])
            self.stop_button.state(["!disabled"])
            self.hold_button.state(["!disabled"])
            self.mute_button.state(["!disabled"])
            self.send_button.state(["!disabled"])
            self.input_entry.state(["!disabled"])
            self._update_hold_button()
        else:
            self.start_button.state(["!disabled"])
            self.stop_button.state(["disabled"])
            self.hold_button.state(["disabled"])
            self.mute_button.state(["disabled"])
            self.send_button.state(["disabled"])
            self.input_entry.state(["disabled"])
            self.wait_button_text.set("Enter Waiting Mode")
            self.status_var.set("Status: Idle")
            self.mute_state_var.set("Unmuted")

    def _update_hold_button(self) -> None:
        loop_obj = self.conversation_loop
        if not loop_obj or not loop_obj.running:
            self.wait_button_text.set("Enter Waiting Mode")
            return
        if loop_obj.current_state == ConversationState.WAITING:
            self.wait_button_text.set("Resume Conversation")
        else:
            self.wait_button_text.set("Enter Waiting Mode")

    def _update_mute_label(self, muted: bool) -> None:
        self.mute_state_var.set("Muted" if muted else "Unmuted")

    def _schedule_close(self) -> None:
        if self._closed:
            return
        self._closed = True

    def _update_status_display(self) -> None:
        loop_obj = self.conversation_loop
        if not loop_obj or not loop_obj.running:
            return
        status = loop_obj.get_status()
        state = status.get("state", "unknown").capitalize()
        muted = "Muted" if status.get("muted") else "Unmuted"
        self.status_var.set(f"Status: {state} | {muted}")
        self._update_hold_button()
        self._update_mute_label(status.get("muted", False))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    async def run(self) -> None:
        """Run the UI event loop until the window is closed."""

        self.loop = asyncio.get_running_loop()
        try:
            while not self._closed:
                self.root.update_idletasks()
                self.root.update()
                self._update_status_display()
                await asyncio.sleep(self.STATUS_POLL_INTERVAL)
        except tk.TclError:
            self._closed = True
        finally:
            await self._stop_conversation(reason="ui_shutdown")
            if not self._destroyed and self.root.winfo_exists():
                with contextlib.suppress(tk.TclError):
                    self.root.destroy()
                self._destroyed = True

