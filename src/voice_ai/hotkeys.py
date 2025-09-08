"""Hotkey support for voice assistant control."""

import asyncio
import logging
import threading
import sys
from typing import Dict, Callable, Optional
from enum import Enum

logger = logging.getLogger(__name__)


class HotkeyAction(Enum):
    """Available hotkey actions."""
    MUTE_TOGGLE = "mute_toggle"
    STOP_TTS = "stop_tts"
    RESET_STATE = "reset_state"
    END_CHAT = "end_chat"
    HOLD_RESUME = "hold_resume"
    SAVE_LOG = "save_log"


class HotkeyManager:
    """Manages keyboard shortcuts for voice assistant control."""
    
    def __init__(self):
        """Initialize hotkey manager."""
        self.callbacks: Dict[HotkeyAction, Callable] = {}
        self._running = False
        self._input_thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        
        # Default key mappings
        self.key_mappings = {
            ' ': HotkeyAction.MUTE_TOGGLE,      # Space = mute/unmute
            'r': HotkeyAction.RESET_STATE,      # R = reset state
            'q': HotkeyAction.END_CHAT,         # Q = quit/end chat
            'h': HotkeyAction.HOLD_RESUME,      # H = hold/resume
            's': HotkeyAction.SAVE_LOG,         # S = save log
            '\x1b': HotkeyAction.STOP_TTS,      # Esc = stop TTS
        }
        
        logger.info("Hotkey manager initialized")
        self._print_hotkey_help()
    
    def _print_hotkey_help(self) -> None:
        """Print hotkey help information."""
        help_text = """
Keyboard shortcuts:
  SPACE    - Mute/Unmute microphone
  R        - Reset conversation state
  H        - Hold/Resume (enter/exit waiting mode)
  S        - Save conversation log
  Q        - End chat and quit
  ESC      - Stop TTS playback
  
Press keys while the application is focused.
        """.strip()
        print(help_text)
    
    def register_callback(self, action: HotkeyAction, callback: Callable) -> None:
        """
        Register a callback for a hotkey action.
        
        Args:
            action: The hotkey action
            callback: Function to call when action is triggered
        """
        self.callbacks[action] = callback
        logger.debug(f"Registered callback for {action.value}")
    
    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        """
        Start hotkey monitoring.
        
        Args:
            loop: The asyncio event loop to use for callbacks
        """
        if self._running:
            return
        
        self._loop = loop
        self._running = True
        
        # Start input monitoring thread
        self._input_thread = threading.Thread(target=self._input_monitor, daemon=True)
        self._input_thread.start()
        
        logger.info("Hotkey monitoring started")
    
    def stop(self) -> None:
        """Stop hotkey monitoring."""
        self._running = False
        if self._input_thread and self._input_thread.is_alive():
            # Note: Can't easily stop a thread reading from stdin
            # It will terminate when the main process exits
            pass
        logger.info("Hotkey monitoring stopped")
    
    def _input_monitor(self) -> None:
        """Monitor keyboard input in a separate thread."""
        try:
            import termios
            import tty
            import select
            
            # Set terminal to raw mode for single character input
            old_settings = termios.tcgetattr(sys.stdin)
            tty.setraw(sys.stdin.fileno())
            
            try:
                while self._running:
                    # Check if input is available
                    if select.select([sys.stdin], [], [], 0.1)[0]:
                        char = sys.stdin.read(1)
                        self._handle_key_press(char)
                    
            finally:
                # Restore terminal settings
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                
        except ImportError:
            # Fall back to line-based input on systems without termios
            logger.warning("Using line-based input (termios not available)")
            self._line_based_input()
        except Exception as e:
            logger.error(f"Error in input monitor: {e}")
    
    def _line_based_input(self) -> None:
        """Fallback line-based input for systems without raw mode."""
        print("Enter commands (h=help, q=quit):")
        
        while self._running:
            try:
                line = input().strip().lower()
                if line:
                    # Take first character of input
                    char = line[0]
                    self._handle_key_press(char)
                    
                    # Special case for quit
                    if char == 'q':
                        break
                        
            except (EOFError, KeyboardInterrupt):
                break
    
    def _handle_key_press(self, char: str) -> None:
        """
        Handle a key press.
        
        Args:
            char: The pressed character
        """
        if not self._running or not self._loop:
            return
        
        # Check if this key maps to an action
        action = self.key_mappings.get(char)
        if not action:
            return
        
        # Get the callback for this action
        callback = self.callbacks.get(action)
        if not callback:
            logger.warning(f"No callback registered for action {action.value}")
            return
        
        try:
            # Schedule callback in the main event loop
            self._loop.call_soon_threadsafe(self._execute_callback, action, callback)
            logger.debug(f"Triggered hotkey action: {action.value}")
            
        except Exception as e:
            logger.error(f"Error scheduling hotkey callback: {e}")
    
    def _execute_callback(self, action: HotkeyAction, callback: Callable) -> None:
        """
        Execute a hotkey callback safely.
        
        Args:
            action: The hotkey action
            callback: The callback to execute
        """
        try:
            # Execute callback
            if asyncio.iscoroutinefunction(callback):
                # Schedule coroutine
                asyncio.create_task(callback())
            else:
                # Execute regular function
                callback()
                
        except Exception as e:
            logger.error(f"Error executing hotkey callback for {action.value}: {e}")
    
    def simulate_keypress(self, key: str) -> None:
        """
        Simulate a keypress (for testing).
        
        Args:
            key: The key to simulate
        """
        self._handle_key_press(key)


class UIHotkeyAdapter:
    """Adapter to bridge hotkeys with UI events."""
    
    def __init__(self, hotkey_manager: HotkeyManager):
        """
        Initialize UI hotkey adapter.
        
        Args:
            hotkey_manager: The hotkey manager instance
        """
        self.hotkey_manager = hotkey_manager
        self.ui_callbacks: Dict[HotkeyAction, Callable] = {}
    
    def register_ui_callback(self, action: HotkeyAction, callback: Callable) -> None:
        """
        Register a UI callback for hotkey actions.
        
        Args:
            action: The hotkey action
            callback: UI callback function
        """
        self.ui_callbacks[action] = callback
        
        # Register with hotkey manager
        self.hotkey_manager.register_callback(action, self._ui_callback_wrapper(action))
    
    def _ui_callback_wrapper(self, action: HotkeyAction) -> Callable:
        """
        Create a wrapper for UI callbacks.
        
        Args:
            action: The hotkey action
            
        Returns:
            Wrapped callback function
        """
        def wrapper():
            callback = self.ui_callbacks.get(action)
            if callback:
                try:
                    callback()
                except Exception as e:
                    logger.error(f"Error in UI hotkey callback for {action.value}: {e}")
        
        return wrapper
    
    def bind_tk_window(self, window) -> None:
        """
        Bind hotkeys to a Tkinter window.
        
        Args:
            window: The Tkinter window
        """
        # Map hotkey actions to Tkinter key bindings
        tk_bindings = {
            '<space>': HotkeyAction.MUTE_TOGGLE,
            '<Control-r>': HotkeyAction.RESET_STATE,
            '<Control-q>': HotkeyAction.END_CHAT,
            '<Control-h>': HotkeyAction.HOLD_RESUME,
            '<Control-s>': HotkeyAction.SAVE_LOG,
            '<Escape>': HotkeyAction.STOP_TTS,
        }
        
        for key_combo, action in tk_bindings.items():
            window.bind(key_combo, lambda e, a=action: self._trigger_action(a))
        
        logger.debug("Hotkeys bound to Tkinter window")
    
    def _trigger_action(self, action: HotkeyAction) -> None:
        """
        Trigger a hotkey action from UI.
        
        Args:
            action: The action to trigger
        """
        callback = self.ui_callbacks.get(action)
        if callback:
            try:
                callback()
            except Exception as e:
                logger.error(f"Error triggering UI hotkey action {action.value}: {e}")


def create_hotkey_manager() -> HotkeyManager:
    """Create and configure a hotkey manager."""
    return HotkeyManager()