import sys
import types
from enum import Enum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

yaml_stub = types.ModuleType("yaml")
yaml_stub.safe_load = lambda stream: {}
yaml_stub.safe_dump = lambda data, stream=None: ""
sys.modules.setdefault("yaml", yaml_stub)

numpy_stub = types.ModuleType("numpy")
numpy_stub.float32 = float
numpy_stub.ndarray = object
numpy_stub.dtype = type("dtype", (), {})
numpy_stub.mean = lambda *args, **kwargs: 0
numpy_stub.array = lambda *args, **kwargs: []
numpy_stub.zeros = lambda *args, **kwargs: []
sys.modules.setdefault("numpy", numpy_stub)

barge_in_stub = types.ModuleType("voice_ai.barge_in")


class ConversationState(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    WAITING = "waiting"


class ConversationLoop:
    def __init__(self, config=None):
        self.config = config or {}
        self.current_state = ConversationState.IDLE
        self.previous_state = ConversationState.IDLE
        self.transition_history = []

    def _transition_to(self, new_state, reason, metadata=None):
        if new_state == self.current_state:
            return
        self.previous_state = self.current_state
        self.current_state = new_state
        self.transition_history.append((reason, new_state))


barge_in_stub.ConversationState = ConversationState
barge_in_stub.ConversationLoop = ConversationLoop

sys.modules["voice_ai.barge_in"] = barge_in_stub

from voice_ai.main import toggle_waiting_mode


def test_hold_resume_hotkey_toggles_waiting_and_listening():
    loop = ConversationLoop(config={})
    loop._transition_to(ConversationState.LISTENING, "test_setup")

    toggle_waiting_mode(loop)
    assert loop.current_state == ConversationState.WAITING

    toggle_waiting_mode(loop)
    assert loop.current_state == ConversationState.LISTENING
