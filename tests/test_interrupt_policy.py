from unittest.mock import MagicMock

import pytest

from src.voice_ai.interrupt_policy import InterruptPolicy, InterruptType


@pytest.mark.parametrize(
    "config, transcript_parts, is_user_speaking, expected_type, expected_flag",
    [
        ({"interrupts": {"enable": False}}, ["hello there"], True, InterruptType.NONE, False),
        (
            {
                "interrupts": {"enable": True},
                "waiting": {"hold_keywords": ["hold on"]},
            },
            ["could you hold on for a second"],
            False,
            InterruptType.HOLD_REQUEST,
            True,
        ),
    ],
)
def test_interrupt_policy_basic_edges(
    config, transcript_parts, is_user_speaking, expected_type, expected_flag
):
    policy = InterruptPolicy(config)
    decision = policy.should_interrupt(transcript_parts, is_user_speaking, context={})

    assert decision.should_interrupt is expected_flag
    assert decision.interrupt_type is expected_type


def test_interrupt_policy_long_monologue_detection():
    config = {
        "interrupts": {"enable": True, "interrupt_after_ms": 1000},
        "vad": {"long_pause_ms": 500},
    }
    policy = InterruptPolicy(config)

    policy.timing_tracker.get_current_utterance_duration_ms = MagicMock(return_value=1500)
    policy.timing_tracker.get_time_since_last_pause_ms = MagicMock(return_value=700)

    transcript = ["Sentence one. Sentence two. Sentence three."]
    decision = policy.should_interrupt(transcript, True, context={})

    assert decision.should_interrupt is True
    assert decision.interrupt_type is InterruptType.LONG_MONOLOGUE
    assert "Long monologue" in decision.reason
