import asyncio
from unittest.mock import AsyncMock

from src.voice_ai.barge_in import ConversationLoop, ConversationState


def test_conversation_loop_start_stop(
    mock_audio_input,
    mock_audio_output,
    mock_stt,
    mock_tts,
    mock_session_manager,
    mock_conversation_manager,
):
    async def runner():
        config = {
            "audio": {"sample_rate": 16000, "frame_ms": 20},
            "interrupts": {"enable": False},
        }
        loop = ConversationLoop(config)

        async def fake_initialize():
            loop.audio_input = mock_audio_input
            loop.audio_output = mock_audio_output
            loop.stt = mock_stt
            loop.tts = mock_tts
            loop.session_manager = mock_session_manager
            loop.conversation_manager = mock_conversation_manager
            loop.interrupt_policy = AsyncMock()
            loop.vad = AsyncMock()
            loop.barge_in_detector = AsyncMock()

        loop.initialize_components = fake_initialize  # type: ignore[assignment]

        async def noop_loop():
            await asyncio.sleep(0)

        loop._main_loop = noop_loop  # type: ignore[assignment]
        loop._audio_processing_loop = noop_loop  # type: ignore[assignment]
        loop._stt_processing_loop = noop_loop  # type: ignore[assignment]

        await loop.start()
        await asyncio.sleep(0)

        assert loop.running is True
        assert loop.current_state == ConversationState.LISTENING
        assert loop.main_task is not None
        assert mock_audio_input.start.await_count == 1
        assert mock_stt.start.await_count == 1
        mock_session_manager.start_session.assert_awaited_once_with(mock_conversation_manager)
        mock_session_manager.register_component.assert_called_once_with("conversation_loop", loop)

        await loop.stop()
        await asyncio.sleep(0)

        assert loop.running is False
        assert loop.current_state == ConversationState.IDLE
        assert mock_audio_input.stop.await_count == 1
        assert mock_stt.stop.await_count == 1
        assert mock_tts.stop.await_count == 1
        mock_session_manager.shutdown.assert_awaited_once()

    asyncio.run(runner())
