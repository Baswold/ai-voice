import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture
def mock_audio_input():
    component = SimpleNamespace()
    component.start = AsyncMock()
    component.stop = AsyncMock()
    return component


@pytest.fixture
def mock_audio_output():
    component = SimpleNamespace()
    component.stop = AsyncMock()
    return component


@pytest.fixture
def mock_stt():
    component = SimpleNamespace()
    component.start = AsyncMock()
    component.stop = AsyncMock()
    return component


@pytest.fixture
def mock_tts():
    component = SimpleNamespace()
    component.stop = AsyncMock()
    component.play_async = AsyncMock()
    return component


@pytest.fixture
def mock_session_manager():
    component = SimpleNamespace()
    component.start_session = AsyncMock()
    component.register_component = MagicMock()
    component.shutdown = AsyncMock()
    component.should_shutdown = False
    return component


@pytest.fixture
def mock_conversation_manager():
    component = MagicMock()
    return component
