"""Audio input/output handling with low-latency streaming."""

import asyncio
import threading
import time
from typing import AsyncGenerator, Optional, Tuple
import logging

import sounddevice as sd
import numpy as np

logger = logging.getLogger(__name__)


class AudioInput:
    """Async audio input stream with configurable parameters."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        channels: int = 1,
        device: Optional[str] = None,
        dtype: np.dtype = np.float32,
    ):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.channels = channels
        self.device = device
        self.dtype = dtype
        
        self.frame_size = int(sample_rate * frame_ms / 1000)
        self.buffer_size = self.frame_size * 4  # 4 frames buffer
        
        self._stream: Optional[sd.InputStream] = None
        self._queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=10)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._running = False
        
    async def start(self) -> None:
        """Start the audio input stream."""
        if self._running:
            return
            
        self._loop = asyncio.get_running_loop()
        self._running = True
        
        def audio_callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if status:
                logger.warning(f"Audio input status: {status}")
            
            if self._loop and self._running:
                # Convert to mono if needed and ensure correct dtype
                if indata.shape[1] > 1:
                    audio_data = np.mean(indata, axis=1, dtype=self.dtype)
                else:
                    audio_data = indata[:, 0].astype(self.dtype)
                
                try:
                    self._loop.call_soon_threadsafe(self._queue.put_nowait, audio_data.copy())
                except asyncio.QueueFull:
                    logger.warning("Audio input queue full, dropping frame")
        
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype=self.dtype,
                blocksize=self.frame_size,
                device=self.device,
                callback=audio_callback,
                latency="low",
            )
            self._stream.start()
            logger.info(f"Audio input started: {self.sample_rate}Hz, {self.frame_ms}ms frames")
            
        except Exception as e:
            logger.error(f"Failed to start audio input: {e}")
            self._running = False
            raise
    
    async def stop(self) -> None:
        """Stop the audio input stream."""
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("Audio input stopped")
    
    async def read_frames(self) -> AsyncGenerator[np.ndarray, None]:
        """Async generator yielding audio frames."""
        while self._running:
            try:
                frame = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                yield frame
            except asyncio.TimeoutError:
                if not self._running:
                    break
                continue
            except Exception as e:
                logger.error(f"Error reading audio frame: {e}")
                break
    
    @property
    def is_running(self) -> bool:
        """Check if the audio input is running."""
        return self._running and self._stream is not None


class AudioOutput:
    """Audio output with immediate stop capability for barge-in."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        device: Optional[str] = None,
        dtype: np.dtype = np.float32,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.device = device
        self.dtype = dtype
        
        self._current_task: Optional[asyncio.Task] = None
        self._stop_event = threading.Event()
        self._playback_lock = asyncio.Lock()
        
    async def play_audio(self, audio_data: np.ndarray) -> asyncio.Task:
        """Play audio data non-blocking, returns task that can be cancelled."""
        async with self._playback_lock:
            # Stop any current playback
            await self.stop()
            
            # Create new playback task
            self._current_task = asyncio.create_task(self._play_audio_impl(audio_data))
            return self._current_task
    
    async def _play_audio_impl(self, audio_data: np.ndarray) -> None:
        """Internal implementation of audio playback."""
        self._stop_event.clear()
        
        # Ensure correct shape and dtype
        if audio_data.ndim == 1:
            audio_data = audio_data.reshape(-1, 1)
        audio_data = audio_data.astype(self.dtype)
        
        def play_callback() -> None:
            try:
                # Use blocking play but check stop event periodically
                chunk_size = int(self.sample_rate * 0.1)  # 100ms chunks
                
                for i in range(0, len(audio_data), chunk_size):
                    if self._stop_event.is_set():
                        break
                    
                    chunk = audio_data[i:i + chunk_size]
                    sd.play(chunk, samplerate=self.sample_rate, device=self.device)
                    sd.wait()  # Wait for chunk to finish
                    
            except Exception as e:
                logger.error(f"Audio playback error: {e}")
        
        # Run playback in thread to avoid blocking
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, play_callback)
    
    async def stop(self) -> None:
        """Immediately stop current audio playback."""
        self._stop_event.set()
        
        if self._current_task and not self._current_task.done():
            self._current_task.cancel()
            try:
                await self._current_task
            except asyncio.CancelledError:
                pass
        
        # Stop any sounddevice playback
        try:
            sd.stop()
        except Exception as e:
            logger.debug(f"Error stopping sounddevice: {e}")
        
        self._current_task = None
        logger.debug("Audio output stopped")
    
    @property
    def is_playing(self) -> bool:
        """Check if audio is currently playing."""
        return self._current_task is not None and not self._current_task.done()


def get_audio_devices() -> Tuple[list, list]:
    """Get available audio input and output devices."""
    devices = sd.query_devices()
    input_devices = []
    output_devices = []
    
    for i, device in enumerate(devices):
        if device['max_input_channels'] > 0:
            input_devices.append({"id": i, "name": device['name']})
        if device['max_output_channels'] > 0:
            output_devices.append({"id": i, "name": device['name']})
    
    return input_devices, output_devices


def bytes_to_numpy(audio_bytes: bytes, sample_rate: int = 16000, dtype: np.dtype = np.float32) -> np.ndarray:
    """Convert audio bytes to numpy array."""
    # Assume 16-bit PCM for now
    audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
    # Convert to float32 in range [-1, 1]
    audio_float = audio_int16.astype(dtype) / 32768.0
    return audio_float


def numpy_to_bytes(audio_array: np.ndarray) -> bytes:
    """Convert numpy array to audio bytes (16-bit PCM)."""
    # Clamp to [-1, 1] and convert to int16
    audio_clamped = np.clip(audio_array, -1.0, 1.0)
    audio_int16 = (audio_clamped * 32767).astype(np.int16)
    return audio_int16.tobytes()