"""TTS adapter with kitten-tts support and immediate stop capability."""

import asyncio
import logging
import tempfile
import subprocess
import threading
from typing import Optional, Dict, Any, List
from pathlib import Path

import sounddevice as sd
import numpy as np

from .utils import chunk_text, Timer
from .audio_io import bytes_to_numpy

logger = logging.getLogger(__name__)


class TTS:
    """TTS adapter with kitten-tts support and barge-in capability."""
    
    def __init__(
        self,
        engine: str = "kitten-tts",
        voice: str = "default",
        sample_rate: int = 16000,
        speed: float = 1.0,
        chunk_sentences: bool = True,
        max_chunk_length: int = 150,
    ):
        """
        Initialize TTS adapter.
        
        Args:
            engine: TTS engine to use
            voice: Voice name
            sample_rate: Audio sample rate
            speed: Speech speed multiplier
            chunk_sentences: Whether to chunk long text for barge-in
            max_chunk_length: Maximum characters per chunk
        """
        self.engine = engine
        self.voice = voice
        self.sample_rate = sample_rate
        self.speed = speed
        self.chunk_sentences = chunk_sentences
        self.max_chunk_length = max_chunk_length
        
        # Playback control
        self._current_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._playback_lock = asyncio.Lock()
        self._temp_files: List[Path] = []
        
        # Check if kitten-tts is available
        self._check_kitten_tts_available()
        
        logger.info(f"TTS initialized: engine={engine}, voice={voice}")
    
    def _check_kitten_tts_available(self) -> None:
        """Check if kitten-tts command is available."""
        try:
            result = subprocess.run(
                ["kitten-tts", "--help"],
                capture_output=True,
                timeout=5,
            )
            if result.returncode == 0:
                logger.info("kitten-tts is available")
            else:
                logger.warning("kitten-tts command failed, using fallback")
        except (subprocess.TimeoutExpired, FileNotFoundError):
            logger.warning("kitten-tts not found, TTS may not work")
    
    async def synthesize_to_file(self, text: str, output_path: str) -> bool:
        """
        Synthesize text to audio file.
        
        Args:
            text: Text to synthesize
            output_path: Path to save audio file
            
        Returns:
            True if synthesis succeeded
        """
        if not text.strip():
            return False
        
        try:
            timer = Timer().start()
            
            # Build kitten-tts command
            cmd = [
                "kitten-tts",
                "--voice", self.voice,
                "--text", text.strip(),
                "--output", output_path,
            ]
            
            if self.speed != 1.0:
                cmd.extend(["--speed", str(self.speed)])
            
            # Run synthesis in executor to avoid blocking
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            
            stdout, stderr = await process.communicate()
            
            if process.returncode == 0:
                elapsed = timer.stop()
                logger.debug(f"TTS synthesis completed in {elapsed:.2f}s for {len(text)} chars")
                return True
            else:
                logger.error(f"TTS synthesis failed: {stderr.decode()}")
                return False
                
        except Exception as e:
            logger.error(f"TTS synthesis error: {e}")
            return False
    
    async def play_async(self, text: str) -> asyncio.Task:
        """
        Play text as speech with barge-in support.
        
        Args:
            text: Text to speak
            
        Returns:
            Task that can be cancelled for barge-in
        """
        async with self._playback_lock:
            # Stop any current playback
            await self.stop()
            
            # Create new playback task
            self._stop_event.clear()
            self._current_task = asyncio.create_task(self._play_text_impl(text))
            return self._current_task
    
    async def _play_text_impl(self, text: str) -> None:
        """Internal implementation of text playback."""
        try:
            if self.chunk_sentences and len(text) > self.max_chunk_length:
                # Play text in chunks for better barge-in responsiveness
                chunks = chunk_text(text, self.max_chunk_length)
                for i, chunk in enumerate(chunks):
                    if self._stop_event.is_set():
                        break
                    
                    logger.debug(f"Playing TTS chunk {i+1}/{len(chunks)}: {chunk[:50]}...")
                    await self._play_chunk(chunk)
                    
                    # Small pause between chunks for barge-in detection
                    if i < len(chunks) - 1:
                        await asyncio.sleep(0.1)
            else:
                # Play entire text at once
                await self._play_chunk(text)
                
        except asyncio.CancelledError:
            logger.debug("TTS playback cancelled")
            raise
        except Exception as e:
            logger.error(f"TTS playback error: {e}")
        finally:
            # Clean up temp files
            self._cleanup_temp_files()
    
    async def _play_chunk(self, text: str) -> None:
        """Play a single text chunk."""
        if self._stop_event.is_set():
            return
        
        # Create temporary file for audio
        temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        temp_path = Path(temp_file.name)
        temp_file.close()
        
        self._temp_files.append(temp_path)
        
        # Synthesize to file
        success = await self.synthesize_to_file(text, str(temp_path))
        if not success:
            return
        
        # Play the file
        await self._play_audio_file(temp_path)
    
    async def _play_audio_file(self, audio_path: Path) -> None:
        """Play audio file with stop capability."""
        try:
            # Load audio data
            import wave
            
            with wave.open(str(audio_path), 'rb') as wav_file:
                sample_rate = wav_file.getframerate()
                frames = wav_file.readframes(wav_file.getnframes())
                
                # Convert to numpy array
                if wav_file.getsampwidth() == 2:  # 16-bit
                    audio_data = np.frombuffer(frames, dtype=np.int16)
                    audio_data = audio_data.astype(np.float32) / 32768.0
                else:
                    logger.warning(f"Unsupported audio format: {wav_file.getsampwidth()} bytes per sample")
                    return
                
                # Convert to mono if stereo
                if wav_file.getnchannels() == 2:
                    audio_data = audio_data.reshape(-1, 2)
                    audio_data = np.mean(audio_data, axis=1)
            
            # Play audio in chunks to allow for interruption
            chunk_size = int(sample_rate * 0.1)  # 100ms chunks
            
            for i in range(0, len(audio_data), chunk_size):
                if self._stop_event.is_set():
                    break
                
                chunk = audio_data[i:i + chunk_size]
                
                # Play chunk using sounddevice
                sd.play(chunk, samplerate=sample_rate, blocking=True)
                
        except Exception as e:
            logger.error(f"Error playing audio file {audio_path}: {e}")
    
    async def stop(self) -> None:
        """Immediately stop current TTS playback."""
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
        self._cleanup_temp_files()
        
        logger.debug("TTS playback stopped")
    
    def _cleanup_temp_files(self) -> None:
        """Clean up temporary audio files."""
        for temp_file in self._temp_files:
            try:
                if temp_file.exists():
                    temp_file.unlink()
            except Exception as e:
                logger.debug(f"Error cleaning up temp file {temp_file}: {e}")
        
        self._temp_files.clear()
    
    @property
    def is_playing(self) -> bool:
        """Check if TTS is currently playing."""
        return self._current_task is not None and not self._current_task.done()
    
    async def test_synthesis(self) -> bool:
        """Test TTS synthesis with a short phrase."""
        try:
            temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            temp_path = temp_file.name
            temp_file.close()
            
            success = await self.synthesize_to_file("Hello, this is a test.", temp_path)
            
            # Clean up
            try:
                Path(temp_path).unlink()
            except:
                pass
            
            return success
            
        except Exception as e:
            logger.error(f"TTS test failed: {e}")
            return False
    
    def sync_synthesize(self, text: str, output_path: str) -> bool:
        """Synchronous version of synthesis for compatibility."""
        try:
            cmd = [
                "kitten-tts",
                "--voice", self.voice,
                "--text", text.strip(),
                "--output", output_path,
            ]
            
            if self.speed != 1.0:
                cmd.extend(["--speed", str(self.speed)])
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30,
            )
            
            if result.returncode == 0:
                return True
            else:
                logger.error(f"Sync TTS synthesis failed: {result.stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Sync TTS synthesis error: {e}")
            return False


class FallbackTTS:
    """Fallback TTS using system speech synthesis."""
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self._current_process: Optional[subprocess.Popen] = None
        
    async def synthesize_to_file(self, text: str, output_path: str) -> bool:
        """Synthesize using system TTS (macOS say command)."""
        try:
            # Use macOS 'say' command to generate audio
            cmd = ["say", "-o", output_path, "--data-format=LEI16@16000", text]
            
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            
            stdout, stderr = await process.communicate()
            
            if process.returncode == 0:
                return True
            else:
                logger.error(f"Fallback TTS failed: {stderr.decode()}")
                return False
                
        except Exception as e:
            logger.error(f"Fallback TTS error: {e}")
            return False
    
    async def stop(self) -> None:
        """Stop fallback TTS."""
        if self._current_process:
            try:
                self._current_process.terminate()
                self._current_process = None
            except:
                pass


def create_tts_adapter(config: Dict[str, Any]) -> TTS:
    """Create TTS adapter from configuration."""
    tts_config = config.get("tts", {})
    
    return TTS(
        engine=tts_config.get("engine", "kitten-tts"),
        voice=tts_config.get("voice", "default"),
        sample_rate=config.get("audio", {}).get("sample_rate", 16000),
        speed=tts_config.get("speed", 1.0),
        chunk_sentences=tts_config.get("chunk_sentences", True),
        max_chunk_length=tts_config.get("max_chunk_length", 150),
    )