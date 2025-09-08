"""Streaming Speech-to-Text adapter using faster-whisper."""

import asyncio
import logging
import tempfile
from typing import AsyncGenerator, Optional, List, Dict, Any
from pathlib import Path
import threading
import queue

import numpy as np
from faster_whisper import WhisperModel

from .utils import RingBuffer, Timer, now_ms


logger = logging.getLogger(__name__)


class StreamingSTT:
    """Streaming speech-to-text using faster-whisper with chunking."""
    
    def __init__(
        self,
        model: str = "medium.en",
        compute_type: str = "auto",
        device: str = "auto",
        beam_size: int = 1,
        sample_rate: int = 16000,
        chunk_duration_ms: int = 1000,
        overlap_ms: int = 200,
    ):
        """
        Initialize streaming STT.
        
        Args:
            model: Whisper model size
            compute_type: Compute type for inference
            device: Device to run on
            beam_size: Beam size for decoding
            sample_rate: Audio sample rate
            chunk_duration_ms: Duration of each chunk to process
            overlap_ms: Overlap between chunks for continuity
        """
        self.model_name = model
        self.compute_type = compute_type
        self.device = device
        self.beam_size = beam_size
        self.sample_rate = sample_rate
        self.chunk_duration_ms = chunk_duration_ms
        self.overlap_ms = overlap_ms
        
        # Calculate buffer sizes
        self.chunk_samples = int(sample_rate * chunk_duration_ms / 1000)
        self.overlap_samples = int(sample_rate * overlap_ms / 1000)
        self.buffer_size = self.chunk_samples * 3  # Keep 3 chunks worth
        
        # Initialize components
        self._model: Optional[WhisperModel] = None
        self._audio_buffer = RingBuffer(self.buffer_size, dtype=np.float32)
        self._transcription_queue: queue.Queue = queue.Queue()
        self._processing_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._is_running = False
        
        # State tracking
        self._last_transcript = ""
        self._partial_transcript = ""
        self._processing_chunk_id = 0
        
        logger.info(f"StreamingSTT initialized: model={model}, chunk={chunk_duration_ms}ms")
    
    async def start(self) -> None:
        """Start the streaming STT engine."""
        if self._is_running:
            return
        
        # Load model in thread to avoid blocking
        await asyncio.get_running_loop().run_in_executor(None, self._load_model)
        
        # Start processing thread
        self._stop_event.clear()
        self._processing_thread = threading.Thread(target=self._processing_loop)
        self._processing_thread.start()
        self._is_running = True
        
        logger.info("StreamingSTT started")
    
    async def stop(self) -> None:
        """Stop the streaming STT engine."""
        if not self._is_running:
            return
        
        self._is_running = False
        self._stop_event.set()
        
        if self._processing_thread:
            self._processing_thread.join(timeout=2.0)
            self._processing_thread = None
        
        logger.info("StreamingSTT stopped")
    
    def _load_model(self) -> None:
        """Load the Whisper model."""
        try:
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
            logger.info(f"Loaded Whisper model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    def push_audio(self, audio: np.ndarray) -> None:
        """Push audio data to the processing buffer."""
        if not self._is_running:
            return
        
        self._audio_buffer.push(audio)
    
    def _processing_loop(self) -> None:
        """Background processing loop for transcription."""
        while not self._stop_event.is_set():
            try:
                # Wait for enough audio data
                if self._audio_buffer.size < self.chunk_samples:
                    self._stop_event.wait(0.1)  # 100ms check interval
                    continue
                
                # Get audio chunk with overlap
                chunk = self._audio_buffer.get_last(self.chunk_samples + self.overlap_samples)
                
                # Transcribe chunk
                if len(chunk) >= self.chunk_samples:
                    self._process_chunk(chunk)
                    
            except Exception as e:
                logger.error(f"Error in STT processing loop: {e}")
                self._stop_event.wait(0.5)  # Wait before retrying
    
    def _process_chunk(self, audio_chunk: np.ndarray) -> None:
        """Process a single audio chunk."""
        if not self._model:
            return
        
        try:
            timer = Timer().start()
            
            # Create temporary audio file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_path = temp_file.name
            
            # Write audio to temporary file
            self._write_wav(temp_path, audio_chunk)
            
            # Transcribe
            segments, info = self._model.transcribe(
                temp_path,
                beam_size=self.beam_size,
                language="en",  # Can be made configurable
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500),
            )
            
            # Collect transcription
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())
            
            transcript = " ".join(text_parts).strip()
            processing_time = timer.stop()
            
            # Clean up temp file
            try:
                Path(temp_path).unlink()
            except:
                pass
            
            # Queue result
            chunk_id = self._processing_chunk_id
            self._processing_chunk_id += 1
            
            result = {
                "chunk_id": chunk_id,
                "transcript": transcript,
                "is_partial": True,
                "processing_time_ms": int(processing_time * 1000),
                "timestamp": now_ms(),
                "confidence": getattr(info, 'language_probability', 0.9),
            }
            
            try:
                self._transcription_queue.put_nowait(result)
            except queue.Full:
                logger.warning("Transcription queue full, dropping result")
                
        except Exception as e:
            logger.error(f"Error processing audio chunk: {e}")
    
    def _write_wav(self, filepath: str, audio: np.ndarray) -> None:
        """Write audio array to WAV file."""
        import wave
        import struct
        
        # Convert float32 to int16
        audio_int16 = (audio * 32767).astype(np.int16)
        
        with wave.open(filepath, 'wb') as wav_file:
            wav_file.setnchannels(1)  # Mono
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(audio_int16.tobytes())
    
    async def iter_partials(self) -> AsyncGenerator[Dict[str, Any], None]:
        """Iterate over partial transcription results."""
        while self._is_running:
            try:
                # Check for new transcriptions
                result = await asyncio.get_running_loop().run_in_executor(
                    None, self._get_transcription_nowait
                )
                
                if result:
                    yield result
                else:
                    # No result available, wait a bit
                    await asyncio.sleep(0.05)  # 50ms
                    
            except Exception as e:
                logger.error(f"Error getting partial transcription: {e}")
                await asyncio.sleep(0.1)
    
    def _get_transcription_nowait(self) -> Optional[Dict[str, Any]]:
        """Get transcription result without blocking."""
        try:
            return self._transcription_queue.get_nowait()
        except queue.Empty:
            return None
    
    def finalize(self, silence_duration_ms: int = 1000) -> str:
        """Finalize current transcription after silence period."""
        # For now, return the last known transcript
        # In a full implementation, this would process remaining audio
        # and return a final, polished transcription
        
        final_text = self._last_transcript.strip()
        logger.info(f"Finalized transcription: '{final_text}' after {silence_duration_ms}ms silence")
        
        # Clear state for next utterance
        self._audio_buffer.clear()
        self._last_transcript = ""
        self._partial_transcript = ""
        
        return final_text
    
    def reset(self) -> None:
        """Reset STT state for new session."""
        self._audio_buffer.clear()
        self._last_transcript = ""
        self._partial_transcript = ""
        self._processing_chunk_id = 0
        
        # Clear transcription queue
        while not self._transcription_queue.empty():
            try:
                self._transcription_queue.get_nowait()
            except queue.Empty:
                break
        
        logger.debug("STT state reset")
    
    async def process_complete_audio(self, audio: np.ndarray) -> str:
        """Process complete audio for final transcription (non-streaming)."""
        if not self._model:
            raise RuntimeError("STT model not loaded")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = temp_file.name
        
        try:
            # Write audio to file
            self._write_wav(temp_path, audio)
            
            # Transcribe complete audio
            segments, info = await asyncio.get_running_loop().run_in_executor(
                None,
                lambda: self._model.transcribe(
                    temp_path,
                    beam_size=self.beam_size,
                    language="en",
                    condition_on_previous_text=True,
                    vad_filter=True,
                )
            )
            
            # Collect all text
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())
            
            return " ".join(text_parts).strip()
            
        finally:
            # Clean up temp file
            try:
                Path(temp_path).unlink()
            except:
                pass
    
    @property
    def is_running(self) -> bool:
        """Check if STT is running."""
        return self._is_running
    
    @property
    def model_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None


class EndpointDetector:
    """Detect end of speech for finalizing transcriptions."""
    
    def __init__(
        self,
        silence_duration_ms: int = 650,
        min_utterance_ms: int = 300,
        sample_rate: int = 16000,
        frame_duration_ms: int = 20,
    ):
        """
        Initialize endpoint detector.
        
        Args:
            silence_duration_ms: Duration of silence to trigger endpoint
            min_utterance_ms: Minimum utterance duration before endpoint
            sample_rate: Audio sample rate
            frame_duration_ms: Frame duration for processing
        """
        self.silence_duration_ms = silence_duration_ms
        self.min_utterance_ms = min_utterance_ms
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        
        self.silence_frames_needed = max(1, int(silence_duration_ms / frame_duration_ms))
        self.min_utterance_frames = max(1, int(min_utterance_ms / frame_duration_ms))
        
        # State tracking
        self._silence_frames = 0
        self._total_frames = 0
        self._speech_detected = False
        self._endpoint_triggered = False
        
        logger.info(f"Endpoint detector: {silence_duration_ms}ms silence, {min_utterance_ms}ms min utterance")
    
    def process_frame(self, is_speech: bool) -> bool:
        """
        Process a frame and check for endpoint.
        
        Args:
            is_speech: Whether current frame contains speech
            
        Returns:
            True if endpoint should be triggered
        """
        self._total_frames += 1
        
        if is_speech:
            self._silence_frames = 0
            self._speech_detected = True
        else:
            self._silence_frames += 1
        
        # Check endpoint conditions
        if (
            not self._endpoint_triggered and
            self._speech_detected and
            self._total_frames >= self.min_utterance_frames and
            self._silence_frames >= self.silence_frames_needed
        ):
            self._endpoint_triggered = True
            logger.debug(f"Endpoint triggered after {self._silence_frames} silence frames")
            return True
        
        return False
    
    def reset(self) -> None:
        """Reset endpoint detector state."""
        self._silence_frames = 0
        self._total_frames = 0
        self._speech_detected = False
        self._endpoint_triggered = False
    
    @property
    def has_speech(self) -> bool:
        """Check if any speech has been detected."""
        return self._speech_detected
    
    @property
    def endpoint_triggered(self) -> bool:
        """Check if endpoint has been triggered."""
        return self._endpoint_triggered