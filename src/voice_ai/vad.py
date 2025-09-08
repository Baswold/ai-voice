"""Voice Activity Detection using WebRTC VAD with energy fallback."""

import logging
from typing import Optional
from collections import deque

import numpy as np

try:
    import webrtcvad
    HAS_WEBRTC_VAD = True
except ImportError:
    HAS_WEBRTC_VAD = False
    webrtcvad = None

logger = logging.getLogger(__name__)


class VadGate:
    """Voice Activity Detection gate with WebRTC VAD and energy fallback."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 20,
        aggressiveness: int = 2,
        energy_threshold: float = 0.01,
        min_speech_frames: int = 3,
        min_silence_frames: int = 8,
    ):
        """
        Initialize VAD gate.
        
        Args:
            sample_rate: Audio sample rate (8000, 16000, 32000, 48000 for WebRTC)
            frame_duration_ms: Frame duration in ms (10, 20, 30 for WebRTC)
            aggressiveness: WebRTC VAD aggressiveness (0-3, 3 most aggressive)
            energy_threshold: Fallback energy threshold for speech detection
            min_speech_frames: Minimum consecutive frames to trigger speech
            min_silence_frames: Minimum consecutive frames to trigger silence
        """
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.aggressiveness = aggressiveness
        self.energy_threshold = energy_threshold
        self.min_speech_frames = min_speech_frames
        self.min_silence_frames = min_silence_frames
        
        # Validate WebRTC VAD parameters
        self._webrtc_vad: Optional[webrtcvad.Vad] = None
        if HAS_WEBRTC_VAD and self._is_webrtc_compatible():
            try:
                self._webrtc_vad = webrtcvad.Vad(aggressiveness)
                logger.info(f"WebRTC VAD initialized (aggressiveness={aggressiveness})")
            except Exception as e:
                logger.warning(f"WebRTC VAD initialization failed: {e}")
                self._webrtc_vad = None
        
        if not self._webrtc_vad:
            logger.info("Using energy-based VAD fallback")
        
        # Frame tracking
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self._speech_frames = deque(maxlen=max(min_speech_frames, min_silence_frames) * 2)
        self._current_state = False  # False = silence, True = speech
        self._speech_count = 0
        self._silence_count = 0
        
        # Energy calculation state
        self._energy_history = deque(maxlen=50)  # For adaptive threshold
    
    def _is_webrtc_compatible(self) -> bool:
        """Check if parameters are compatible with WebRTC VAD."""
        valid_rates = [8000, 16000, 32000, 48000]
        valid_durations = [10, 20, 30]
        return (
            self.sample_rate in valid_rates and 
            self.frame_duration_ms in valid_durations
        )
    
    def _calculate_energy(self, frame: np.ndarray) -> float:
        """Calculate RMS energy of audio frame."""
        if len(frame) == 0:
            return 0.0
        return float(np.sqrt(np.mean(frame ** 2)))
    
    def _webrtc_is_speech(self, frame: np.ndarray) -> bool:
        """Use WebRTC VAD to detect speech in frame."""
        if not self._webrtc_vad:
            return False
        
        # Convert float32 to int16 for WebRTC VAD
        if frame.dtype == np.float32:
            frame_int16 = (frame * 32767).astype(np.int16)
        else:
            frame_int16 = frame.astype(np.int16)
        
        try:
            # WebRTC VAD expects bytes
            frame_bytes = frame_int16.tobytes()
            return self._webrtc_vad.is_speech(frame_bytes, self.sample_rate)
        except Exception as e:
            logger.warning(f"WebRTC VAD error: {e}")
            return False
    
    def _energy_is_speech(self, frame: np.ndarray) -> bool:
        """Use energy-based detection as fallback."""
        energy = self._calculate_energy(frame)
        self._energy_history.append(energy)
        
        # Adaptive threshold based on recent energy history
        if len(self._energy_history) >= 10:
            recent_energies = list(self._energy_history)[-10:]
            background_energy = np.median(recent_energies)
            adaptive_threshold = max(self.energy_threshold, background_energy * 2.5)
        else:
            adaptive_threshold = self.energy_threshold
        
        return energy > adaptive_threshold
    
    def is_speech(self, frame: np.ndarray) -> bool:
        """
        Detect if frame contains speech.
        
        Args:
            frame: Audio frame as numpy array
            
        Returns:
            True if frame is classified as speech
        """
        if len(frame) != self.frame_size:
            # Pad or truncate to expected frame size
            if len(frame) < self.frame_size:
                frame = np.pad(frame, (0, self.frame_size - len(frame)))
            else:
                frame = frame[:self.frame_size]
        
        # Primary VAD decision
        if self._webrtc_vad:
            is_voice = self._webrtc_vad_is_speech(frame)
        else:
            is_voice = self._energy_is_speech(frame)
        
        # Store decision in history
        self._speech_frames.append(is_voice)
        
        # State machine with hysteresis
        if is_voice:
            self._speech_count += 1
            self._silence_count = 0
        else:
            self._speech_count = 0
            self._silence_count += 1
        
        # State transitions
        if not self._current_state and self._speech_count >= self.min_speech_frames:
            # Transition to speech
            self._current_state = True
            logger.debug("VAD: Silence -> Speech")
        elif self._current_state and self._silence_count >= self.min_silence_frames:
            # Transition to silence
            self._current_state = False
            logger.debug("VAD: Speech -> Silence")
        
        return self._current_state
    
    def _webrtc_vad_is_speech(self, frame: np.ndarray) -> bool:
        """Wrapper for WebRTC VAD with error handling."""
        try:
            return self._webrtc_is_speech(frame)
        except Exception as e:
            logger.warning(f"WebRTC VAD failed, falling back to energy: {e}")
            self._webrtc_vad = None  # Disable WebRTC VAD on error
            return self._energy_is_speech(frame)
    
    def reset(self) -> None:
        """Reset VAD state."""
        self._speech_frames.clear()
        self._current_state = False
        self._speech_count = 0
        self._silence_count = 0
        self._energy_history.clear()
        logger.debug("VAD state reset")
    
    @property
    def current_state(self) -> bool:
        """Get current VAD state (True=speech, False=silence)."""
        return self._current_state
    
    @property
    def is_webrtc_available(self) -> bool:
        """Check if WebRTC VAD is available and working."""
        return self._webrtc_vad is not None
    
    def get_stats(self) -> dict:
        """Get VAD statistics for debugging."""
        recent_frames = list(self._speech_frames)[-10:] if self._speech_frames else []
        recent_energy = list(self._energy_history)[-5:] if self._energy_history else []
        
        return {
            "current_state": self._current_state,
            "speech_count": self._speech_count,
            "silence_count": self._silence_count,
            "recent_frames": recent_frames,
            "recent_energy": recent_energy,
            "webrtc_available": self.is_webrtc_available,
            "frame_size": self.frame_size,
        }


class BargeinDetector:
    """Specialized VAD for detecting barge-in events during TTS playback."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 20,
        barge_in_threshold_ms: int = 160,
        aggressiveness: int = 3,  # More aggressive for barge-in
    ):
        """
        Initialize barge-in detector.
        
        Args:
            sample_rate: Audio sample rate
            frame_duration_ms: Frame duration in ms
            barge_in_threshold_ms: Min speech duration to trigger barge-in
            aggressiveness: VAD aggressiveness level
        """
        self.barge_in_threshold_ms = barge_in_threshold_ms
        self.frames_needed = max(1, int(barge_in_threshold_ms / frame_duration_ms))
        
        # Create more aggressive VAD for barge-in
        self.vad = VadGate(
            sample_rate=sample_rate,
            frame_duration_ms=frame_duration_ms,
            aggressiveness=aggressiveness,
            min_speech_frames=self.frames_needed,
            min_silence_frames=2,  # Quick transition back to silence
        )
        
        self._consecutive_speech_frames = 0
        self._barge_in_triggered = False
        
        logger.info(f"Barge-in detector: {barge_in_threshold_ms}ms threshold ({self.frames_needed} frames)")
    
    def process_frame(self, frame: np.ndarray) -> bool:
        """
        Process audio frame and check for barge-in.
        
        Args:
            frame: Audio frame
            
        Returns:
            True if barge-in should be triggered
        """
        is_speech = self.vad.is_speech(frame)
        
        if is_speech:
            self._consecutive_speech_frames += 1
        else:
            self._consecutive_speech_frames = 0
            self._barge_in_triggered = False
        
        # Trigger barge-in if we have enough consecutive speech frames
        if (
            not self._barge_in_triggered and 
            self._consecutive_speech_frames >= self.frames_needed
        ):
            self._barge_in_triggered = True
            logger.info(f"Barge-in triggered after {self._consecutive_speech_frames} frames")
            return True
        
        return False
    
    def reset(self) -> None:
        """Reset barge-in detector state."""
        self.vad.reset()
        self._consecutive_speech_frames = 0
        self._barge_in_triggered = False
    
    def get_stats(self) -> dict:
        """Get barge-in detector statistics."""
        stats = self.vad.get_stats()
        stats.update({
            "consecutive_speech_frames": self._consecutive_speech_frames,
            "frames_needed": self.frames_needed,
            "barge_in_triggered": self._barge_in_triggered,
        })
        return stats