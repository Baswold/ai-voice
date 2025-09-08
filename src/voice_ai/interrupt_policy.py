"""Interrupt policy rules for AI proactive interruptions and end chat detection."""

import logging
import re
from typing import List, Dict, Any, Optional, NamedTuple
from dataclasses import dataclass
from enum import Enum

from .utils import now_ms

logger = logging.getLogger(__name__)


class InterruptType(Enum):
    """Types of interrupts the AI can perform."""
    NONE = "none"
    SAFETY_CORRECTION = "safety_correction"
    HELP_REQUEST = "help_request"
    LONG_MONOLOGUE = "long_monologue"
    WAKE_INTERRUPT = "wake_interrupt"
    END_CHAT = "end_chat"
    HOLD_REQUEST = "hold_request"


@dataclass
class InterruptDecision:
    """Decision about whether to interrupt and how."""
    should_interrupt: bool
    interrupt_type: InterruptType
    reason: str
    confidence: float = 0.0
    max_response_duration_ms: int = 2500


class TimingTracker:
    """Tracks timing information for interrupt decisions."""
    
    def __init__(self):
        self.session_start_ms = now_ms()
        self.last_speech_start_ms: Optional[int] = None
        self.last_speech_end_ms: Optional[int] = None
        self.current_utterance_start_ms: Optional[int] = None
        self.last_long_pause_ms: Optional[int] = None
        self.total_speech_time_ms = 0
        self.speech_segments: List[tuple] = []  # (start, end) pairs
    
    def start_speech(self) -> None:
        """Mark the start of a speech segment."""
        current_time = now_ms()
        self.current_utterance_start_ms = current_time
        self.last_speech_start_ms = current_time
    
    def end_speech(self) -> None:
        """Mark the end of a speech segment."""
        current_time = now_ms()
        self.last_speech_end_ms = current_time
        
        if self.current_utterance_start_ms:
            duration = current_time - self.current_utterance_start_ms
            self.total_speech_time_ms += duration
            self.speech_segments.append((self.current_utterance_start_ms, current_time))
            self.current_utterance_start_ms = None
    
    def mark_long_pause(self, pause_duration_ms: int) -> None:
        """Mark a significant pause in speech."""
        if pause_duration_ms >= 500:  # Only track meaningful pauses
            self.last_long_pause_ms = now_ms()
    
    def get_current_utterance_duration_ms(self) -> int:
        """Get duration of current ongoing utterance."""
        if self.current_utterance_start_ms:
            return now_ms() - self.current_utterance_start_ms
        return 0
    
    def get_time_since_last_pause_ms(self) -> int:
        """Get time since last long pause."""
        if self.last_long_pause_ms:
            return now_ms() - self.last_long_pause_ms
        return self.get_current_utterance_duration_ms()
    
    def reset_utterance(self) -> None:
        """Reset utterance tracking for new conversation turn."""
        if self.current_utterance_start_ms:
            self.end_speech()


class InterruptPolicy:
    """Policy engine for determining when AI should interrupt."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize interrupt policy.
        
        Args:
            config: Configuration dictionary with interrupt settings
        """
        interrupt_config = config.get("interrupts", {})
        
        self.enabled = interrupt_config.get("enable", True)
        self.interrupt_after_ms = interrupt_config.get("interrupt_after_ms", 18000)
        self.max_interrupt_speech_ms = interrupt_config.get("max_interrupt_speech_ms", 2500)
        self.long_pause_ms = config.get("vad", {}).get("long_pause_ms", 900)
        
        # Keywords for different interrupt types
        self.help_keywords = interrupt_config.get("keywords", ["help", "wait", "stop", "computer"])
        self.wake_keywords = interrupt_config.get("wake_keywords", ["computer", "ai", "assistant"])
        self.end_chat_keywords = config.get("session", {}).get(
            "end_chat_keywords", 
            ["end chat", "we're done", "stop listening", "that's all", "goodbye"]
        )
        self.hold_keywords = config.get("waiting", {}).get(
            "hold_keywords",
            ["hold on", "one minute", "stand by", "wait please", "give me a moment"]
        )
        
        # Safety patterns (high-risk misconceptions)
        self.safety_patterns = [
            r"mix.*bleach.*vinegar",
            r"bleach.*ammonia",
            r"hydrogen peroxide.*vinegar",
            r"raw.*chicken.*safe",
            r"expired.*medicine.*fine",
        ]
        
        self.timing_tracker = TimingTracker()
        
        logger.info(f"Interrupt policy initialized: enabled={self.enabled}, "
                   f"interrupt_after={self.interrupt_after_ms}ms")
    
    def should_interrupt(
        self,
        transcript_parts: List[str],
        is_user_speaking: bool,
        context: Dict[str, Any]
    ) -> InterruptDecision:
        """
        Determine if AI should interrupt based on current state.
        
        Args:
            transcript_parts: List of recent transcript segments
            is_user_speaking: Whether user is currently speaking
            context: Additional context information
            
        Returns:
            InterruptDecision with details about whether to interrupt
        """
        if not self.enabled:
            return InterruptDecision(False, InterruptType.NONE, "Interrupts disabled")
        
        # Update timing based on speech state
        if is_user_speaking and not self.timing_tracker.current_utterance_start_ms:
            self.timing_tracker.start_speech()
        elif not is_user_speaking and self.timing_tracker.current_utterance_start_ms:
            self.timing_tracker.end_speech()
        
        # Combine recent transcripts
        full_text = " ".join(transcript_parts).lower().strip()
        if not full_text:
            return InterruptDecision(False, InterruptType.NONE, "No text to analyze")
        
        # Check for end chat request
        end_chat_decision = self._check_end_chat(full_text)
        if end_chat_decision.should_interrupt:
            return end_chat_decision
        
        # Check for hold request
        hold_decision = self._check_hold_request(full_text)
        if hold_decision.should_interrupt:
            return hold_decision
        
        # Only interrupt while user is speaking for other types
        if not is_user_speaking:
            return InterruptDecision(False, InterruptType.NONE, "User not speaking")
        
        # Check safety concerns (highest priority)
        safety_decision = self._check_safety_correction(full_text)
        if safety_decision.should_interrupt:
            return safety_decision
        
        # Check for explicit help requests
        help_decision = self._check_help_request(full_text, context)
        if help_decision.should_interrupt:
            return help_decision
        
        # Check for wake interrupts
        wake_decision = self._check_wake_interrupt(full_text)
        if wake_decision.should_interrupt:
            return wake_decision
        
        # Check for long monologue
        monologue_decision = self._check_long_monologue(full_text)
        if monologue_decision.should_interrupt:
            return monologue_decision
        
        return InterruptDecision(False, InterruptType.NONE, "No interrupt conditions met")
    
    def _check_end_chat(self, text: str) -> InterruptDecision:
        """Check for end chat keywords."""
        for keyword in self.end_chat_keywords:
            if keyword.lower() in text:
                return InterruptDecision(
                    True,
                    InterruptType.END_CHAT,
                    f"End chat keyword detected: '{keyword}'",
                    confidence=0.9,
                    max_response_duration_ms=1000,  # Short farewell
                )
        
        return InterruptDecision(False, InterruptType.NONE, "No end chat keywords")
    
    def _check_hold_request(self, text: str) -> InterruptDecision:
        """Check for hold/wait requests."""
        for keyword in self.hold_keywords:
            if keyword.lower() in text:
                return InterruptDecision(
                    True,
                    InterruptType.HOLD_REQUEST,
                    f"Hold request detected: '{keyword}'",
                    confidence=0.8,
                    max_response_duration_ms=1500,  # Brief acknowledgment
                )
        
        return InterruptDecision(False, InterruptType.NONE, "No hold keywords")
    
    def _check_safety_correction(self, text: str) -> InterruptDecision:
        """Check for safety concerns requiring immediate correction."""
        for pattern in self.safety_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return InterruptDecision(
                    True,
                    InterruptType.SAFETY_CORRECTION,
                    f"Safety concern detected: {pattern}",
                    confidence=0.95,
                    max_response_duration_ms=self.max_interrupt_speech_ms,
                )
        
        return InterruptDecision(False, InterruptType.NONE, "No safety concerns")
    
    def _check_help_request(self, text: str, context: Dict[str, Any]) -> InterruptDecision:
        """Check for explicit help requests."""
        help_indicators = [
            "help me",
            "can you help",
            "i need help",
            "what should i",
            "how do i",
            "i don't know",
            "i'm stuck",
            "confused",
        ]
        
        # Direct keyword matches
        for keyword in self.help_keywords:
            if keyword.lower() in text:
                return InterruptDecision(
                    True,
                    InterruptType.HELP_REQUEST,
                    f"Help keyword detected: '{keyword}'",
                    confidence=0.8,
                    max_response_duration_ms=self.max_interrupt_speech_ms,
                )
        
        # Help phrase indicators
        for indicator in help_indicators:
            if indicator in text:
                return InterruptDecision(
                    True,
                    InterruptType.HELP_REQUEST,
                    f"Help request detected: '{indicator}'",
                    confidence=0.7,
                    max_response_duration_ms=self.max_interrupt_speech_ms,
                )
        
        return InterruptDecision(False, InterruptType.NONE, "No help requests")
    
    def _check_wake_interrupt(self, text: str) -> InterruptDecision:
        """Check for wake words followed by pause."""
        for wake_word in self.wake_keywords:
            # Look for wake word followed by brief pause pattern
            pattern = rf"\b{re.escape(wake_word.lower())}\b.*"
            if re.search(pattern, text):
                # Check if there's been a pause after the wake word
                # This is a simplified check - in practice, you'd analyze speech timing
                if "..." in text or len(text.split()) < 5:  # Brief utterance
                    return InterruptDecision(
                        True,
                        InterruptType.WAKE_INTERRUPT,
                        f"Wake interrupt: '{wake_word}'",
                        confidence=0.6,
                        max_response_duration_ms=self.max_interrupt_speech_ms,
                    )
        
        return InterruptDecision(False, InterruptType.NONE, "No wake interrupts")
    
    def _check_long_monologue(self, text: str) -> InterruptDecision:
        """Check for extended speech without natural pauses."""
        current_duration = self.timing_tracker.get_current_utterance_duration_ms()
        time_since_pause = self.timing_tracker.get_time_since_last_pause_ms()
        
        # Check if user has been speaking for a long time without meaningful pauses
        if (current_duration >= self.interrupt_after_ms and
            time_since_pause >= self.long_pause_ms):
            
            # Additional check: make sure it's actually a monologue, not dialog
            sentence_count = len([s for s in text.split('.') if s.strip()])
            
            if sentence_count >= 3:  # Multiple sentences suggest monologue
                return InterruptDecision(
                    True,
                    InterruptType.LONG_MONOLOGUE,
                    f"Long monologue: {current_duration}ms without {self.long_pause_ms}ms pause",
                    confidence=0.5,
                    max_response_duration_ms=1500,  # Brief check-in
                )
        
        return InterruptDecision(False, InterruptType.NONE, "Not a long monologue")
    
    def should_wait_silently(
        self,
        transcript_parts: List[str],
        context: Dict[str, Any]
    ) -> bool:
        """
        Determine if AI should wait silently instead of responding.
        
        Args:
            transcript_parts: Recent transcript segments
            context: Context information
            
        Returns:
            True if AI should enter WAITING state
        """
        if not transcript_parts:
            return False
        
        full_text = " ".join(transcript_parts).lower().strip()
        
        # Indicators that user wants AI to wait
        wait_indicators = [
            "let me think",
            "give me a second",
            "hold that thought",
            "i'm thinking",
            "just a moment",
            "working on",
            "reading",
            "looking at",
        ]
        
        for indicator in wait_indicators:
            if indicator in full_text:
                logger.debug(f"Wait indicator detected: '{indicator}'")
                return True
        
        # Check for task-focused speech patterns
        task_patterns = [
            r"typing",
            r"writing",
            r"coding",
            r"debugging",
            r"fixing",
            r"installing",
            r"downloading",
        ]
        
        for pattern in task_patterns:
            if re.search(pattern, full_text, re.IGNORECASE):
                logger.debug(f"Task pattern detected: '{pattern}'")
                return True
        
        return False
    
    def should_resume_from_waiting(
        self,
        transcript_parts: List[str],
        wait_duration_ms: int,
        context: Dict[str, Any]
    ) -> bool:
        """
        Determine if AI should resume from WAITING state.
        
        Args:
            transcript_parts: Recent transcript segments
            wait_duration_ms: How long AI has been waiting
            context: Context information
            
        Returns:
            True if AI should exit WAITING state
        """
        if not transcript_parts:
            return False
        
        full_text = " ".join(transcript_parts).lower().strip()
        
        # Resume keywords
        resume_keywords = [
            "ok resume",
            "continue",
            "your turn",
            "go ahead",
            "what do you think",
            "any thoughts",
            "done",
            "finished",
        ]
        
        for keyword in resume_keywords:
            if keyword in full_text:
                logger.debug(f"Resume keyword detected: '{keyword}'")
                return True
        
        # Check for questions directed at AI
        question_patterns = [
            r"\?",
            r"what.*think",
            r"how.*look",
            r"does.*work",
            r"can.*help",
        ]
        
        for pattern in question_patterns:
            if re.search(pattern, full_text, re.IGNORECASE):
                logger.debug(f"Question pattern detected: '{pattern}'")
                return True
        
        # Auto-resume after very long wait (30+ minutes)
        if wait_duration_ms > 1800000:  # 30 minutes
            logger.info("Auto-resuming after long wait")
            return True
        
        return False
    
    def reset_session(self) -> None:
        """Reset policy state for new session."""
        self.timing_tracker = TimingTracker()
        logger.debug("Interrupt policy reset for new session")
    
    def update_timing(self, pause_duration_ms: int) -> None:
        """Update timing information with detected pause."""
        self.timing_tracker.mark_long_pause(pause_duration_ms)
    
    def get_interrupt_response_prompt(self, interrupt_type: InterruptType) -> str:
        """Get appropriate prompt for interrupt response."""
        prompts = {
            InterruptType.SAFETY_CORRECTION: (
                "URGENT SAFETY CONCERN: The user mentioned something potentially dangerous. "
                "Provide a brief, clear correction and warning. Stay under 2.5 seconds."
            ),
            InterruptType.HELP_REQUEST: (
                "The user is asking for help. Provide a concise, helpful response. "
                "Offer to elaborate if needed. Stay under 2.5 seconds."
            ),
            InterruptType.LONG_MONOLOGUE: (
                "The user has been speaking for a while. Provide a brief, encouraging "
                "check-in like 'Want me to jump in?' or 'Should I add something?' "
                "Stay under 1.5 seconds."
            ),
            InterruptType.WAKE_INTERRUPT: (
                "The user said a wake word and paused. Provide a brief acknowledgment "
                "and ask how you can help. Stay under 2 seconds."
            ),
            InterruptType.HOLD_REQUEST: (
                "The user asked you to wait. Acknowledge briefly with something like "
                "'Sure, take your time' and then stay quiet. Stay under 1.5 seconds."
            ),
            InterruptType.END_CHAT: (
                "The user wants to end the conversation. Provide a brief, friendly "
                "farewell. Stay under 1 second."
            ),
        }
        
        return prompts.get(interrupt_type, "Provide a brief, helpful response.")