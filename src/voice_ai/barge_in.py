"""Core state machine with full-duplex barge-in logic."""

import asyncio
import logging
from typing import Dict, Any, Optional, List
from enum import Enum
from dataclasses import dataclass
import time

from .audio_io import AudioInput, AudioOutput
from .vad import VadGate, BargeinDetector
from .stt import StreamingSTT, EndpointDetector
from .llm import LLMClient
from .tts import TTS
from .interrupt_policy import InterruptPolicy, InterruptDecision, InterruptType
from .conversation import ConversationManager
from .session import SessionManager
from .utils import Timer, now_ms

logger = logging.getLogger(__name__)


class ConversationState(Enum):
    """States of the conversation state machine."""
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking" 
    SPEAKING = "speaking"
    WAITING = "waiting"


@dataclass
class StateTransition:
    """Represents a state transition."""
    from_state: ConversationState
    to_state: ConversationState
    reason: str
    timestamp: int
    metadata: Dict[str, Any] = None


class ConversationLoop:
    """Main conversation state machine with full-duplex barge-in."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize conversation loop.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
        # State management
        self.current_state = ConversationState.IDLE
        self.previous_state = ConversationState.IDLE
        self.state_start_time = now_ms()
        self.transition_history: List[StateTransition] = []
        
        # Core components
        self.audio_input: Optional[AudioInput] = None
        self.audio_output: Optional[AudioOutput] = None
        self.vad: Optional[VadGate] = None
        self.barge_in_detector: Optional[BargeinDetector] = None
        self.stt: Optional[StreamingSTT] = None
        self.llm: Optional[LLMClient] = None
        self.tts: Optional[TTS] = None
        self.endpoint_detector: Optional[EndpointDetector] = None
        self.interrupt_policy: Optional[InterruptPolicy] = None
        self.conversation_manager: Optional[ConversationManager] = None
        self.session_manager: Optional[SessionManager] = None
        
        # Loop control
        self.running = False
        self.paused = False
        self.muted = False
        
        # Current processing state
        self.current_transcript_parts: List[str] = []
        self.current_full_transcript = ""
        self.processing_interrupt = False
        self.wait_start_time: Optional[int] = None
        
        # Tasks
        self.main_task: Optional[asyncio.Task] = None
        self.audio_processing_task: Optional[asyncio.Task] = None
        self.barge_in_monitoring_task: Optional[asyncio.Task] = None
        self.stt_processing_task: Optional[asyncio.Task] = None
        
        # Performance tracking
        self.stats = {
            "state_changes": 0,
            "barge_in_events": 0,
            "interrupts_triggered": 0,
            "total_response_time_ms": 0,
            "total_responses": 0,
        }
        
        logger.info("Conversation loop initialized")
    
    async def initialize_components(self) -> None:
        """Initialize all components."""
        try:
            # Audio I/O
            audio_config = self.config.get("audio", {})
            self.audio_input = AudioInput(
                sample_rate=audio_config.get("sample_rate", 16000),
                frame_ms=audio_config.get("frame_ms", 20),
                device=audio_config.get("input_device"),
            )
            self.audio_output = AudioOutput(
                sample_rate=audio_config.get("sample_rate", 16000),
                device=audio_config.get("output_device"),
            )
            
            # VAD
            vad_config = self.config.get("vad", {})
            self.vad = VadGate(
                sample_rate=audio_config.get("sample_rate", 16000),
                frame_duration_ms=audio_config.get("frame_ms", 20),
                aggressiveness=vad_config.get("aggressiveness", 2),
                min_speech_frames=vad_config.get("min_speech_frames", 3),
                min_silence_frames=vad_config.get("min_silence_frames", 8),
            )
            
            # Barge-in detector
            self.barge_in_detector = BargeinDetector(
                sample_rate=audio_config.get("sample_rate", 16000),
                frame_duration_ms=audio_config.get("frame_ms", 20),
                barge_in_threshold_ms=vad_config.get("barge_in_min_ms", 160),
            )
            
            # STT
            self.stt = StreamingSTT(
                model=self.config.get("stt", {}).get("model", "medium.en"),
                sample_rate=audio_config.get("sample_rate", 16000),
            )
            
            # Endpoint detector
            self.endpoint_detector = EndpointDetector(
                silence_duration_ms=vad_config.get("silence_ms_after_user", 650),
                min_utterance_ms=300,
                sample_rate=audio_config.get("sample_rate", 16000),
                frame_duration_ms=audio_config.get("frame_ms", 20),
            )
            
            # LLM
            from .llm import create_llm_client
            self.llm = create_llm_client(self.config)
            
            # TTS
            from .tts import create_tts_adapter
            self.tts = create_tts_adapter(self.config)
            
            # Interrupt policy
            self.interrupt_policy = InterruptPolicy(self.config)
            
            # Conversation manager
            self.conversation_manager = ConversationManager(self.config)
            
            # Session manager
            from .session import create_session_manager
            self.session_manager = create_session_manager(self.config)
            
            logger.info("All components initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise
    
    async def start(self) -> None:
        """Start the conversation loop."""
        if self.running:
            logger.warning("Conversation loop already running")
            return
        
        try:
            await self.initialize_components()
            
            # Start session
            if self.session_manager and self.conversation_manager:
                await self.session_manager.start_session(self.conversation_manager)
                self.session_manager.register_component("conversation_loop", self)
            
            # Start components
            await self.audio_input.start()
            await self.stt.start()
            
            self.running = True
            self._transition_to(ConversationState.LISTENING, "startup")
            
            # Start main tasks
            self.main_task = asyncio.create_task(self._main_loop())
            self.audio_processing_task = asyncio.create_task(self._audio_processing_loop())
            self.stt_processing_task = asyncio.create_task(self._stt_processing_loop())
            
            logger.info("Conversation loop started")
            
        except Exception as e:
            logger.error(f"Failed to start conversation loop: {e}")
            await self.stop()
            raise
    
    async def stop(self) -> None:
        """Stop the conversation loop."""
        if not self.running:
            return
        
        logger.info("Stopping conversation loop...")
        self.running = False
        
        # Cancel tasks
        for task in [self.main_task, self.audio_processing_task, 
                    self.barge_in_monitoring_task, self.stt_processing_task]:
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        
        # Stop components
        if self.tts:
            await self.tts.stop()
        if self.audio_output:
            await self.audio_output.stop()
        if self.stt:
            await self.stt.stop()
        if self.audio_input:
            await self.audio_input.stop()
        
        # Shutdown session
        if self.session_manager:
            await self.session_manager.shutdown()
        
        self._transition_to(ConversationState.IDLE, "shutdown")
        logger.info("Conversation loop stopped")
    
    def _transition_to(self, new_state: ConversationState, reason: str, metadata: Dict[str, Any] = None) -> None:
        """
        Transition to a new state.
        
        Args:
            new_state: The new state to transition to
            reason: Reason for the transition
            metadata: Additional metadata
        """
        if new_state == self.current_state:
            return
        
        old_state = self.current_state
        self.previous_state = old_state
        self.current_state = new_state
        
        # Record transition
        transition = StateTransition(
            from_state=old_state,
            to_state=new_state,
            reason=reason,
            timestamp=now_ms(),
            metadata=metadata or {}
        )
        self.transition_history.append(transition)
        self.stats["state_changes"] += 1
        
        # Update timing
        self.state_start_time = now_ms()
        
        # State-specific actions
        if new_state == ConversationState.WAITING:
            self.wait_start_time = now_ms()
        elif old_state == ConversationState.WAITING:
            self.wait_start_time = None
        
        logger.info(f"State transition: {old_state.value} -> {new_state.value} ({reason})")
    
    async def _main_loop(self) -> None:
        """Main state machine loop."""
        while self.running:
            try:
                if self.session_manager and self.session_manager.should_shutdown:
                    break
                
                # Check for state-specific timeouts and transitions
                await self._process_state_logic()
                
                # Small sleep to prevent busy waiting
                await asyncio.sleep(0.01)  # 10ms
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                await asyncio.sleep(0.1)
    
    async def _process_state_logic(self) -> None:
        """Process logic for current state."""
        if self.current_state == ConversationState.LISTENING:
            await self._handle_listening_state()
        elif self.current_state == ConversationState.THINKING:
            await self._handle_thinking_state()
        elif self.current_state == ConversationState.SPEAKING:
            await self._handle_speaking_state()
        elif self.current_state == ConversationState.WAITING:
            await self._handle_waiting_state()
    
    async def _handle_listening_state(self) -> None:
        """Handle LISTENING state logic."""
        # Check if we have a complete transcript to process
        if self.current_full_transcript.strip():
            # Check for interrupts
            if self.interrupt_policy:
                interrupt_decision = self.interrupt_policy.should_interrupt(
                    self.current_transcript_parts,
                    is_user_speaking=True,
                    context={}
                )
                
                if interrupt_decision.should_interrupt:
                    await self._handle_interrupt(interrupt_decision)
                    return
            
            # Check if endpoint was detected
            if self.endpoint_detector and self.endpoint_detector.endpoint_triggered:
                await self._process_user_input(self.current_full_transcript.strip())
                self._clear_transcript_state()
    
    async def _handle_thinking_state(self) -> None:
        """Handle THINKING state logic."""
        # This state is handled by the LLM processing task
        pass
    
    async def _handle_speaking_state(self) -> None:
        """Handle SPEAKING state logic."""
        # Check if TTS is still playing
        if self.tts and not self.tts.is_playing:
            # TTS finished, go back to listening
            self._transition_to(ConversationState.LISTENING, "tts_finished")
    
    async def _handle_waiting_state(self) -> None:
        """Handle WAITING state logic."""
        # Check for resume conditions
        if self.interrupt_policy and self.wait_start_time:
            wait_duration = now_ms() - self.wait_start_time
            
            should_resume = self.interrupt_policy.should_resume_from_waiting(
                self.current_transcript_parts,
                wait_duration,
                context={}
            )
            
            if should_resume:
                self._transition_to(ConversationState.LISTENING, "resume_from_waiting")
    
    async def _audio_processing_loop(self) -> None:
        """Process audio frames for VAD and STT."""
        if not self.audio_input or not self.vad:
            return
        
        async for frame in self.audio_input.read_frames():
            if not self.running:
                break
            
            try:
                # Skip if muted
                if self.muted:
                    continue
                
                # Process frame with VAD
                is_speech = self.vad.is_speech(frame)
                
                # Update endpoint detector
                if self.endpoint_detector:
                    endpoint_triggered = self.endpoint_detector.process_frame(is_speech)
                
                # Send to STT if in listening states
                if (self.current_state in [ConversationState.LISTENING, ConversationState.WAITING] 
                    and self.stt):
                    self.stt.push_audio(frame)
                
                # Handle barge-in detection during speaking
                if self.current_state == ConversationState.SPEAKING:
                    await self._process_barge_in_frame(frame)
                
            except Exception as e:
                logger.error(f"Error processing audio frame: {e}")
    
    async def _process_barge_in_frame(self, frame) -> None:
        """Process frame for barge-in detection during speaking."""
        if not self.barge_in_detector:
            return
        
        barge_in_triggered = self.barge_in_detector.process_frame(frame)
        
        if barge_in_triggered:
            logger.info("Barge-in detected!")
            self.stats["barge_in_events"] += 1
            
            # Stop TTS immediately
            if self.tts:
                await self.tts.stop()
            
            # Reset STT and endpoint detector
            if self.stt:
                self.stt.reset()
            if self.endpoint_detector:
                self.endpoint_detector.reset()
            if self.barge_in_detector:
                self.barge_in_detector.reset()
            
            # Clear transcript state
            self._clear_transcript_state()
            
            # Transition to listening
            self._transition_to(
                ConversationState.LISTENING, 
                "barge_in", 
                {"barge_in_occurred": True}
            )
    
    async def _stt_processing_loop(self) -> None:
        """Process STT results."""
        if not self.stt:
            return
        
        async for result in self.stt.iter_partials():
            if not self.running:
                break
            
            try:
                transcript = result.get("transcript", "").strip()
                if transcript:
                    self.current_transcript_parts.append(transcript)
                    
                    # Update full transcript (keep recent parts)
                    recent_parts = self.current_transcript_parts[-10:]
                    self.current_full_transcript = " ".join(recent_parts)
                    
                    logger.debug(f"STT partial: {transcript[:50]}...")
                
            except Exception as e:
                logger.error(f"Error processing STT result: {e}")
    
    async def _handle_interrupt(self, interrupt_decision: InterruptDecision) -> None:
        """Handle an interrupt decision."""
        logger.info(f"Processing interrupt: {interrupt_decision.interrupt_type.value} - {interrupt_decision.reason}")
        self.stats["interrupts_triggered"] += 1
        
        if interrupt_decision.interrupt_type == InterruptType.END_CHAT:
            if self.session_manager:
                await self.session_manager.end_chat("voice_command")
            return
        
        elif interrupt_decision.interrupt_type == InterruptType.HOLD_REQUEST:
            self._transition_to(ConversationState.WAITING, "hold_request")
            
            # Brief acknowledgment
            if self.tts and self.conversation_manager:
                response = "Sure, take your time."
                self.conversation_manager.add_assistant_turn(
                    response, 
                    turn_type="interrupt",
                    metadata={"interrupt_type": interrupt_decision.interrupt_type.value}
                )
                await self.tts.play_async(response)
            return
        
        # For other interrupts, generate response
        self.processing_interrupt = True
        await self._generate_interrupt_response(interrupt_decision)
    
    async def _generate_interrupt_response(self, interrupt_decision: InterruptDecision) -> None:
        """Generate and speak an interrupt response."""
        if not self.llm or not self.conversation_manager:
            return
        
        try:
            timer = Timer().start()
            
            # Build messages for interrupt context
            messages = self.conversation_manager.build_messages_for_llm(
                interrupt_type=interrupt_decision.interrupt_type,
                context={"interrupt_reason": interrupt_decision.reason}
            )
            
            # Generate response
            response = await self.llm.generate(
                messages,
                temperature=0.3,  # Lower temperature for interrupts
                max_tokens=50,    # Shorter responses for interrupts
            )
            
            if response.strip():
                # Add to conversation
                self.conversation_manager.add_assistant_turn(
                    response,
                    turn_type="interrupt",
                    metadata={
                        "interrupt_type": interrupt_decision.interrupt_type.value,
                        "interrupt_reason": interrupt_decision.reason
                    }
                )
                
                # Speak response
                if self.tts:
                    await self.tts.play_async(response)
                
                elapsed = timer.stop()
                logger.info(f"Interrupt response generated in {elapsed:.2f}s")
            
        except Exception as e:
            logger.error(f"Error generating interrupt response: {e}")
        
        finally:
            self.processing_interrupt = False
            
            # Return to listening after brief pause
            await asyncio.sleep(0.5)
            self._transition_to(ConversationState.LISTENING, "interrupt_complete")
    
    async def _process_user_input(self, transcript: str) -> None:
        """Process complete user input."""
        if not transcript.strip() or not self.conversation_manager:
            return
        
        logger.info(f"Processing user input: {transcript[:100]}...")
        
        # Add to conversation
        self.conversation_manager.add_user_turn(transcript)
        
        # Transition to thinking
        self._transition_to(ConversationState.THINKING, "user_input_complete")
        
        # Generate response
        await self._generate_response()
    
    async def _generate_response(self) -> None:
        """Generate and speak AI response."""
        if not self.llm or not self.conversation_manager or not self.tts:
            self._transition_to(ConversationState.LISTENING, "no_response_components")
            return
        
        try:
            timer = Timer().start()
            
            # Build messages
            in_waiting_mode = self.previous_state == ConversationState.WAITING
            messages = self.conversation_manager.build_messages_for_llm(
                in_waiting_mode=in_waiting_mode
            )
            
            # Generate response
            response = await self.llm.generate(
                messages,
                temperature=self.config.get("llm", {}).get("temperature", 0.6),
                max_tokens=self.config.get("llm", {}).get("max_tokens", 400),
            )
            
            if response.strip():
                # Add to conversation
                self.conversation_manager.add_assistant_turn(response)
                
                # Transition to speaking
                self._transition_to(ConversationState.SPEAKING, "response_generated")
                
                # Speak response
                await self.tts.play_async(response)
                
                # Update stats
                elapsed = timer.stop()
                self.stats["total_response_time_ms"] += int(elapsed * 1000)
                self.stats["total_responses"] += 1
                
                logger.info(f"Response generated and spoken in {elapsed:.2f}s")
            else:
                # No response, go back to listening
                self._transition_to(ConversationState.LISTENING, "empty_response")
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            self._transition_to(ConversationState.LISTENING, "response_error")
    
    def _clear_transcript_state(self) -> None:
        """Clear current transcript state."""
        self.current_transcript_parts.clear()
        self.current_full_transcript = ""
        if self.endpoint_detector:
            self.endpoint_detector.reset()
    
    # Control methods
    
    def toggle_mute(self) -> bool:
        """Toggle mute state."""
        self.muted = not self.muted
        logger.info(f"Microphone {'muted' if self.muted else 'unmuted'}")
        return self.muted
    
    async def stop_tts(self) -> None:
        """Stop current TTS playback."""
        if self.tts:
            await self.tts.stop()
        if self.current_state == ConversationState.SPEAKING:
            self._transition_to(ConversationState.LISTENING, "tts_stopped_manually")
    
    def reset_state(self) -> None:
        """Reset conversation state."""
        logger.info("Resetting conversation state")
        
        # Reset components
        if self.interrupt_policy:
            self.interrupt_policy.reset_session()
        if self.conversation_manager:
            self.conversation_manager.reset_conversation()
        
        # Clear state
        self._clear_transcript_state()
        self.processing_interrupt = False
        self.wait_start_time = None
        
        # Transition to listening
        self._transition_to(ConversationState.LISTENING, "manual_reset")
    
    async def process_typed_input(self, text: str) -> None:
        """Process typed input from UI."""
        if not text.strip():
            return
        
        logger.info(f"Processing typed input: {text[:50]}...")
        
        if self.conversation_manager:
            self.conversation_manager.add_user_turn(text, turn_type="typed")
        
        # Stop any current TTS
        await self.stop_tts()
        
        # Generate response
        self._transition_to(ConversationState.THINKING, "typed_input")
        await self._generate_response()
    
    # Status methods
    
    def get_status(self) -> Dict[str, Any]:
        """Get current status information."""
        status = {
            "state": self.current_state.value,
            "running": self.running,
            "muted": self.muted,
            "stats": self.stats.copy(),
            "state_duration_ms": now_ms() - self.state_start_time,
        }
        
        if self.wait_start_time:
            status["wait_duration_ms"] = now_ms() - self.wait_start_time
        
        if self.vad:
            status["vad"] = self.vad.get_stats()
        
        if self.conversation_manager:
            status["conversation"] = self.conversation_manager.get_conversation_summary()
        
        return status