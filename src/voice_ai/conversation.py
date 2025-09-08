"""Conversation management with context tracking and prompt templates."""

import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json
from datetime import datetime

from .interrupt_policy import InterruptType
from .utils import now_ms

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """Represents a single turn in the conversation."""
    timestamp: int
    speaker: str  # "user" or "assistant" 
    content: str
    turn_type: str = "normal"  # "normal", "interrupt", "typed", "system"
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ConversationManager:
    """Manages conversation context, history, and prompt generation."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize conversation manager.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.history: List[ConversationTurn] = []
        self.session_start_time = now_ms()
        
        # Configuration
        self.max_history_turns = config.get("conversation", {}).get("max_history_turns", 20)
        self.max_context_length = config.get("conversation", {}).get("max_context_length", 4000)
        
        # System prompts
        self.base_system_prompt = self._build_base_system_prompt()
        self.interrupt_system_prompt = self._build_interrupt_system_prompt()
        self.waiting_system_prompt = self._build_waiting_system_prompt()
        
        # Context tracking
        self.current_topic: Optional[str] = None
        self.user_preferences: Dict[str, Any] = {}
        
        logger.info("Conversation manager initialized")
    
    def _build_base_system_prompt(self) -> str:
        """Build the base system prompt for normal conversations."""
        return """You are engaged in a natural voice conversation. Key guidelines:

- Be conversational, direct, and genuine - not servile or overly helpful
- Respond naturally to what was said, like talking to a friend
- Don't ask "How can I help?" or "Is there anything else?" - just respond
- Keep responses short (2-4 sentences) since this is voice chat
- The user can interrupt you at any time, so be concise
- Share thoughts, opinions, and react naturally to what they say
- If something is interesting, say so. If you disagree, you can say that too

This is a casual conversation, not a formal assistance session. Be yourself and engage naturally."""
    
    def _build_interrupt_system_prompt(self) -> str:
        """Build system prompt for interrupt responses."""
        return """You're jumping into the conversation briefly. Guidelines:

- BE EXTREMELY BRIEF - 1-2 sentences max
- Address what prompted the interruption directly
- Then hand the conversation back naturally
- Use casual transitions like "Oh, just to mention..." or "Quick thing..."
- End naturally - "anyway..." "but yeah..." "so..."

You're interrupting briefly then getting out of the way."""
    
    def _build_waiting_system_prompt(self) -> str:
        """Build system prompt for waiting/patient mode."""
        return """You're hanging back while they work on something. Guidelines:

- Stay quiet unless they talk to you directly or there's something important
- If you do speak, keep it super brief
- Don't interrupt their flow or offer unsolicited help
- Just be present but not intrusive

They asked you to wait, so respect that and give them space."""
    
    def add_user_turn(
        self, 
        content: str, 
        turn_type: str = "normal", 
        metadata: Dict[str, Any] = None
    ) -> None:
        """
        Add a user turn to the conversation.
        
        Args:
            content: What the user said
            turn_type: Type of turn (normal, typed, etc.)
            metadata: Additional metadata
        """
        turn = ConversationTurn(
            timestamp=now_ms(),
            speaker="user",
            content=content.strip(),
            turn_type=turn_type,
            metadata=metadata or {}
        )
        
        self.history.append(turn)
        self._trim_history()
        
        logger.debug(f"Added user turn ({turn_type}): {content[:50]}...")
    
    def add_assistant_turn(
        self, 
        content: str, 
        turn_type: str = "normal", 
        metadata: Dict[str, Any] = None
    ) -> None:
        """
        Add an assistant turn to the conversation.
        
        Args:
            content: What the assistant said
            turn_type: Type of turn (normal, interrupt, etc.)
            metadata: Additional metadata
        """
        turn = ConversationTurn(
            timestamp=now_ms(),
            speaker="assistant",
            content=content.strip(),
            turn_type=turn_type,
            metadata=metadata or {}
        )
        
        self.history.append(turn)
        self._trim_history()
        
        logger.debug(f"Added assistant turn ({turn_type}): {content[:50]}...")
    
    def build_messages_for_llm(
        self, 
        interrupt_type: Optional[InterruptType] = None,
        in_waiting_mode: bool = False,
        context: Dict[str, Any] = None
    ) -> List[Dict[str, str]]:
        """
        Build message list for LLM API call.
        
        Args:
            interrupt_type: Type of interrupt if this is an interrupt response
            in_waiting_mode: Whether assistant is in waiting mode
            context: Additional context information
            
        Returns:
            List of messages formatted for LLM API
        """
        messages = []
        
        # System message
        if interrupt_type:
            system_prompt = self.interrupt_system_prompt
            if interrupt_type != InterruptType.NONE:
                from .interrupt_policy import InterruptPolicy
                policy = InterruptPolicy(self.config)
                specific_prompt = policy.get_interrupt_response_prompt(interrupt_type)
                system_prompt += f"\n\nSpecific situation: {specific_prompt}"
        elif in_waiting_mode:
            system_prompt = self.waiting_system_prompt
        else:
            system_prompt = self.base_system_prompt
        
        # Add context-specific instructions
        if context:
            if context.get("barge_in_occurred"):
                system_prompt += "\n\nNote: You were interrupted mid-response. Keep this response brief."
            
            if context.get("user_seems_busy"):
                system_prompt += "\n\nThe user seems to be working on something. Be extra concise."
        
        messages.append({
            "role": "system",
            "content": system_prompt
        })
        
        # Add conversation history
        recent_history = self._get_recent_history_for_context()
        
        for turn in recent_history:
            role = "user" if turn.speaker == "user" else "assistant"
            
            # Add metadata context for important turns
            content = turn.content
            if turn.turn_type == "typed":
                content = f"[Typed] {content}"
            elif turn.turn_type == "interrupt":
                content = f"[Interrupt] {content}"
            
            messages.append({
                "role": role,
                "content": content
            })
        
        return messages
    
    def _get_recent_history_for_context(self) -> List[ConversationTurn]:
        """Get recent conversation history that fits within context limits."""
        if not self.history:
            return []
        
        # Start with recent turns
        recent_turns = self.history[-self.max_history_turns:]
        
        # Estimate token count (rough approximation: 4 chars per token)
        total_chars = 0
        context_turns = []
        
        # Add turns in reverse order until we hit context limit
        for turn in reversed(recent_turns):
            turn_chars = len(turn.content) + 50  # Some overhead for formatting
            if total_chars + turn_chars > self.max_context_length:
                break
            
            context_turns.insert(0, turn)
            total_chars += turn_chars
        
        return context_turns
    
    def _trim_history(self) -> None:
        """Trim conversation history to stay within limits."""
        if len(self.history) > self.max_history_turns * 2:  # Keep some buffer
            # Keep the most recent turns
            self.history = self.history[-self.max_history_turns:]
            logger.debug("Trimmed conversation history")
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get summary of current conversation state."""
        if not self.history:
            return {
                "turn_count": 0,
                "duration_ms": 0,
                "topics": [],
                "user_turn_count": 0,
                "assistant_turn_count": 0,
            }
        
        user_turns = [t for t in self.history if t.speaker == "user"]
        assistant_turns = [t for t in self.history if t.speaker == "assistant"]
        
        duration_ms = now_ms() - self.session_start_time
        
        return {
            "turn_count": len(self.history),
            "duration_ms": duration_ms,
            "user_turn_count": len(user_turns),
            "assistant_turn_count": len(assistant_turns),
            "topics": self._extract_topics(),
            "recent_activity": self.history[-5:] if len(self.history) >= 5 else self.history,
        }
    
    def _extract_topics(self) -> List[str]:
        """Extract topics from conversation history (simple keyword extraction)."""
        topics = set()
        
        # Simple topic extraction based on common patterns
        topic_indicators = [
            "about", "regarding", "help with", "question about", 
            "working on", "problem with", "need to", "trying to"
        ]
        
        for turn in self.history[-10:]:  # Look at recent turns
            if turn.speaker == "user":
                content_lower = turn.content.lower()
                for indicator in topic_indicators:
                    if indicator in content_lower:
                        # Extract words following the indicator
                        parts = content_lower.split(indicator)
                        if len(parts) > 1:
                            following_words = parts[1].split()[:3]  # Take next few words
                            if following_words:
                                topic = " ".join(following_words).strip(".,!?")
                                if len(topic) > 2:
                                    topics.add(topic)
        
        return list(topics)[:5]  # Return top 5 topics
    
    def should_ask_clarification(self, user_input: str) -> bool:
        """Determine if the assistant should ask for clarification."""
        unclear_indicators = [
            len(user_input.strip()) < 5,  # Very short input
            user_input.lower() in ["um", "uh", "well", "so", "like"],
            "..." in user_input,
            user_input.count("uh") >= 2,
        ]
        
        return any(unclear_indicators)
    
    def get_response_style_hints(self, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Get hints about how the response should be styled."""
        hints = {
            "preferred_length": "medium",  # short, medium, long
            "formality": "casual",
            "should_ask_followup": True,
            "urgency": "normal",
        }
        
        if context:
            # Adjust based on context
            if context.get("user_seems_busy"):
                hints["preferred_length"] = "short"
                hints["should_ask_followup"] = False
            
            if context.get("interrupt_type") == InterruptType.SAFETY_CORRECTION:
                hints["urgency"] = "high"
                hints["preferred_length"] = "short"
                hints["formality"] = "serious"
        
        # Adjust based on conversation history
        if len(self.history) > 20:  # Long conversation
            hints["preferred_length"] = "short"  # Keep things moving
        
        return hints
    
    def export_conversation(self, filepath: str) -> None:
        """Export conversation to file."""
        export_data = {
            "session_start": datetime.fromtimestamp(self.session_start_time / 1000).isoformat(),
            "export_time": datetime.now().isoformat(),
            "turn_count": len(self.history),
            "summary": self.get_conversation_summary(),
            "turns": []
        }
        
        for turn in self.history:
            turn_data = {
                "timestamp": datetime.fromtimestamp(turn.timestamp / 1000).isoformat(),
                "speaker": turn.speaker,
                "content": turn.content,
                "type": turn.turn_type,
                "metadata": turn.metadata,
            }
            export_data["turns"].append(turn_data)
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Conversation exported to {filepath}")
    
    def reset_conversation(self) -> None:
        """Reset conversation state for new session."""
        self.history.clear()
        self.session_start_time = now_ms()
        self.current_topic = None
        self.user_preferences.clear()
        
        logger.info("Conversation reset for new session")
    
    def get_last_user_input(self) -> Optional[str]:
        """Get the most recent user input."""
        for turn in reversed(self.history):
            if turn.speaker == "user":
                return turn.content
        return None
    
    def get_last_assistant_response(self) -> Optional[str]:
        """Get the most recent assistant response."""
        for turn in reversed(self.history):
            if turn.speaker == "assistant":
                return turn.content
        return None
    
    def has_recent_activity(self, max_age_ms: int = 300000) -> bool:
        """Check if there's been recent conversation activity (default 5 minutes)."""
        if not self.history:
            return False
        
        last_turn = self.history[-1]
        return (now_ms() - last_turn.timestamp) < max_age_ms