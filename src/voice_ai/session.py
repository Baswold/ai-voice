"""Session management and graceful shutdown."""

import asyncio
import logging
import signal
import sys
from typing import Dict, Any, Optional, List, Callable
from pathlib import Path
import atexit

from .utils import ensure_directory, create_session_filename, now_ms
from .conversation import ConversationManager

logger = logging.getLogger(__name__)


class SessionManager:
    """Manages voice assistant session lifecycle and cleanup."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize session manager.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.session_config = config.get("session", {})
        
        # Session state
        self.session_id = f"session_{now_ms()}"
        self.session_active = False
        self.shutdown_event = asyncio.Event()
        self.cleanup_handlers: List[Callable] = []
        
        # Logging setup
        self.logs_dir = Path(self.session_config.get("logs_dir", "./logs"))
        self.save_logs = self.session_config.get("save_logs", True)
        self.log_file_path: Optional[Path] = None
        
        # Components to manage
        self.conversation_manager: Optional[ConversationManager] = None
        self.components: Dict[str, Any] = {}
        
        # Auto-save
        self.auto_save_interval_ms = self.session_config.get("auto_save_interval_ms", 300000)
        self.auto_save_task: Optional[asyncio.Task] = None
        self.last_save_time = 0
        
        # Signal handling
        self._setup_signal_handlers()
        
        logger.info(f"Session manager initialized: {self.session_id}")
    
    def _setup_signal_handlers(self) -> None:
        """Setup signal handlers for graceful shutdown."""
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}, initiating shutdown...")
            # Create task to handle shutdown
            if not self.shutdown_event.is_set():
                asyncio.create_task(self.shutdown())
        
        # Register signal handlers
        signal.signal(signal.SIGINT, signal_handler)   # Ctrl+C
        signal.signal(signal.SIGTERM, signal_handler)  # Termination
        
        # Register atexit handler
        atexit.register(self._emergency_cleanup)
    
    async def start_session(self, conversation_manager: ConversationManager) -> None:
        """
        Start a new session.
        
        Args:
            conversation_manager: The conversation manager to use
        """
        if self.session_active:
            logger.warning("Session already active")
            return
        
        self.conversation_manager = conversation_manager
        self.session_active = True
        
        # Setup logging
        if self.save_logs:
            self._setup_session_logging()
        
        # Start auto-save
        if self.auto_save_interval_ms > 0:
            self.auto_save_task = asyncio.create_task(self._auto_save_loop())
        
        logger.info(f"Session started: {self.session_id}")
    
    def _setup_session_logging(self) -> None:
        """Setup session-specific logging."""
        try:
            ensure_directory(self.logs_dir)
            filename = create_session_filename()
            self.log_file_path = self.logs_dir / filename
            
            # Create initial log entry
            with open(self.log_file_path, 'w') as f:
                f.write(f"Voice AI Session Log\n")
                f.write(f"Session ID: {self.session_id}\n")
                f.write(f"Started: {now_ms()}\n")
                f.write("=" * 50 + "\n\n")
            
            logger.info(f"Session logging to: {self.log_file_path}")
            
        except Exception as e:
            logger.error(f"Failed to setup session logging: {e}")
            self.log_file_path = None
    
    async def _auto_save_loop(self) -> None:
        """Auto-save conversation periodically."""
        while self.session_active and not self.shutdown_event.is_set():
            try:
                await asyncio.sleep(self.auto_save_interval_ms / 1000.0)
                
                if self.session_active:
                    await self.save_conversation()
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in auto-save loop: {e}")
    
    async def save_conversation(self, force: bool = False) -> bool:
        """
        Save current conversation to file.
        
        Args:
            force: Force save even if recently saved
            
        Returns:
            True if conversation was saved
        """
        if not self.conversation_manager or not self.save_logs:
            return False
        
        current_time = now_ms()
        
        # Check if we need to save (avoid too frequent saves)
        if not force and (current_time - self.last_save_time) < 30000:  # 30 seconds
            return False
        
        try:
            if self.log_file_path:
                # Export conversation to the log file
                self.conversation_manager.export_conversation(str(self.log_file_path))
                self.last_save_time = current_time
                logger.debug("Conversation saved")
                return True
            else:
                logger.warning("No log file path configured")
                return False
                
        except Exception as e:
            logger.error(f"Failed to save conversation: {e}")
            return False
    
    def register_component(self, name: str, component: Any) -> None:
        """
        Register a component for lifecycle management.
        
        Args:
            name: Component name
            component: Component instance
        """
        self.components[name] = component
        logger.debug(f"Registered component: {name}")
    
    def register_cleanup_handler(self, handler: Callable) -> None:
        """
        Register a cleanup handler.
        
        Args:
            handler: Function to call during cleanup
        """
        self.cleanup_handlers.append(handler)
        logger.debug("Registered cleanup handler")
    
    async def end_chat(self, reason: str = "user_request") -> None:
        """
        End the current chat session.
        
        Args:
            reason: Reason for ending the chat
        """
        if not self.session_active:
            return
        
        logger.info(f"Ending chat session: {reason}")
        
        # Add end message to conversation
        if self.conversation_manager:
            self.conversation_manager.add_assistant_turn(
                "Goodbye! Session ended.",
                turn_type="system",
                metadata={"end_reason": reason}
            )
        
        # Save final conversation state
        await self.save_conversation(force=True)
        
        # Signal shutdown
        self.shutdown_event.set()
    
    async def shutdown(self) -> None:
        """Gracefully shutdown the session."""
        if not self.session_active:
            return
        
        logger.info("Starting graceful shutdown...")
        self.session_active = False
        self.shutdown_event.set()
        
        # Cancel auto-save task
        if self.auto_save_task:
            self.auto_save_task.cancel()
            try:
                await self.auto_save_task
            except asyncio.CancelledError:
                pass
        
        # Save final state
        await self.save_conversation(force=True)
        
        # Run cleanup handlers
        await self._run_cleanup_handlers()
        
        # Cleanup components
        await self._cleanup_components()
        
        logger.info("Session shutdown complete")
    
    async def _run_cleanup_handlers(self) -> None:
        """Run all registered cleanup handlers."""
        for handler in self.cleanup_handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler()
                else:
                    handler()
            except Exception as e:
                logger.error(f"Error in cleanup handler: {e}")
    
    async def _cleanup_components(self) -> None:
        """Cleanup all registered components."""
        for name, component in self.components.items():
            try:
                if hasattr(component, 'stop'):
                    if asyncio.iscoroutinefunction(component.stop):
                        await component.stop()
                    else:
                        component.stop()
                elif hasattr(component, 'cleanup'):
                    if asyncio.iscoroutinefunction(component.cleanup):
                        await component.cleanup()
                    else:
                        component.cleanup()
                        
                logger.debug(f"Cleaned up component: {name}")
                
            except Exception as e:
                logger.error(f"Error cleaning up component {name}: {e}")
    
    def _emergency_cleanup(self) -> None:
        """Emergency cleanup for atexit handler (sync only)."""
        if not self.session_active:
            return
        
        try:
            logger.info("Emergency cleanup triggered")
            
            # Sync save if possible
            if self.conversation_manager and self.log_file_path:
                try:
                    self.conversation_manager.export_conversation(str(self.log_file_path))
                    logger.info("Emergency conversation save completed")
                except Exception as e:
                    logger.error(f"Emergency save failed: {e}")
            
            # Cleanup components (sync only)
            for name, component in self.components.items():
                try:
                    if hasattr(component, 'stop') and not asyncio.iscoroutinefunction(component.stop):
                        component.stop()
                    elif hasattr(component, 'cleanup') and not asyncio.iscoroutinefunction(component.cleanup):
                        component.cleanup()
                except Exception as e:
                    logger.error(f"Emergency cleanup error for {name}: {e}")
            
        except Exception as e:
            logger.error(f"Emergency cleanup failed: {e}")
    
    @property
    def is_active(self) -> bool:
        """Check if session is active."""
        return self.session_active
    
    @property
    def should_shutdown(self) -> bool:
        """Check if shutdown has been requested."""
        return self.shutdown_event.is_set()
    
    async def wait_for_shutdown(self) -> None:
        """Wait for shutdown signal."""
        await self.shutdown_event.wait()
    
    def get_session_info(self) -> Dict[str, Any]:
        """Get information about the current session."""
        info = {
            "session_id": self.session_id,
            "active": self.session_active,
            "log_file": str(self.log_file_path) if self.log_file_path else None,
            "components": list(self.components.keys()),
            "cleanup_handlers": len(self.cleanup_handlers),
        }
        
        if self.conversation_manager:
            info["conversation"] = self.conversation_manager.get_conversation_summary()
        
        return info
    
    def request_shutdown(self, reason: str = "manual") -> None:
        """Request shutdown (non-async)."""
        logger.info(f"Shutdown requested: {reason}")
        self.shutdown_event.set()


def create_session_manager(config: Dict[str, Any]) -> SessionManager:
    """Create and configure a session manager."""
    return SessionManager(config)