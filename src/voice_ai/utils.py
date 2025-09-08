"""Utility functions and helpers."""

import asyncio
import logging
import time
import re
from typing import Any, Dict, List, Optional, Union
from pathlib import Path

import yaml
import numpy as np


def now_ms() -> int:
    """Get current time in milliseconds."""
    return int(time.time() * 1000)


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Setup structured logging."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)
    root_logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        file_handler.setLevel(log_level)
        root_logger.addHandler(file_handler)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Apply environment variable overrides
    config = _apply_env_overrides(config)
    
    return config


def _apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """Apply environment variable overrides to config."""
    import os
    
    # Map of env vars to config paths
    env_mappings = {
        'LLM_BASE_URL': ['llm', 'base_url'],
        'LLM_API_KEY': ['llm', 'api_key'],
        'LLM_MODEL': ['llm', 'model'],
        'TTS_VOICE': ['tts', 'voice'],
        'AUDIO_INPUT_DEVICE': ['audio', 'input_device'],
        'AUDIO_OUTPUT_DEVICE': ['audio', 'output_device'],
    }
    
    for env_var, config_path in env_mappings.items():
        env_value = os.getenv(env_var)
        if env_value:
            # Navigate to the config location
            current = config
            for key in config_path[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            
            # Set the value
            current[config_path[-1]] = env_value
    
    return config


def split_sentences(text: str) -> List[str]:
    """Split text into sentences for chunked TTS."""
    if not text.strip():
        return []
    
    # Simple sentence splitting - can be improved
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # Rejoin sentences that are too short (likely abbreviations)
    result = []
    current = ""
    
    for sentence in sentences:
        if current:
            current += ". " + sentence
        else:
            current = sentence
        
        # If sentence is long enough or ends with certain patterns, add it
        if len(current) > 20 or not result:
            result.append(current)
            current = ""
    
    # Add any remaining text
    if current:
        result.append(current)
    
    return result


def chunk_text(text: str, max_length: int = 150) -> List[str]:
    """Chunk text into pieces suitable for TTS."""
    if len(text) <= max_length:
        return [text]
    
    # First try sentence splitting
    sentences = split_sentences(text)
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk + sentence) <= max_length:
            if current_chunk:
                current_chunk += " " + sentence
            else:
                current_chunk = sentence
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = sentence
    
    if current_chunk:
        chunks.append(current_chunk)
    
    # If sentences are still too long, split on words
    final_chunks = []
    for chunk in chunks:
        if len(chunk) <= max_length:
            final_chunks.append(chunk)
        else:
            words = chunk.split()
            current = ""
            for word in words:
                if len(current + " " + word) <= max_length:
                    if current:
                        current += " " + word
                    else:
                        current = word
                else:
                    if current:
                        final_chunks.append(current)
                    current = word
            if current:
                final_chunks.append(current)
    
    return final_chunks


def rate_convert(
    audio: np.ndarray, 
    source_rate: int, 
    target_rate: int
) -> np.ndarray:
    """Simple audio rate conversion (basic resampling)."""
    if source_rate == target_rate:
        return audio
    
    # Simple linear interpolation resampling
    ratio = target_rate / source_rate
    output_length = int(len(audio) * ratio)
    
    # Create output indices
    output_indices = np.linspace(0, len(audio) - 1, output_length)
    
    # Interpolate
    resampled = np.interp(output_indices, np.arange(len(audio)), audio)
    
    return resampled.astype(audio.dtype)


async def async_timeout(coro, timeout_ms: int):
    """Async timeout wrapper."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout_ms / 1000.0)
    except asyncio.TimeoutError:
        raise TimeoutError(f"Operation timed out after {timeout_ms}ms")


def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure directory exists, create if needed."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_filename(text: str, max_length: int = 50) -> str:
    """Create a safe filename from text."""
    # Remove or replace unsafe characters
    safe = re.sub(r'[^\w\-_\.]', '_', text)
    safe = re.sub(r'_+', '_', safe)  # Collapse multiple underscores
    safe = safe.strip('_')
    
    # Truncate if too long
    if len(safe) > max_length:
        safe = safe[:max_length].rstrip('_')
    
    return safe or "untitled"


class Timer:
    """Simple timer for measuring durations."""
    
    def __init__(self):
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
    
    def start(self) -> 'Timer':
        """Start the timer."""
        self._start_time = time.time()
        self._end_time = None
        return self
    
    def stop(self) -> float:
        """Stop the timer and return elapsed time in seconds."""
        if self._start_time is None:
            raise RuntimeError("Timer not started")
        
        self._end_time = time.time()
        return self._end_time - self._start_time
    
    def elapsed(self) -> float:
        """Get elapsed time in seconds (without stopping)."""
        if self._start_time is None:
            raise RuntimeError("Timer not started")
        
        end_time = self._end_time or time.time()
        return end_time - self._start_time
    
    def elapsed_ms(self) -> int:
        """Get elapsed time in milliseconds."""
        return int(self.elapsed() * 1000)
    
    def __enter__(self) -> 'Timer':
        return self.start()
    
    def __exit__(self, *args) -> None:
        self.stop()


class RingBuffer:
    """Simple ring buffer for audio data."""
    
    def __init__(self, capacity: int, dtype: np.dtype = np.float32):
        self.capacity = capacity
        self.dtype = dtype
        self._buffer = np.zeros(capacity, dtype=dtype)
        self._head = 0
        self._size = 0
    
    def push(self, data: np.ndarray) -> None:
        """Add data to the buffer."""
        data = data.astype(self.dtype)
        data_len = len(data)
        
        if data_len >= self.capacity:
            # If data is larger than buffer, just keep the last part
            self._buffer[:] = data[-self.capacity:]
            self._head = 0
            self._size = self.capacity
        else:
            # Add data to buffer
            end_pos = (self._head + data_len) % self.capacity
            
            if end_pos > self._head:
                # Simple case - no wraparound
                self._buffer[self._head:end_pos] = data
            else:
                # Wraparound case
                first_part = self.capacity - self._head
                self._buffer[self._head:] = data[:first_part]
                self._buffer[:end_pos] = data[first_part:]
            
            self._head = end_pos
            self._size = min(self._size + data_len, self.capacity)
    
    def get_last(self, n: int) -> np.ndarray:
        """Get the last n samples from the buffer."""
        if n <= 0:
            return np.array([], dtype=self.dtype)
        
        n = min(n, self._size)
        result = np.zeros(n, dtype=self.dtype)
        
        if n <= self._head:
            # Simple case - no wraparound
            result[:] = self._buffer[self._head - n:self._head]
        else:
            # Wraparound case
            first_part = self._head
            second_part = n - first_part
            result[:first_part] = self._buffer[:first_part]
            result[first_part:] = self._buffer[-second_part:]
        
        return result
    
    def clear(self) -> None:
        """Clear the buffer."""
        self._head = 0
        self._size = 0
        self._buffer.fill(0)
    
    @property
    def size(self) -> int:
        """Get current size of data in buffer."""
        return self._size
    
    @property
    def is_full(self) -> bool:
        """Check if buffer is full."""
        return self._size == self.capacity


def format_duration(seconds: float) -> str:
    """Format duration in human-readable format."""
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.1f}s"


def create_session_filename(prefix: str = "session") -> str:
    """Create a timestamped session filename."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}.txt"