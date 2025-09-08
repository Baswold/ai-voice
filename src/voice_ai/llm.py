"""LLM client with support for OpenAI-compatible endpoints and Ollama."""

import asyncio
import logging
from typing import Dict, List, Any, Optional, AsyncGenerator
import json

import aiohttp
import requests

from .utils import Timer

logger = logging.getLogger(__name__)


class LLMClient:
    """LLM client supporting OpenAI-compatible APIs and Ollama."""
    
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "gpt-3.5-turbo",
        timeout: int = 30,
        max_retries: int = 3,
    ):
        """
        Initialize LLM client.
        
        Args:
            base_url: Base URL for the API endpoint
            api_key: API key (can be empty for local endpoints)
            model: Model name to use
            timeout: Request timeout in seconds
            max_retries: Maximum number of retries for failed requests
        """
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        
        # Detect API type
        self.is_ollama = "ollama" in base_url.lower() or api_key.lower() == "ollama"
        self.chat_endpoint = f"{self.base_url}/chat/completions"
        
        logger.info(f"LLM client initialized: {base_url}, model={model}, ollama={self.is_ollama}")
    
    async def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.6,
        max_tokens: int = 400,
        stream: bool = False,
    ) -> str:
        """
        Generate response from messages.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            
        Returns:
            Generated response text
        """
        if stream:
            # Collect streaming response
            response_parts = []
            async for chunk in self._stream_generate(messages, temperature, max_tokens):
                response_parts.append(chunk)
            return "".join(response_parts)
        else:
            return await self._generate_complete(messages, temperature, max_tokens)
    
    async def _generate_complete(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Generate complete response in one request."""
        timer = Timer().start()
        
        for attempt in range(self.max_retries):
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
                    headers = self._get_headers()
                    payload = self._build_payload(messages, temperature, max_tokens, stream=False)
                    
                    async with session.post(self.chat_endpoint, headers=headers, json=payload) as response:
                        if response.status == 200:
                            data = await response.json()
                            text = self._extract_response_text(data)
                            
                            elapsed = timer.stop()
                            logger.debug(f"LLM response generated in {elapsed:.2f}s ({len(text)} chars)")
                            
                            return text
                        else:
                            error_text = await response.text()
                            logger.error(f"LLM API error {response.status}: {error_text}")
                            
                            if response.status >= 500 and attempt < self.max_retries - 1:
                                await asyncio.sleep(2 ** attempt)  # Exponential backoff
                                continue
                            else:
                                raise Exception(f"LLM API error {response.status}: {error_text}")
                                
            except asyncio.TimeoutError:
                logger.error(f"LLM request timeout (attempt {attempt + 1})")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(1)
                    continue
                else:
                    raise
            except Exception as e:
                logger.error(f"LLM request error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(1)
                    continue
                else:
                    raise
        
        raise Exception("Max retries exceeded for LLM request")
    
    async def _stream_generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> AsyncGenerator[str, None]:
        """Generate streaming response."""
        timer = Timer().start()
        total_chunks = 0
        
        for attempt in range(self.max_retries):
            try:
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
                    headers = self._get_headers()
                    payload = self._build_payload(messages, temperature, max_tokens, stream=True)
                    
                    async with session.post(self.chat_endpoint, headers=headers, json=payload) as response:
                        if response.status == 200:
                            async for line in response.content:
                                line_text = line.decode('utf-8').strip()
                                
                                if line_text.startswith('data: '):
                                    data_text = line_text[6:]  # Remove 'data: ' prefix
                                    
                                    if data_text == '[DONE]':
                                        break
                                    
                                    try:
                                        data = json.loads(data_text)
                                        chunk_text = self._extract_chunk_text(data)
                                        if chunk_text:
                                            total_chunks += 1
                                            yield chunk_text
                                    except json.JSONDecodeError:
                                        continue
                            
                            elapsed = timer.stop()
                            logger.debug(f"LLM streaming completed in {elapsed:.2f}s ({total_chunks} chunks)")
                            return
                        else:
                            error_text = await response.text()
                            logger.error(f"LLM streaming error {response.status}: {error_text}")
                            
                            if response.status >= 500 and attempt < self.max_retries - 1:
                                await asyncio.sleep(2 ** attempt)
                                continue
                            else:
                                raise Exception(f"LLM streaming error {response.status}: {error_text}")
                                
            except Exception as e:
                logger.error(f"LLM streaming error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(1)
                    continue
                else:
                    raise
        
        raise Exception("Max retries exceeded for LLM streaming request")
    
    def _get_headers(self) -> Dict[str, str]:
        """Get request headers."""
        headers = {
            "Content-Type": "application/json",
        }
        
        if self.api_key and not self.is_ollama:
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        return headers
    
    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        stream: bool = False,
    ) -> Dict[str, Any]:
        """Build request payload."""
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        
        # Ollama-specific adjustments
        if self.is_ollama:
            # Ollama might use slightly different parameter names
            payload["options"] = {
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        
        return payload
    
    def _extract_response_text(self, data: Dict[str, Any]) -> str:
        """Extract text from complete response."""
        try:
            if "choices" in data and len(data["choices"]) > 0:
                choice = data["choices"][0]
                if "message" in choice:
                    return choice["message"].get("content", "").strip()
                elif "text" in choice:
                    return choice["text"].strip()
            
            # Fallback for non-standard responses
            if "response" in data:
                return data["response"].strip()
            
            logger.warning(f"Unexpected response format: {data}")
            return ""
            
        except Exception as e:
            logger.error(f"Error extracting response text: {e}")
            return ""
    
    def _extract_chunk_text(self, data: Dict[str, Any]) -> str:
        """Extract text from streaming chunk."""
        try:
            if "choices" in data and len(data["choices"]) > 0:
                choice = data["choices"][0]
                if "delta" in choice and "content" in choice["delta"]:
                    return choice["delta"]["content"]
                elif "text" in choice:
                    return choice["text"]
            
            return ""
            
        except Exception as e:
            logger.debug(f"Error extracting chunk text: {e}")
            return ""
    
    async def test_connection(self) -> bool:
        """Test connection to LLM endpoint."""
        try:
            test_messages = [{"role": "user", "content": "Hello"}]
            response = await self.generate(test_messages, max_tokens=10)
            return len(response.strip()) > 0
        except Exception as e:
            logger.error(f"LLM connection test failed: {e}")
            return False
    
    def sync_generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.6,
        max_tokens: int = 400,
    ) -> str:
        """Synchronous version of generate for compatibility."""
        headers = self._get_headers()
        payload = self._build_payload(messages, temperature, max_tokens, stream=False)
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.chat_endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                
                if response.status_code == 200:
                    data = response.json()
                    return self._extract_response_text(data)
                else:
                    logger.error(f"LLM API error {response.status_code}: {response.text}")
                    
                    if response.status_code >= 500 and attempt < self.max_retries - 1:
                        import time
                        time.sleep(2 ** attempt)
                        continue
                    else:
                        raise Exception(f"LLM API error {response.status_code}")
                        
            except requests.exceptions.Timeout:
                logger.error(f"LLM request timeout (attempt {attempt + 1})")
                if attempt < self.max_retries - 1:
                    import time
                    time.sleep(1)
                    continue
                else:
                    raise
            except Exception as e:
                logger.error(f"LLM request error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    import time
                    time.sleep(1)
                    continue
                else:
                    raise
        
        raise Exception("Max retries exceeded for LLM request")


def create_llm_client(config: Dict[str, Any]) -> LLMClient:
    """Create LLM client from configuration."""
    llm_config = config.get("llm", {})
    
    return LLMClient(
        base_url=llm_config.get("base_url", "http://localhost:11434/v1"),
        api_key=llm_config.get("api_key", "ollama"),
        model=llm_config.get("model", "llama3.1:8b-instruct"),
        timeout=llm_config.get("timeout", 30),
        max_retries=llm_config.get("max_retries", 3),
    )