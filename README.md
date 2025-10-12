# Voice AI - Full-Duplex Voice Assistant

A local, privacy-first voice assistant with **real-time barge-in capability**, proactive interruptions, and full-duplex conversation flow. Built for macOS with Python 3.10+.

## ✨ Key Features

### 🎤 Full-Duplex Audio
- **Real-time barge-in** - interrupt the AI mid-speech by talking
- **Sub-300ms latency** from voice detection to TTS stop
- Continuous listening with WebRTC VAD + energy fallback

### 🧠 Smart Conversations  
- **Proactive AI interruptions** for safety, help requests, and long monologues
- **Patient waiting mode** - AI knows when to stay silent
- Context-aware responses with conversation memory

### 🔒 Privacy-First
- **100% local processing** (except LLM calls)
- Your voice data never leaves your machine
- Works with local LLM endpoints (Ollama, LM Studio, etc.)

### ⚡ Advanced Features
- **Voice command end chat** ("goodbye", "we're done")
- **Typed input mixing** with voice conversation
- **Session management** with auto-save and graceful shutdown
- **Hotkey controls** for mute, reset, and more

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Clone or download this repository
cd voice_ai

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -U pip
pip install -e .
```

### 2. Install External Tools

**Kitten TTS** (for speech synthesis):
```bash
# Install kitten-tts (check their documentation for latest instructions)
pip install kitten-tts
```

**Ollama** (for local LLM):
```bash
# Install Ollama from https://ollama.ai
# Pull your Gemma model
ollama pull gemma2:2b
```

### 3. Test Components

```bash
python -m src.voice_ai.main --test-components
```

This will verify:
- ✅ LLM connection (Ollama)
- ✅ TTS synthesis (Kitten TTS)  
- ✅ Audio devices
- ✅ VAD (Voice Activity Detection)
- ✅ STT model loading

### 4. Run the Assistant

**With GUI:**
```bash
python -m src.voice_ai.main
```

**Headless mode:**
```bash
python -m src.voice_ai.main --no-ui
```

## 🧪 Testing

Automated tests cover the core control flow and configuration helpers without
touching real audio devices or LLM endpoints. The suite relies on pytest with
async-aware fixtures and lightweight mocks for audio input/output, streaming
STT, and TTS components so it runs quickly in any environment.

1. Install the development dependencies:

   ```bash
   pip install -e .[dev]
   ```

2. Run the full test suite:

   ```bash
   pytest
   ```

The tests can be executed locally or in CI, and they will automatically pick up
environment variable overrides when exercising configuration loading.

## 🎛️ Controls & Hotkeys

### Keyboard Shortcuts
- **SPACE** - Mute/Unmute microphone
- **R** - Reset conversation state
- **H** - Hold/Resume (enter/exit waiting mode)
- **S** - Save conversation log
- **Q** - End chat and quit
- **ESC** - Stop TTS playback immediately

### Voice Commands
- **"end chat"**, **"we're done"**, **"goodbye"** - End session
- **"hold on"**, **"wait please"** - Enter waiting mode
- **"help"**, **"computer"** - Trigger AI attention
- **"resume"**, **"continue"** - Exit waiting mode

## 📊 State Machine

The assistant operates in 5 states:

```
IDLE → LISTENING → THINKING → SPEAKING → WAITING
  ↑        ↑         ↓         ↓         ↓
  └────────┴─────────┴─────────┴─────────┘
```

- **LISTENING** - Actively listening, processing speech with STT
- **THINKING** - Processing with LLM, brief pause before response  
- **SPEAKING** - Playing TTS, monitoring for barge-in
- **WAITING** - Patient mode, minimal interruptions
- **IDLE** - Startup/shutdown state

### Barge-in Logic
1. **User starts speaking** during SPEAKING state
2. **VAD detects voice** for >160ms
3. **TTS stops immediately** (<300ms latency)
4. **Switch to LISTENING** and resume conversation

## ⚙️ Configuration

Edit `config.yaml` to customize:

```yaml
llm:
  model: "gemma2:2b"           # Your Gemma model
  base_url: "http://localhost:11434/v1"
  
tts:
  engine: "kitten-tts" 
  voice: "default"             # Check available voices
  
vad:
  aggressiveness: 2            # 0-3, higher = more sensitive
  barge_in_min_ms: 160         # Min speech to trigger barge-in
  
interrupts:
  enable: true                 # Allow AI interruptions
  interrupt_after_ms: 18000    # Interrupt long monologues after 18s
```

### Environment Variables
```bash
export LLM_BASE_URL="http://localhost:11434/v1"
export LLM_MODEL="gemma2:2b"
export TTS_VOICE="your_preferred_voice"
```

## 🔧 Advanced Usage

### Custom LLM Endpoints

**OpenAI-compatible API:**
```yaml
llm:
  base_url: "https://api.openai.com/v1"
  api_key: "your-api-key"
  model: "gpt-3.5-turbo"
```

**Local LM Studio:**
```yaml
llm:
  base_url: "http://localhost:1234/v1"
  api_key: "not-needed"
  model: "local-model"
```

### Audio Device Selection

```bash
# List available devices
python -c "from src.voice_ai.audio_io import get_audio_devices; print(get_audio_devices())"

# Set in config.yaml
audio:
  input_device: "MacBook Pro Microphone"
  output_device: "MacBook Pro Speakers"
```

### Logging & Debugging

```bash
# Enable debug logging
python -m src.voice_ai.main --log-level DEBUG

# Save logs to file
python -m src.voice_ai.main --log-file voice_ai.log

# Show VAD and timing info
# Edit config.yaml:
debug:
  show_vad_status: true
  show_timing_info: true
```

## 📁 Project Structure

```
voice_ai/
├── src/voice_ai/
│   ├── __init__.py
│   ├── main.py              # CLI entry point
│   ├── audio_io.py          # Audio input/output
│   ├── vad.py              # Voice activity detection
│   ├── stt.py              # Speech-to-text
│   ├── llm.py              # LLM client
│   ├── tts.py              # Text-to-speech
│   ├── barge_in.py         # State machine + barge-in logic  
│   ├── interrupt_policy.py # AI interrupt rules
│   ├── conversation.py     # Context management
│   ├── session.py          # Session lifecycle
│   ├── hotkeys.py          # Keyboard controls
│   ├── ui.py              # Tkinter GUI (optional)
│   └── utils.py           # Utilities
├── tests/                  # Unit tests
├── logs/                   # Session logs (auto-created)
├── config.yaml            # Main configuration
├── pyproject.toml         # Dependencies
└── README.md              # This file
```

## 🧪 AI Interrupt Policies

The assistant can proactively interrupt you in these situations:

### Safety Corrections
```python
# Triggers immediate interruption
"mix bleach and vinegar"  # → "STOP! That creates toxic chlorine gas!"
```

### Help Requests  
```python
# Keywords: help, wait, stop, computer
"I need help with this"   # → Brief helpful response
```

### Long Monologue
```python
# After 18+ seconds without 900ms+ pause
"So I was working on this project and..."  # → "Want me to jump in?"
```

### Wake Interrupts
```python
"Computer..."  # → Brief acknowledgment, ready to help
```

## 📝 Session Management

**Auto-saving:**
- Conversations auto-saved every 5 minutes
- Final save on graceful shutdown
- Emergency save on crash/Ctrl+C

**Log format:**
```
logs/session_20241215_143022.txt
```

**Graceful shutdown:**
- Waits for current TTS to finish
- Saves conversation state
- Cleans up audio resources
- Handles Ctrl+C properly

## 🐛 Troubleshooting

### Common Issues

**"kitten-tts not found"**
```bash
# Check if installed and in PATH
which kitten-tts
pip show kitten-tts
```

**Audio device errors**
```bash
# Test audio devices
python -c "import sounddevice as sd; print(sd.query_devices())"
```

**LLM connection failed**
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Test with curl
curl -X POST http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma2:2b", "messages": [{"role": "user", "content": "test"}]}'
```

**WebRTC VAD not available**
```bash
# Install WebRTC VAD (optional - falls back to energy detection)
pip install webrtcvad
```

### Performance Tuning

**Low-end machines:**
```yaml
stt:
  model: "tiny.en"           # Faster, less accurate
llm:
  max_tokens: 200           # Shorter responses
vad:
  aggressiveness: 1         # Less sensitive
```

**High-end machines:**
```yaml
stt:
  model: "large"            # More accurate
  compute_type: "float16"   # GPU acceleration if available
```

## 🚧 Known Limitations

- **macOS optimized** (Linux/Windows may need audio adjustments)
- **English-only STT** by default (configurable)
- **Requires external TTS** (kitten-tts)
- **No streaming TTS** (synthesizes full chunks)

## 🛣️ Roadmap

- [ ] Streaming TTS support
- [ ] Multi-language support  
- [ ] Voice cloning integration
- [ ] WebSocket API for remote control
- [ ] Plugin system for custom behaviors
- [ ] iOS/Android companion apps

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Add tests for new functionality
4. Ensure all tests pass (`pytest`)
5. Submit pull request

## 📜 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- **faster-whisper** for excellent STT performance
- **WebRTC** team for robust VAD
- **Ollama** for local LLM serving
- **Kitten TTS** for high-quality synthesis