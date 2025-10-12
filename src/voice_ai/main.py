"""Main entry point for Voice AI assistant."""

import asyncio
import argparse
import logging
import sys
from functools import partial
from pathlib import Path

from .utils import setup_logging, load_config
from .barge_in import ConversationLoop, ConversationState
from .hotkeys import create_hotkey_manager, HotkeyAction


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Voice AI - Full-duplex voice assistant with barge-in capability",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.voice_ai.main                    # Run with default config
  python -m src.voice_ai.main --config custom.yaml  # Use custom config
  python -m src.voice_ai.main --no-ui               # Run headless
  python -m src.voice_ai.main --log-level DEBUG     # Enable debug logging

Hotkeys (when running):
  SPACE    - Mute/Unmute microphone
  R        - Reset conversation state  
  H        - Hold/Resume (enter/exit waiting mode)
  S        - Save conversation log
  Q        - End chat and quit
  ESC      - Stop TTS playback

Environment Variables:
  LLM_BASE_URL    - Override LLM endpoint URL
  LLM_API_KEY     - Override LLM API key
  LLM_MODEL       - Override LLM model name
  TTS_VOICE       - Override TTS voice
        """
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Run in headless mode without GUI"
    )
    
    parser.add_argument(
        "--stay-open",
        action="store_true",
        help="Keep window open after end chat"
    )
    
    parser.add_argument(
        "--ui-large-font",
        action="store_true",
        help="Use larger fonts in UI for accessibility"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Set logging level (default: INFO)"
    )
    
    parser.add_argument(
        "--log-file",
        type=str,
        help="Write logs to file instead of console"
    )
    
    parser.add_argument(
        "--test-components",
        action="store_true",
        help="Test components and exit"
    )
    
    return parser.parse_args()


async def test_components(config):
    """Test core components and report status."""
    print("Testing Voice AI components...\n")
    
    success_count = 0
    total_tests = 5
    
    # Test LLM connection
    try:
        from .llm import create_llm_client
        llm = create_llm_client(config)
        connected = await llm.test_connection()
        print(f"✅ LLM connection: {'OK' if connected else 'FAILED'}")
        if connected:
            success_count += 1
    except Exception as e:
        print(f"❌ LLM connection: FAILED - {e}")
    
    # Test TTS
    try:
        from .tts import create_tts_adapter
        tts = create_tts_adapter(config)
        tts_works = await tts.test_synthesis()
        print(f"✅ TTS synthesis: {'OK' if tts_works else 'FAILED'}")
        if tts_works:
            success_count += 1
    except Exception as e:
        print(f"❌ TTS synthesis: FAILED - {e}")
    
    # Test audio devices
    try:
        from .audio_io import get_audio_devices
        input_devices, output_devices = get_audio_devices()
        print(f"✅ Audio devices: {len(input_devices)} input, {len(output_devices)} output")
        success_count += 1
    except Exception as e:
        print(f"❌ Audio devices: FAILED - {e}")
    
    # Test VAD
    try:
        from .vad import VadGate
        vad = VadGate()
        webrtc_available = vad.is_webrtc_available
        print(f"✅ VAD: {'WebRTC' if webrtc_available else 'Energy fallback'}")
        success_count += 1
    except Exception as e:
        print(f"❌ VAD: FAILED - {e}")
    
    # Test STT model loading
    try:
        from .stt import StreamingSTT
        stt = StreamingSTT(model=config.get("stt", {}).get("model", "medium.en"))
        await stt.start()
        await stt.stop()
        print("✅ STT model: OK")
        success_count += 1
    except Exception as e:
        print(f"❌ STT model: FAILED - {e}")
    
    print(f"\nComponent test results: {success_count}/{total_tests} passed")
    return success_count == total_tests


def toggle_waiting_mode(loop: ConversationLoop) -> None:
    """Toggle between WAITING and LISTENING conversation states."""
    target_state = (
        ConversationState.WAITING
        if loop.current_state != ConversationState.WAITING
        else ConversationState.LISTENING
    )
    loop._transition_to(target_state, "manual_toggle")


async def run_headless(config):
    """Run in headless mode without GUI."""
    print("Starting Voice AI in headless mode...")
    print("Use Ctrl+C to stop, or press 'q' + Enter to quit gracefully\n")
    
    # Create and start conversation loop
    loop = ConversationLoop(config)
    
    # Setup hotkeys
    hotkey_manager = create_hotkey_manager()
    
    # Register hotkey callbacks
    hotkey_manager.register_callback(HotkeyAction.MUTE_TOGGLE, loop.toggle_mute)
    hotkey_manager.register_callback(HotkeyAction.STOP_TTS, loop.stop_tts)
    hotkey_manager.register_callback(HotkeyAction.RESET_STATE, loop.reset_state)
    hotkey_manager.register_callback(
        HotkeyAction.HOLD_RESUME,
        partial(toggle_waiting_mode, loop),
    )
    hotkey_manager.register_callback(HotkeyAction.END_CHAT, 
                                   lambda: loop.session_manager.request_shutdown("hotkey") 
                                   if loop.session_manager else None)
    
    try:
        # Start components
        await loop.start()
        
        # Start hotkey monitoring
        hotkey_manager.start(asyncio.get_running_loop())
        
        print("Voice AI is now listening... (Press Q to quit)")
        
        # Wait for shutdown
        if loop.session_manager:
            await loop.session_manager.wait_for_shutdown()
        
    except KeyboardInterrupt:
        print("\nReceived Ctrl+C, shutting down...")
    except Exception as e:
        print(f"Error: {e}")
        logging.exception("Unhandled error in headless mode")
    finally:
        # Cleanup
        hotkey_manager.stop()
        await loop.stop()


async def run_with_ui(config, stay_open=False, large_font=False):
    """Run with Tkinter UI."""
    try:
        # Import UI module (create it if not exists)
        from .ui import VoiceAIUI
        
        print("Starting Voice AI with GUI...")
        
        # Create UI
        ui = VoiceAIUI(config, stay_open=stay_open, large_font=large_font)
        
        # Run UI (this will block until window is closed)
        await ui.run()
        
    except ImportError:
        print("UI module not available, falling back to headless mode...")
        await run_headless(config)
    except Exception as e:
        print(f"UI error: {e}")
        logging.exception("Error running with UI")
        print("Falling back to headless mode...")
        await run_headless(config)


async def main():
    """Main entry point."""
    args = parse_arguments()
    
    # Setup logging
    setup_logging(level=args.log_level, log_file=args.log_file)
    
    try:
        # Load configuration
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"Configuration file not found: {config_path}")
            print("Creating default config file...")
            
            # Create default config from template
            default_config_path = Path(__file__).parent.parent.parent / "config.yaml"
            if default_config_path.exists():
                import shutil
                shutil.copy(default_config_path, config_path)
                print(f"Created {config_path} from template")
            else:
                print("No default config template found. Please create config.yaml")
                return 1
        
        config = load_config(config_path)
        
        # Apply CLI overrides
        if args.no_ui:
            config.setdefault("ui", {})["enable"] = False
        if args.stay_open:
            config.setdefault("ui", {})["stay_open_after_end"] = True  
        if args.ui_large_font:
            config.setdefault("ui", {})["large_font"] = True
        
        # Test components if requested
        if args.test_components:
            success = await test_components(config)
            return 0 if success else 1
        
        # Run application
        ui_enabled = config.get("ui", {}).get("enable", True) and not args.no_ui
        
        if ui_enabled:
            await run_with_ui(
                config, 
                stay_open=args.stay_open,
                large_font=args.ui_large_font
            )
        else:
            await run_headless(config)
        
        return 0
        
    except KeyboardInterrupt:
        print("\nShutdown requested by user")
        return 0
    except Exception as e:
        print(f"Fatal error: {e}")
        logging.exception("Fatal error in main")
        return 1


def cli_main():
    """CLI entry point for console scripts."""
    try:
        if sys.platform == "win32":
            # Windows event loop policy
            asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
        
        return asyncio.run(main())
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        print(f"Failed to start: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(cli_main())