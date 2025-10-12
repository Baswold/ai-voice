"""Test package configuration for pytest discovery."""

import sys
import types
from pathlib import Path


def _ensure_stub_modules() -> None:
    """Inject lightweight stubs for optional runtime dependencies."""
    if "yaml" not in sys.modules:
        yaml_stub = types.ModuleType("yaml")

        def safe_load(stream):
            source = stream.read() if hasattr(stream, "read") else stream
            data = {}
            current_section = None
            for raw_line in str(source).splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.endswith(":") and not ":" in line[:-1]:
                    current_section = line[:-1].strip()
                    data[current_section] = {}
                    continue
                if ":" in line:
                    key, value = line.split(":", 1)
                    key = key.strip()
                    value = value.strip().strip('"')
                    if current_section:
                        data.setdefault(current_section, {})[key] = value
                    else:
                        data[key] = value
            return data

        yaml_stub.safe_load = safe_load
        sys.modules["yaml"] = yaml_stub

    if "numpy" not in sys.modules:
        numpy_stub = types.ModuleType("numpy")

        class _Array(list):
            def astype(self, _dtype):
                return self

            @property
            def ndim(self):
                return 1

            def reshape(self, *_args, **_kwargs):
                return self

        def _return_zero(*_args, **_kwargs):
            return 0

        numpy_stub.ndarray = _Array
        numpy_stub.dtype = type("dtype", (), {})
        numpy_stub.float32 = float
        numpy_stub.mean = lambda data, axis=None, dtype=None: 0 if not data else sum(data) / len(data)
        numpy_stub.linspace = lambda start, stop, num: [start + (stop - start) * i / max(num - 1, 1) for i in range(num)]
        numpy_stub.interp = lambda x, xp, fp: [fp[0]] * len(x)
        numpy_stub.arange = lambda n: list(range(n))
        numpy_stub.array = lambda data, dtype=None: _Array(data)
        numpy_stub.zeros = lambda shape, dtype=None: _Array([0] * (shape[0] if isinstance(shape, tuple) else shape))
        sys.modules["numpy"] = numpy_stub

    if "sounddevice" not in sys.modules:
        sounddevice_stub = types.ModuleType("sounddevice")

        class _Stream:
            def __init__(self, *args, **kwargs):
                self.active = False

            def start(self):
                self.active = True

            def stop(self):
                self.active = False

            def close(self):
                self.active = False

        sounddevice_stub.InputStream = _Stream
        sounddevice_stub.OutputStream = _Stream
        sounddevice_stub.play = lambda *args, **kwargs: None
        sounddevice_stub.wait = lambda *args, **kwargs: None
        sounddevice_stub.stop = lambda *args, **kwargs: None
        sounddevice_stub.query_devices = lambda: []
        sys.modules["sounddevice"] = sounddevice_stub

    if "faster_whisper" not in sys.modules:
        faster_whisper_stub = types.ModuleType("faster_whisper")

        class WhisperModel:  # type: ignore[too-few-public-methods]
            def __init__(self, *args, **kwargs):
                pass

        faster_whisper_stub.WhisperModel = WhisperModel
        sys.modules["faster_whisper"] = faster_whisper_stub

    if "aiohttp" not in sys.modules:
        aiohttp_stub = types.ModuleType("aiohttp")

        class _DummyResponse:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def json(self):
                return {}

            async def text(self):
                return ""

        class ClientSession:  # type: ignore[too-few-public-methods]
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                pass

            async def post(self, *args, **kwargs):
                return _DummyResponse()

            async def get(self, *args, **kwargs):
                return _DummyResponse()

            async def close(self):
                pass

        aiohttp_stub.ClientSession = ClientSession
        aiohttp_stub.ClientTimeout = lambda *args, **kwargs: None
        sys.modules["aiohttp"] = aiohttp_stub

    if "requests" not in sys.modules:
        requests_stub = types.ModuleType("requests")

        class _Response:
            def __init__(self, status_code: int = 200, json_data=None, text=""):
                self.status_code = status_code
                self._json = json_data or {}
                self.text = text

            def json(self):
                return self._json

        requests_stub.Response = _Response
        requests_stub.post = lambda *args, **kwargs: _Response()
        requests_stub.get = lambda *args, **kwargs: _Response()
        sys.modules["requests"] = requests_stub


_ensure_stub_modules()


SRC_PATH = Path(__file__).resolve().parents[1] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))
