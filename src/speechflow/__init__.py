"""SpeechFlow's engine-neutral async TTS contracts."""

from __future__ import annotations

from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

from ._base import AudioData, EngineCapabilities, EngineState, HealthSnapshot, TTSEngineBase
from ._exceptions import (
    ConfigurationError,
    EmptyOutputError,
    EngineClosedError,
    EngineStateError,
    EnvironmentUnavailableError,
    InferenceError,
    ModuleNotInstalledError,
    TTSError,
)
from ._sync import iterate_async, iterate_sync, run_sync

try:
    from ._version import __version__
except ImportError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "AudioData",
    "ConfigurationError",
    "EmptyOutputError",
    "EngineCapabilities",
    "EngineClosedError",
    "EngineState",
    "EngineStateError",
    "EnvironmentUnavailableError",
    "HealthSnapshot",
    "InferenceError",
    "ModuleNotInstalledError",
    "TTSEngineBase",
    "TTSError",
    "__version__",
    "iterate_async",
    "iterate_sync",
    "run_sync",
]
