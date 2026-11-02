"""Audio signal processing, format conversion, trimming, and composition."""

from .checks import audio_tail_report, speaking_rate, speaking_rate_ratio, trim_tails
from .compose import compose_speaker_clips
from .convert import AudioError, prepare_wav, probe_duration, read_audio, resample, write_wav16

__all__ = [
    "AudioError",
    "probe_duration",
    "prepare_wav",
    "read_audio",
    "write_wav16",
    "resample",
    "trim_tails",
    "speaking_rate",
    "speaking_rate_ratio",
    "audio_tail_report",
    "compose_speaker_clips",
]
