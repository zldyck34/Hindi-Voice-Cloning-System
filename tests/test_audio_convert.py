import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from meeseks.audio import convert as au

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def make_m4a(path, voiced_sec=5.0, lead=0.8, tail=0.8, sr=44100):
    t = np.arange(int(sr * voiced_sec)) / sr
    y = np.concatenate([np.zeros(int(sr * lead)), 0.3 * np.sin(2 * np.pi * 200 * t), np.zeros(int(sr * tail))])
    wav = str(path) + ".wav"
    sf.write(wav, y.astype("float32"), sr)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-c:a", "aac", str(path)], check=True)


def test_m4a_becomes_mono_16bit_24k_and_edges_are_trimmed(tmp_path):
    src = tmp_path / "me.m4a"
    make_m4a(src)
    out = tmp_path / "ref.wav"
    dur = au.prepare_wav(src, out)
    info = sf.info(str(out))
    assert (info.channels, info.samplerate, info.subtype) == (1, 24000, "PCM_16")
    assert 4.5 < dur < 5.5  # 6.6 s recording, ~5 s of speech after trimming


def test_max_sec_cuts_and_pad_end_adds(tmp_path):
    src = tmp_path / "long.m4a"
    make_m4a(src, voiced_sec=12.0)
    assert au.prepare_wav(src, tmp_path / "a.wav", max_sec=10) <= 10.01

    src2 = tmp_path / "short.m4a"
    make_m4a(src2, voiced_sec=4.0)
    base = au.prepare_wav(src2, tmp_path / "b.wav")
    padded = au.prepare_wav(src2, tmp_path / "c.wav", pad_end=0.5)
    assert padded - base > 0.4


def test_probe_duration(tmp_path):
    src = tmp_path / "probe.wav"
    t = np.arange(int(24000 * 3.5)) / 24000
    y = 0.2 * np.sin(2 * np.pi * 300 * t)
    au.write_wav16(src, y, sr=24000)
    dur = au.probe_duration(src)
    assert abs(dur - 3.5) < 0.05


def test_resample():
    sr_in, sr_out = 44100, 24000
    t = np.arange(sr_in) / sr_in
    y = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y_resampled = au.resample(y, sr_in, sr_out)
    assert len(y_resampled) == sr_out
