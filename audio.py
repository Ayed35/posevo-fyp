"""Spoken feedback, fully local (CLAUDE.md decision 32).

1. Every message in feedback_messages.py is rendered ONCE to a WAV clip in outputs/audio_cache/,
   file name = hash of the text (an edited message gets a new clip automatically).
   Rendering chain: pyttsx3 (macOS NSSpeechSynthesizer / Windows SAPI5) -> on macOS `say -o` ->
   last resort a short beep made with numpy. Every clip is checked by reading it back as WAV.
2. Playback: ONE audio thread with a queue, so two sounds never overlap. When cues pile up the latest
   one wins; the same text is not repeated within REPEAT_S seconds.
No speech is synthesised during the movement: the delay between a detection and its sound is only the
queue + the audio device (measured in Sprint 5).
"""
import hashlib
import os
import platform
import queue
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

import numpy as np

import feedback_messages as fm
from config import OUTPUT_DIR

CACHE_DIR = Path(os.environ.get("POSEVO_AUDIO_CACHE") or OUTPUT_DIR / "audio_cache")   # env: tests
REPEAT_S = 3.0
BEEP_RATE = 22050


def all_messages():
    """Every text the app can speak: corrections, incomplete-movement messages, good rep, setup ready."""
    texts = {t for items in fm.CORRECTIONS.values() for t, _ in items.values()}
    return sorted(texts | {fm.GOOD_REP, fm.SETUP["ready"]} | set(fm.COUNTDOWN.values()))


def clip_path(text):
    return CACHE_DIR / f"{hashlib.sha1(text.encode('utf-8')).hexdigest()[:16]}.wav"


def read_wav(path):
    """(samples float32 in -1..1, mono, sample rate) or None if the file is not a readable PCM WAV."""
    try:
        with wave.open(str(path), "rb") as w:
            rate, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
            data = w.readframes(n)
    except (wave.Error, EOFError, FileNotFoundError):
        return None
    if width != 2 or n == 0:
        return None
    x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, rate


def _write_wav(path, samples, rate):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def _render_pyttsx3(text, path):
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty("rate", 185)
    engine.save_to_file(text, str(path))
    engine.runAndWait()
    try:
        engine.stop()
    except Exception:
        pass


def _render_say(text, path):
    subprocess.run(["say", "-o", str(path), "--data-format=LEI16@22050", text], check=True, timeout=20,
                   capture_output=True)


def beep(rate=BEEP_RATE, freq=880, dur=0.18):
    t = np.arange(int(rate * dur)) / rate
    env = np.minimum(1, np.minimum(t, dur - t) / 0.02)
    return 0.4 * np.sin(2 * np.pi * freq * t) * env


def render(text, force=False):
    """Make sure the clip for `text` exists; returns (path, method)."""
    path = clip_path(text)
    if path.exists() and not force and read_wav(path) is not None:
        return path, "cached"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    methods = [("pyttsx3", _render_pyttsx3)]
    if platform.system() == "Darwin" and shutil.which("say"):
        methods.append(("say", _render_say))
    for name, fn in methods:
        try:
            path.unlink(missing_ok=True)
            fn(text, path)
            if read_wav(path) is not None:
                return path, name
        except Exception:
            pass
    _write_wav(path, beep(), BEEP_RATE)
    return path, "beep"


def render_all(force=False):
    """Pre-render every message (run once at start-up; also after an admin edits a message)."""
    return {t: render(t, force)[1] for t in all_messages()}


class AudioPlayer:
    """One playback thread. say(text) queues a cue; only the newest waiting cue is played, and the same
    text is skipped if it was played less than REPEAT_S ago."""

    def __init__(self, repeat_s=REPEAT_S, play_fn=None):
        self.repeat_s = repeat_s
        self.muted = False
        self._q = queue.Queue()
        self._last = {}
        self._clips = {}
        self._play_fn = play_fn or self._play_sounddevice
        self.played = []          # (time, text) log, for latency tests
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def say(self, text):
        if text and not self.muted:
            self._q.put((time.monotonic(), text))

    def _latest(self):
        item = self._q.get()
        while True:                       # cues piled up: keep only the latest
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                return item

    def _run(self):
        while True:
            queued_at, text = self._latest()
            if text is None:
                return
            now = time.monotonic()
            if now - self._last.get(text, -1e9) < self.repeat_s or self.muted:
                continue
            self._last[text] = now
            self.played.append((now, text, now - queued_at))
            try:
                self._play_fn(text)
            except Exception:
                pass

    def _clip(self, text):
        if text not in self._clips:
            path, _ = render(text)
            self._clips[text] = read_wav(path)
        return self._clips[text]

    def _play_sounddevice(self, text):
        import sounddevice as sd
        clip = self._clip(text)
        if clip is not None:
            sd.play(clip[0], clip[1])
            sd.wait()                     # blocks this thread only: next cue waits, no overlap

    def close(self):
        self._q.put((0, None))


if __name__ == "__main__":
    for text, method in render_all().items():
        print(f"{method:8s} {text}")
