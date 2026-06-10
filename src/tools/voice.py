"""
src/tools/voice.py
──────────────────────────────────────────────────────────────────────────────
Voice AI Interface Module.

Architecture:
  ┌────────────────────────────────────────────────────────────────────────┐
  │                           VoiceInterface                               │
  │                                                                        │
  │  ① AudioRecorder     — records mic audio using sounddevice & numpy     │
  │        │                                                               │
  │        ▼                                                               │
  │  ② SpeechToText      — transcribes audio to text using Whisper         │
  │        │                                                               │
  │        ▼                                                               │
  │  ③ WakeWordDetector  — checks if the transcribed text starts with the  │
  │        │               wake word (e.g. "assistant", "computer")        │
  │        ▼                                                               │
  │  ④ TextToSpeech      — speaks responses offline using pyttsx3          │
  └────────────────────────────────────────────────────────────────────────┘

Key design choices:
  • Uses sounddevice + soundfile instead of PyAudio to avoid compilation issues.
  • Modular design allows swapping local Whisper for API-based Whisper.
  • Offline TTS using pyttsx3 is fast, low latency, and works completely offline.
  • VoiceInterface runs in a background thread to prevent blocking main UI.
"""

import logging
import os
import queue
import sys
import threading
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf

logger = logging.getLogger(__name__)


# ─────────────────────────── Audio Recorder ──────────────────────────────────

class AudioRecorder:
    """
    Captures mic input and returns raw audio data when speech is detected.
    Uses amplitude thresholding (VAD - Voice Activity Detection).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        threshold: float = 0.03,
        silence_duration: float = 1.2,
        max_duration: float = 10.0,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.threshold = threshold
        self.silence_duration = silence_duration
        self.max_duration = max_duration
        self._audio_queue: queue.Queue = queue.Queue()
        self._recording = False

    def _callback(self, indata, frames, time_info, status):
        """Callback for sounddevice InputStream."""
        if status:
            logger.warning("Sounddevice status: %s", status)
        self._audio_queue.put(indata.copy())

    def record_chunk(self, stop_event: threading.Event) -> Optional[np.ndarray]:
        """
        Listens to the microphone. When volume exceeds the threshold,
        starts recording until silence is detected or max_duration is reached.
        Returns the recorded audio chunk as a numpy float32 array, or None if cancelled.
        """
        self._recording = True
        audio_data: list = []
        silence_frames = 0
        recording_started = False
        max_frames = int(self.sample_rate * self.max_duration)
        silence_limit = int(self.sample_rate * self.silence_duration)

        # block size is 100ms
        block_size = int(self.sample_rate * 0.1)

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                callback=self._callback,
                blocksize=block_size,
                dtype="float32",
            ):
                while self._recording and not stop_event.is_set():
                    try:
                        # Fetch audio data from queue block by block
                        chunk = self._audio_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    # Calculate Root Mean Square (RMS) to check volume level
                    rms = np.sqrt(np.mean(chunk**2))

                    if not recording_started:
                        if rms > self.threshold:
                            recording_started = True
                            logger.info("Speech detected. Recording...")
                            audio_data.append(chunk)
                    else:
                        audio_data.append(chunk)
                        # Check for silence
                        if rms < self.threshold:
                            silence_frames += len(chunk)
                            if silence_frames >= silence_limit:
                                logger.info("Silence detected. Stopping recording.")
                                break
                        else:
                            silence_frames = 0

                        # Cap maximum duration
                        total_samples = sum(len(c) for c in audio_data)
                        if total_samples >= max_frames:
                            logger.info("Max recording duration reached.")
                            break
        except Exception as exc:
            logger.error("Audio recording error: %s", exc)
            return None
        finally:
            self._recording = False
            # Clear queue
            while not self._audio_queue.empty():
                self._audio_queue.get_nowait()

        if audio_data and recording_started:
            return np.concatenate(audio_data, axis=0)
        return None


# ─────────────────────────── Speech To Text (Whisper) ─────────────────────────

class SpeechToText:
    """
    Transcribes audio to text using Whisper.
    Can be configured to use local Whisper library or fall back to an API.
    """

    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        self._model = None
        self._initialized = False

    def initialize(self) -> bool:
        """Loads Whisper model. Done lazily to speed up startup."""
        if self._initialized:
            return True
        try:
            import whisper
            logger.info("Loading local Whisper model '%s'...", self.model_size)
            self._model = whisper.load_model(self.model_size)
            self._initialized = True
            logger.info("Whisper model loaded.")
            return True
        except ImportError:
            logger.warning("Whisper library not installed. STT will fall back to dummy/mock mode.")
            return False
        except Exception as exc:
            logger.error("Failed to load Whisper: %s", exc)
            return False

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000) -> str:
        """
        Transcribes numpy float32 audio array.
        Saves temporarily to a WAV file to feed into Whisper.
        """
        if not self.initialize() or not self._model:
            return "[Whisper not loaded]"

        import tempfile
        temp_wav = os.path.join(tempfile.gettempdir(), f"voice_input_{int(time.time())}.wav")

        try:
            # Save audio buffer to a temporary WAV file
            sf.write(temp_wav, audio_data, sample_rate)
            # Transcribe WAV
            result = self._model.transcribe(temp_wav)
            text = result.get("text", "").strip()
            logger.info("Transcription: %s", text)
            return text
        except Exception as exc:
            logger.error("Transcription error: %s", exc)
            return ""
        finally:
            if os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except Exception:
                    pass


# ─────────────────────────── Text To Speech ───────────────────────────────────

class TextToSpeech:
    """
    Offline Text-to-Speech engine using pyttsx3.
    """

    def __init__(self, rate: int = 175, volume: float = 1.0):
        self.rate = rate
        self.volume = volume
        self._engine = None
        self._initialized = False

    def initialize(self) -> bool:
        if self._initialized:
            return True
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.rate)
            self._engine.setProperty("volume", self.volume)
            self._initialized = True
            return True
        except ImportError:
            logger.warning("pyttsx3 library not installed. TTS will run in dummy/mock mode.")
            return False
        except Exception as exc:
            logger.error("Failed to initialize TTS engine: %s", exc)
            return False

    def speak(self, text: str) -> None:
        """Speaks the text aloud blocks execution until speech finishes."""
        if not text:
            return
        logger.info("Speaking: %s", text)
        if not self.initialize() or not self._engine:
            return

        try:
            # We must use engine.say() and engine.runAndWait() in the same thread
            self._engine.say(text)
            self._engine.runAndWait()
        except Exception as exc:
            logger.error("TTS speaking error: %s", exc)


# ─────────────────────────── Voice Interface ──────────────────────────────────

class VoiceInterface:
    """
    Continuous voice interface manager.
    Listens for wake words, transcribes speech, routes query to helper callback,
    and speaks the answer.
    """

    def __init__(
        self,
        wake_word: str = "assistant",
        whisper_model: str = "base",
        stt_threshold: float = 0.03,
    ):
        self.wake_word = wake_word.strip().lower()
        self.recorder = AudioRecorder(threshold=stt_threshold)
        self.stt = SpeechToText(model_size=whisper_model)
        self.tts = TextToSpeech()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self, callback: Callable[[str], str]) -> None:
        """
        Starts the continuous listening loop in a background thread.
        callback: Function that takes user query and returns text response.
        """
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop, args=(callback,), name="VoiceInterfaceLoop", daemon=True
        )
        self._thread.start()
        logger.info("Voice Interface started in background thread.")

    def stop(self) -> None:
        """Stops the loop."""
        self._running = False
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        logger.info("Voice Interface stopped.")

    def _loop(self, callback: Callable[[str], str]) -> None:
        """Continuous Wake Word -> Query -> Synthesize loop."""
        self.tts.initialize()
        self.stt.initialize()

        logger.info("Voice system online. Wake word: '%s'", self.wake_word)

        while self._running and not self._stop_event.is_set():
            # 1. Listen for voice activity
            audio = self.recorder.record_chunk(self._stop_event)
            if audio is None:
                continue

            # 2. Transcribe
            text = self.stt.transcribe(audio)
            if not text:
                continue

            cleaned_text = text.lower().strip()

            # 3. Check for wake word
            if self.wake_word in cleaned_text:
                # Extract the query after the wake word
                idx = cleaned_text.find(self.wake_word)
                query = text[idx + len(self.wake_word):].strip(",.?! ")

                # If the user only said the wake word, prompt them
                if not query:
                    self.tts.speak("Yes? How can I help you?")
                    # Record the follow-up response
                    follow_up = self.recorder.record_chunk(self._stop_event)
                    if follow_up is not None:
                        query = self.stt.transcribe(follow_up).strip()

                if query:
                    logger.info("Processing query: %s", query)
                    # 4. Route query to helper callback
                    response = callback(query)
                    # 5. Speak response
                    self.tts.speak(response)
