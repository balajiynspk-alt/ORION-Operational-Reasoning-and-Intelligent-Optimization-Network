"""
tests/test_voice.py — Unit tests for the Voice AI module.
Mocks out all hardware (sounddevice, pyttsx3) and Whisper library dependencies.
"""

import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

# Mock modules before importing target code if they aren't installed
# to ensure consistent mock environment.
mock_whisper = MagicMock()
sys.modules["whisper"] = mock_whisper

from src.tools.voice import AudioRecorder, SpeechToText, TextToSpeech, VoiceInterface


class TestAudioRecorder(unittest.TestCase):

    def test_recorder_initialization(self):
        rec = AudioRecorder(sample_rate=16000, threshold=0.05)
        self.assertEqual(rec.sample_rate, 16000)
        self.assertEqual(rec.threshold, 0.05)

    @patch("sounddevice.InputStream")
    def test_record_chunk_silence_return(self, mock_stream):
        rec = AudioRecorder(threshold=0.05)
        stop_event = MagicMock()
        stop_event.is_set.return_value = True  # immediately stop
        audio = rec.record_chunk(stop_event)
        self.assertIsNone(audio)


class TestSpeechToText(unittest.TestCase):

    def test_stt_not_initialized_by_default(self):
        stt = SpeechToText()
        self.assertFalse(stt._initialized)

    def test_stt_initializes_and_calls_whisper(self):
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {"text": "hello assistant"}
        mock_whisper.load_model.return_value = mock_model

        stt = SpeechToText()
        initialized = stt.initialize()
        self.assertTrue(initialized)

        # mock sf.write to avoid file I/O
        with patch("soundfile.write"):
            text = stt.transcribe(np.zeros(16000))
            self.assertEqual(text, "hello assistant")
            mock_model.transcribe.assert_called_once()


class TestTextToSpeech(unittest.TestCase):

    @patch("pyttsx3.init")
    def test_tts_initializes_and_speaks(self, mock_init):
        mock_engine = MagicMock()
        mock_init.return_value = mock_engine

        tts = TextToSpeech()
        self.assertTrue(tts.initialize())
        tts.speak("Hello word")
        mock_engine.say.assert_called_once_with("Hello word")
        mock_engine.runAndWait.assert_called_once()


class TestVoiceInterface(unittest.TestCase):

    def setUp(self):
        self.vi = VoiceInterface(wake_word="assistant", whisper_model="tiny")
        self.vi.stt = MagicMock()
        self.vi.tts = MagicMock()
        self.vi.recorder = MagicMock()

    def test_voice_interface_initialization(self):
        self.assertEqual(self.vi.wake_word, "assistant")

    def test_loop_handles_wake_word_and_queries_callback(self):
        # 1st cycle: returns audio
        audio_chunk = np.zeros(16000)
        self.vi.recorder.record_chunk.side_effect = [audio_chunk, None]  # second turns stops

        # Transcription contains wake word + query
        self.vi.stt.transcribe.return_value = "Assistant, open the garage door"

        # Mock callback
        mock_callback = MagicMock(return_value="Opening now")

        # Run loop with a pre-set stop condition inside callback
        def callback_wrapper(query):
            self.vi.stop()
            return mock_callback(query)

        self.vi._running = True
        self.vi._stop_event.clear()
        self.vi._loop(callback_wrapper)

        mock_callback.assert_called_once_with("open the garage door")
        self.vi.tts.speak.assert_called_with("Opening now")


if __name__ == "__main__":
    unittest.main()
