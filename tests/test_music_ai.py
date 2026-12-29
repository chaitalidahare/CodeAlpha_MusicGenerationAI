"""Unit and Flask API tests for the AI Music Generation Studio."""

from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

from app import app
from dataset_builder import ensure_sample_dataset
from lstm_model import MusicLSTM, load_midi_corpus
from midi_utils import (
    NoteEvent,
    events_to_tokens,
    midi_to_note_name,
    note_name_to_midi,
    read_midi_file,
    synthesize_wav,
    tokens_to_events,
    write_midi_file,
)


class TestMidiAndAudio(unittest.TestCase):
    """Tests for MIDI tokenization, SMF round-trip I/O, and WAV synthesis."""

    def test_note_name_round_trip(self) -> None:
        self.assertEqual(midi_to_note_name(60), "C4")
        self.assertEqual(note_name_to_midi("C4"), 60)
        self.assertEqual(note_name_to_midi("F#4"), 66)
        self.assertEqual(midi_to_note_name(-1), "REST")

    def test_midi_write_read_and_token_conversion(self) -> None:
        events = [
            NoteEvent(pitch=60, beats=0.5, velocity=90),
            NoteEvent(pitch=64, beats=0.5, velocity=90),
            NoteEvent(pitch=67, beats=1.0, velocity=90),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mid_path = Path(tmp) / "sample.mid"
            write_midi_file(events, mid_path, bpm=110)
            parsed = read_midi_file(mid_path)
            self.assertEqual([e.pitch for e in parsed], [60, 64, 67])

            tokens = events_to_tokens(parsed)
            self.assertEqual(tokens, ["C4_e", "E4_e", "G4_q"])
            decoded = tokens_to_events(tokens)
            self.assertEqual([e.pitch for e in decoded], [60, 64, 67])

    def test_wav_synthesis_creates_valid_pcm_audio(self) -> None:
        events = [
            NoteEvent(pitch=60, beats=0.5, velocity=90),
            NoteEvent(pitch=-1, beats=0.25, velocity=0),
            NoteEvent(pitch=67, beats=0.5, velocity=90),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "out.wav"
            synthesize_wav(events, wav_path, bpm=120)
            self.assertTrue(wav_path.exists())
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertGreater(wf.getnframes(), 1000)


class TestLSTMTrainingAndGeneration(unittest.TestCase):
    """Tests for LSTM training convergence, checkpoint persistence, and generation."""

    def test_lstm_training_reduces_loss_and_generates_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            midi_root = Path(tmp) / "midi"
            ensure_sample_dataset(midi_root)
            sequences, files = load_midi_corpus([midi_root / "classical"])
            self.assertGreaterEqual(len(files), 4)

            vocab = sorted({tok for seq in sequences for tok in seq})
            model = MusicLSTM(vocab=vocab, embed_dim=16, hidden_dim=32, seed=7)
            summary = model.fit(sequences, epochs=8, seq_len=6, lr=0.015, seed=7)
            self.assertLess(summary.final_loss, summary.initial_loss)

            ckpt = Path(tmp) / "model.npz"
            model.save(ckpt)
            restored = MusicLSTM.load(ckpt)
            tokens, events = restored.generate_events(
                seed_tokens=sequences[0][:3],
                length=16,
                temperature=0.85,
                seed=11,
            )
            self.assertEqual(len(tokens), 19)
            self.assertGreater(len(events), 10)


class TestMusicStudioAPI(unittest.TestCase):
    """Tests for Flask UI and /api/train, /api/generate endpoints."""

    def setUp(self) -> None:
        self.client = app.test_client()

    def test_index_and_dataset_endpoints(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"AI Music Generation Studio", resp.data)

        ds = self.client.get("/api/dataset")
        self.assertEqual(ds.status_code, 200)
        data = ds.get_json()
        self.assertIn("classical", data["dataset"])
        self.assertIn("jazz", data["dataset"])

    def test_train_and_generate_endpoints(self) -> None:
        train_resp = self.client.post(
            "/api/train",
            json={"genre": "classical", "epochs": 5, "seq_len": 6},
        )
        self.assertEqual(train_resp.status_code, 200)
        train_data = train_resp.get_json()
        self.assertEqual(len(train_data["loss_history"]), 5)

        gen_resp = self.client.post(
            "/api/generate",
            json={"genre": "classical", "length": 16, "temperature": 0.85, "bpm": 112},
        )
        self.assertEqual(gen_resp.status_code, 200)
        gen_data = gen_resp.get_json()
        self.assertTrue(gen_data["midi_url"].endswith(".mid"))
        self.assertTrue(gen_data["wav_url"].endswith(".wav"))

        audio_resp = self.client.get(gen_data["wav_url"])
        self.assertEqual(audio_resp.status_code, 200)
        audio_resp.close()


if __name__ == "__main__":
    unittest.main()
