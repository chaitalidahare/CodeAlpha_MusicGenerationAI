"""Service layer coordinating MIDI dataset loading, LSTM training, and music export."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from dataset_builder import ensure_sample_dataset
from lstm_model import MusicLSTM, TrainingSummary, load_midi_corpus
from midi_utils import synthesize_wav, write_midi_file

VALID_GENRES = ("classical", "jazz", "all")


@dataclass(frozen=True)
class GeneratedTrack:
    """Metadata and output paths for a newly generated musical composition."""

    genre: str
    tokens: List[str]
    midi_filename: str
    wav_filename: str
    bpm: int
    note_count: int


class MusicStudioService:
    """Manages MIDI datasets, trained LSTM checkpoints, and audio/MIDI exports."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir)
        self.midi_root = self.base_dir / "data" / "midi"
        self.model_dir = self.base_dir / "models"
        self.generated_dir = self.base_dir / "generated"

        self.midi_root.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.generated_dir.mkdir(parents=True, exist_ok=True)

        ensure_sample_dataset(self.midi_root)

    def _genre_dirs(self, genre: str) -> List[Path]:
        if genre not in VALID_GENRES:
            raise ValueError(f"Unsupported genre '{genre}'. Choose from: {', '.join(VALID_GENRES)}.")
        if genre == "all":
            return [self.midi_root / "classical", self.midi_root / "jazz"]
        return [self.midi_root / genre]

    def get_dataset_overview(self) -> Dict[str, List[str]]:
        """Return available MIDI filenames grouped by genre."""
        overview: Dict[str, List[str]] = {}
        for genre in ("classical", "jazz"):
            gdir = self.midi_root / genre
            overview[genre] = sorted(p.name for p in gdir.glob("*.mid")) if gdir.exists() else []
        return overview

    def checkpoint_path(self, genre: str) -> Path:
        return self.model_dir / f"lstm_{genre}.npz"

    def train_model(
        self,
        genre: str = "classical",
        epochs: int = 18,
        seq_len: int = 8,
    ) -> TrainingSummary:
        """Preprocess MIDI files for the selected genre, train the LSTM, and save weights."""
        if epochs < 1 or epochs > 100:
            raise ValueError("Epochs must be between 1 and 100.")
        if seq_len < 3 or seq_len > 24:
            raise ValueError("Sequence length must be between 3 and 24.")

        sequences, _files = load_midi_corpus(self._genre_dirs(genre))
        vocab = sorted({tok for seq in sequences for tok in seq})

        model = MusicLSTM(vocab=vocab, embed_dim=24, hidden_dim=48, seed=42)
        summary = model.fit(sequences, epochs=epochs, seq_len=seq_len, lr=0.012, seed=42)
        model.save(self.checkpoint_path(genre))
        return summary

    def _load_or_train(self, genre: str) -> MusicLSTM:
        ckpt = self.checkpoint_path(genre)
        if ckpt.exists():
            return MusicLSTM.load(ckpt)
        self.train_model(genre=genre, epochs=15, seq_len=8)
        return MusicLSTM.load(ckpt)

    def generate_music(
        self,
        genre: str = "classical",
        length: int = 32,
        temperature: float = 0.85,
        bpm: int = 112,
        seed: Optional[int] = None,
    ) -> GeneratedTrack:
        """Generate a new sequence using the trained LSTM and export MIDI + WAV files."""
        if genre not in VALID_GENRES:
            raise ValueError(f"Unsupported genre '{genre}'.")
        if length < 8 or length > 128:
            raise ValueError("Note length must be between 8 and 128.")
        if bpm < 50 or bpm > 200:
            raise ValueError("Tempo (BPM) must be between 50 and 200.")

        model = self._load_or_train(genre)
        sequences, _ = load_midi_corpus(self._genre_dirs(genre))
        seed_tokens: Sequence[str] = sequences[0][:4]

        tokens, events = model.generate_events(
            seed_tokens=seed_tokens,
            length=length,
            temperature=temperature,
            seed=seed,
        )

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        midi_name = f"composition_{genre}_{stamp}.mid"
        wav_name = f"composition_{genre}_{stamp}.wav"

        program = 4 if genre == "jazz" else 0
        write_midi_file(events, self.generated_dir / midi_name, bpm=bpm, program=program)
        synthesize_wav(events, self.generated_dir / wav_name, bpm=bpm)

        return GeneratedTrack(
            genre=genre,
            tokens=tokens,
            midi_filename=midi_name,
            wav_filename=wav_name,
            bpm=bpm,
            note_count=len(events),
        )
