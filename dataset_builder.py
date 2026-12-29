"""Build a starter dataset of Classical and Jazz MIDI files for LSTM training."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

from midi_utils import NoteEvent, note_name_to_midi, write_midi_file


def _phrase(pairs: Sequence[tuple[str, float]], velocity: int = 90) -> List[NoteEvent]:
    """Convert (note_name, beats) pairs into NoteEvent instances."""
    return [NoteEvent(pitch=note_name_to_midi(name), beats=beats, velocity=velocity) for name, beats in pairs]


CLASSICAL_PIECES: Dict[str, List[NoteEvent]] = {
    "bach_prelude_c_major.mid": _phrase(
        [
            ("C4", 0.5), ("E4", 0.5), ("G4", 0.5), ("C5", 0.5),
            ("E5", 0.5), ("G4", 0.5), ("C5", 0.5), ("E5", 0.5),
            ("C4", 0.5), ("D4", 0.5), ("A4", 0.5), ("D5", 0.5),
            ("F5", 0.5), ("A4", 0.5), ("D5", 0.5), ("F5", 0.5),
            ("B3", 0.5), ("D4", 0.5), ("G4", 0.5), ("D5", 0.5),
            ("F5", 0.5), ("G4", 0.5), ("D5", 0.5), ("F5", 0.5),
            ("C4", 0.5), ("E4", 0.5), ("G4", 0.5), ("C5", 0.5),
            ("E5", 1.0), ("C5", 1.0),
        ],
        velocity=88,
    ),
    "beethoven_minor_motif.mid": _phrase(
        [
            ("A4", 0.5), ("C5", 0.5), ("E5", 0.5), ("A4", 0.5),
            ("C5", 0.5), ("E5", 0.5), ("A4", 0.5), ("C5", 0.5),
            ("F4", 0.5), ("A4", 0.5), ("D5", 0.5), ("F4", 0.5),
            ("G4", 0.5), ("B4", 0.5), ("E5", 1.0),
            ("E5", 0.5), ("D5", 0.5), ("C5", 0.5), ("B4", 0.5),
            ("A4", 1.0), ("E4", 0.5), ("A4", 1.0),
        ],
        velocity=94,
    ),
    "mozart_minuet_g.mid": _phrase(
        [
            ("G4", 1.0), ("C4", 0.5), ("D4", 0.5), ("E4", 0.5), ("F4", 0.5),
            ("G4", 1.0), ("C4", 1.0), ("C4", 1.0),
            ("A4", 1.0), ("F4", 0.5), ("G4", 0.5), ("A4", 0.5), ("B4", 0.5),
            ("C5", 1.0), ("C4", 1.0), ("C4", 1.0),
            ("F4", 1.0), ("G4", 0.5), ("F4", 0.5), ("E4", 0.5), ("D4", 0.5),
            ("E4", 1.0), ("D4", 1.0), ("C4", 2.0),
        ],
        velocity=86,
    ),
    "chopin_waltz_phrase.mid": _phrase(
        [
            ("E5", 1.0), ("D#5", 0.5), ("E5", 0.5), ("B4", 1.0),
            ("C5", 1.0), ("A4", 1.0), ("REST", 0.5), ("E4", 0.5),
            ("A4", 1.0), ("B4", 0.5), ("C5", 0.5), ("D5", 1.0),
            ("E5", 1.0), ("C5", 1.0), ("A4", 1.0),
            ("G4", 0.5), ("A4", 0.5), ("B4", 1.0), ("E5", 1.0),
            ("D5", 0.5), ("C5", 0.5), ("B4", 1.0), ("A4", 2.0),
        ],
        velocity=84,
    ),
}

JAZZ_PIECES: Dict[str, List[NoteEvent]] = {
    "jazz_ii_v_i_swing.mid": _phrase(
        [
            ("D4", 0.5), ("F4", 0.5), ("A4", 0.5), ("C5", 0.5),
            ("B4", 0.5), ("G4", 0.5), ("F4", 0.5), ("D4", 0.5),
            ("E4", 0.5), ("G4", 0.5), ("B4", 0.5), ("D5", 0.5),
            ("C5", 1.0), ("A4", 0.5), ("G4", 0.5),
            ("F4", 0.5), ("A4", 0.5), ("C5", 0.5), ("E5", 0.5),
            ("D5", 0.5), ("B4", 0.5), ("G4", 1.0), ("E4", 1.0),
        ],
        velocity=92,
    ),
    "blue_note_groove.mid": _phrase(
        [
            ("C4", 0.5), ("D#4", 0.5), ("F4", 0.5), ("F#4", 0.5),
            ("G4", 1.0), ("A#4", 0.5), ("C5", 0.5),
            ("A#4", 0.5), ("G4", 0.5), ("F#4", 0.5), ("F4", 0.5),
            ("D#4", 1.0), ("C4", 1.0),
            ("REST", 0.5), ("G4", 0.5), ("A#4", 0.5), ("C5", 0.5),
            ("D#5", 1.0), ("C5", 0.5), ("G4", 1.0), ("C4", 1.0),
        ],
        velocity=95,
    ),
    "dorian_midnight_walk.mid": _phrase(
        [
            ("D4", 0.5), ("E4", 0.5), ("F4", 0.5), ("G4", 0.5),
            ("A4", 1.0), ("B4", 0.5), ("C5", 0.5),
            ("D5", 1.0), ("C5", 0.5), ("B4", 0.5),
            ("A4", 0.5), ("G4", 0.5), ("F4", 0.5), ("E4", 0.5),
            ("D4", 1.0), ("F4", 0.5), ("A4", 0.5),
            ("C5", 0.5), ("B4", 0.5), ("A4", 1.0), ("D4", 1.0),
        ],
        velocity=90,
    ),
    "bebop_turnaround.mid": _phrase(
        [
            ("G4", 0.5), ("A4", 0.5), ("B4", 0.5), ("D5", 0.5),
            ("C5", 0.5), ("B4", 0.5), ("A4", 0.5), ("G4", 0.5),
            ("F#4", 0.5), ("G4", 0.5), ("A4", 0.5), ("C5", 0.5),
            ("B4", 1.0), ("G4", 0.5), ("E4", 0.5),
            ("D4", 0.5), ("F4", 0.5), ("A4", 0.5), ("C5", 0.5),
            ("B4", 0.5), ("G4", 1.0), ("C4", 1.0),
        ],
        velocity=92,
    ),
}


def ensure_sample_dataset(base_dir: Path | str) -> Dict[str, List[Path]]:
    """Create starter Classical and Jazz MIDI files if they do not exist yet."""
    root = Path(base_dir)
    created: Dict[str, List[Path]] = {"classical": [], "jazz": []}

    for genre, pieces, program in (
        ("classical", CLASSICAL_PIECES, 0),  # Acoustic Grand Piano
        ("jazz", JAZZ_PIECES, 4),            # Electric Piano 1
    ):
        genre_dir = root / genre
        genre_dir.mkdir(parents=True, exist_ok=True)
        for filename, events in pieces.items():
            file_path = genre_dir / filename
            if not file_path.exists():
                write_midi_file(events, file_path, bpm=112 if genre == "classical" else 120, program=program)
            created[genre].append(file_path)

    return created


if __name__ == "__main__":
    default_dir = Path(__file__).resolve().parent / "data" / "midi"
    result = ensure_sample_dataset(default_dir)
    for style, paths in result.items():
        print(f"{style}: {len(paths)} MIDI files ready")
