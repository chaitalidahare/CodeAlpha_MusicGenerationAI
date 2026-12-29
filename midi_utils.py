"""Standard MIDI file parser, writer, token preprocessor, and WAV audio synthesizer."""

from __future__ import annotations

import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_TO_OFFSET = {name: idx for idx, name in enumerate(NOTE_NAMES)}

DURATION_STEPS: Dict[str, float] = {
    "s": 0.25,  # sixteenth note (beats)
    "e": 0.5,   # eighth note
    "q": 1.0,   # quarter note
    "h": 2.0,   # half note
}


@dataclass(frozen=True)
class NoteEvent:
    """Single musical note or rest event with MIDI pitch and duration in beats."""

    pitch: int  # 0..127, or -1 for rest
    beats: float
    velocity: int = 90


def midi_to_note_name(pitch: int) -> str:
    """Convert a MIDI pitch number (0..127) to scientific pitch notation (e.g. C4)."""
    if pitch < 0:
        return "REST"
    octave = (pitch // 12) - 1
    return f"{NOTE_NAMES[pitch % 12]}{octave}"


def note_name_to_midi(name: str) -> int:
    """Convert scientific pitch notation (e.g. C#4) or REST back to MIDI pitch."""
    if name == "REST":
        return -1
    if len(name) >= 3 and name[1] == "#":
        pitch_cls, octave_str = name[:2], name[2:]
    else:
        pitch_cls, octave_str = name[:1], name[1:]
    octave = int(octave_str)
    return (octave + 1) * 12 + NOTE_TO_OFFSET[pitch_cls]


def quantize_duration(beats: float) -> str:
    """Map a continuous beat duration to the nearest rhythmic token suffix."""
    return min(DURATION_STEPS.keys(), key=lambda key: abs(DURATION_STEPS[key] - beats))


def events_to_tokens(events: Sequence[NoteEvent]) -> List[str]:
    """Encode NoteEvent objects into discrete vocabulary tokens such as 'C4_q'."""
    tokens: List[str] = []
    for ev in events:
        note_str = midi_to_note_name(ev.pitch)
        dur_key = quantize_duration(ev.beats)
        tokens.append(f"{note_str}_{dur_key}")
    return tokens


def tokens_to_events(tokens: Sequence[str], default_velocity: int = 90) -> List[NoteEvent]:
    """Decode discrete tokens back into NoteEvent objects."""
    events: List[NoteEvent] = []
    for token in tokens:
        if "_" not in token:
            continue
        note_part, dur_part = token.rsplit("_", 1)
        try:
            pitch = note_name_to_midi(note_part)
        except (KeyError, ValueError):
            continue
        beats = DURATION_STEPS.get(dur_part, 1.0)
        events.append(NoteEvent(pitch=pitch, beats=beats, velocity=default_velocity))
    return events


def _encode_vlq(value: int) -> bytes:
    """Encode a non-negative integer as a MIDI variable-length quantity."""
    chunks = [value & 0x7F]
    value >>= 7
    while value > 0:
        chunks.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(chunks))


def _decode_vlq(data: bytes, offset: int) -> Tuple[int, int]:
    """Decode a MIDI variable-length quantity starting at offset."""
    value = 0
    while offset < len(data):
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not (byte & 0x80):
            break
    return value, offset


def write_midi_file(
    events: Sequence[NoteEvent],
    output_path: Path | str,
    bpm: int = 110,
    ticks_per_beat: int = 480,
    program: int = 0,
) -> Path:
    """Write a sequence of NoteEvents to a standard SMF Format 0 MIDI file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    track_bytes = bytearray()
    microseconds_per_beat = int(60_000_000 / max(bpm, 30))
    # Tempo meta event
    track_bytes.extend(_encode_vlq(0))
    track_bytes.extend(b"\xFF\x51\x03")
    track_bytes.extend(microseconds_per_beat.to_bytes(3, "big"))

    # Program change (instrument) on channel 0
    track_bytes.extend(_encode_vlq(0))
    track_bytes.extend(bytes([0xC0, program & 0x7F]))

    pending_rest_ticks = 0
    for ev in events:
        dur_ticks = max(1, int(round(ev.beats * ticks_per_beat)))
        if ev.pitch < 0:
            pending_rest_ticks += dur_ticks
            continue

        pitch = max(0, min(127, ev.pitch))
        velocity = max(1, min(127, ev.velocity))
        track_bytes.extend(_encode_vlq(pending_rest_ticks))
        track_bytes.extend(bytes([0x90, pitch, velocity]))
        pending_rest_ticks = 0

        track_bytes.extend(_encode_vlq(dur_ticks))
        track_bytes.extend(bytes([0x80, pitch, 0]))

    # End of track meta event
    track_bytes.extend(_encode_vlq(pending_rest_ticks))
    track_bytes.extend(b"\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    track_chunk = b"MTrk" + struct.pack(">I", len(track_bytes)) + bytes(track_bytes)
    out.write_bytes(header + track_chunk)
    return out


def read_midi_file(midi_path: Path | str) -> List[NoteEvent]:
    """Parse a Standard MIDI File into an ordered sequence of NoteEvents."""
    data = Path(midi_path).read_bytes()
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError(f"Invalid MIDI file header: {midi_path}")

    header_len, _fmt, num_tracks, ticks_per_beat = struct.unpack(">IHHH", data[4:14])
    offset = 8 + header_len

    all_notes: List[Tuple[int, int, int, int]] = []  # (start_tick, end_tick, pitch, velocity)

    for _ in range(num_tracks):
        if offset + 8 > len(data) or data[offset : offset + 4] != b"MTrk":
            break
        track_len = struct.unpack(">I", data[offset + 4 : offset + 8])[0]
        track_end = min(len(data), offset + 8 + track_len)
        pos = offset + 8

        abs_tick = 0
        running_status = 0
        active_notes: Dict[int, Tuple[int, int]] = {}

        while pos < track_end:
            delta, pos = _decode_vlq(data, pos)
            abs_tick += delta
            if pos >= track_end:
                break

            status = data[pos]
            if status < 0x80:
                status = running_status
            else:
                pos += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if pos >= track_end:
                    break
                _meta_type = data[pos]
                pos += 1
                meta_len, pos = _decode_vlq(data, pos)
                pos += meta_len
                continue
            if status in (0xF0, 0xF7):
                sysex_len, pos = _decode_vlq(data, pos)
                pos += sysex_len
                continue

            msg_type = status & 0xF0
            if msg_type in (0xC0, 0xD0):
                pos += 1
                continue

            if pos + 1 >= track_end:
                break
            d1, d2 = data[pos], data[pos + 1]
            pos += 2

            if msg_type == 0x90 and d2 > 0:
                active_notes[d1] = (abs_tick, d2)
            elif msg_type == 0x80 or (msg_type == 0x90 and d2 == 0):
                if d1 in active_notes:
                    start_t, vel = active_notes.pop(d1)
                    if abs_tick > start_t:
                        all_notes.append((start_t, abs_tick, d1, vel))

        offset = track_end

    if not all_notes:
        return []

    all_notes.sort(key=lambda item: (item[0], item[2]))
    events: List[NoteEvent] = []
    cursor_tick = 0
    for start_t, end_t, pitch, vel in all_notes:
        if start_t > cursor_tick:
            rest_beats = (start_t - cursor_tick) / ticks_per_beat
            if rest_beats >= 0.2:
                events.append(NoteEvent(pitch=-1, beats=rest_beats, velocity=0))
        note_beats = max(0.25, (end_t - start_t) / ticks_per_beat)
        events.append(NoteEvent(pitch=pitch, beats=note_beats, velocity=vel))
        cursor_tick = max(cursor_tick, end_t)

    return events


def synthesize_wav(
    events: Sequence[NoteEvent],
    output_path: Path | str,
    bpm: int = 110,
    sample_rate: int = 22050,
) -> Path:
    """Synthesize a sequence of NoteEvents into a playable 16-bit PCM WAV file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    sec_per_beat = 60.0 / max(bpm, 30)
    segments: List[np.ndarray] = []

    for ev in events:
        duration_sec = max(0.08, ev.beats * sec_per_beat)
        num_samples = int(duration_sec * sample_rate)
        if ev.pitch < 0:
            segments.append(np.zeros(num_samples, dtype=np.float32))
            continue

        freq = 440.0 * (2.0 ** ((ev.pitch - 69) / 12.0))
        t = np.linspace(0.0, duration_sec, num_samples, endpoint=False, dtype=np.float32)

        # Warm electric-piano harmonic blend + exponential decay envelope
        wave_data = (
            0.68 * np.sin(2.0 * math.pi * freq * t)
            + 0.22 * np.sin(2.0 * math.pi * 2.0 * freq * t)
            + 0.10 * np.sin(2.0 * math.pi * 3.0 * freq * t)
        )
        attack_samples = max(1, int(0.015 * sample_rate))
        envelope = np.exp(-3.2 * t / max(duration_sec, 0.15))
        envelope[:attack_samples] *= np.linspace(0.0, 1.0, attack_samples, dtype=np.float32)

        amp = (ev.velocity / 127.0) * 0.45
        segments.append((wave_data * envelope * amp).astype(np.float32))

    audio = np.concatenate(segments) if segments else np.zeros(sample_rate // 2, dtype=np.float32)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.95:
        audio = audio * (0.95 / peak)

    pcm = np.clip(audio * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(out), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())

    return out
