"""Flask web application for LSTM-based AI Music Generation."""

from __future__ import annotations

import os
from pathlib import Path
from flask import Flask, jsonify, render_template, request, send_from_directory

from music_service import MusicStudioService

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
studio = MusicStudioService(BASE_DIR)


@app.route("/", methods=["GET"])
def index():
    """Render the AI Music Generation Studio web interface."""
    return render_template("index.html", dataset=studio.get_dataset_overview())


@app.route("/api/dataset", methods=["GET"])
def api_dataset():
    """Return available MIDI dataset files by genre."""
    return jsonify({"dataset": studio.get_dataset_overview()})


@app.route("/api/train", methods=["POST"])
def api_train():
    """Train the LSTM neural network on the chosen MIDI dataset."""
    payload = request.get_json(silent=True) or {}
    genre = str(payload.get("genre", "classical")).lower()
    try:
        epochs = int(payload.get("epochs", 18))
        seq_len = int(payload.get("seq_len", 8))
        summary = studio.train_model(genre=genre, epochs=epochs, seq_len=seq_len)
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(
        {
            "genre": genre,
            "epochs": summary.epochs,
            "vocab_size": summary.vocab_size,
            "num_sequences": summary.num_sequences,
            "initial_loss": summary.initial_loss,
            "final_loss": summary.final_loss,
            "loss_history": summary.loss_history,
        }
    )


@app.route("/api/generate", methods=["POST"])
def api_generate():
    """Generate a new musical sequence and return MIDI + WAV download/playback URLs."""
    payload = request.get_json(silent=True) or {}
    genre = str(payload.get("genre", "classical")).lower()
    try:
        length = int(payload.get("length", 32))
        temperature = float(payload.get("temperature", 0.85))
        bpm = int(payload.get("bpm", 112))
        track = studio.generate_music(
            genre=genre,
            length=length,
            temperature=temperature,
            bpm=bpm,
        )
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(
        {
            "genre": track.genre,
            "bpm": track.bpm,
            "note_count": track.note_count,
            "tokens": track.tokens,
            "midi_url": f"/generated/{track.midi_filename}",
            "wav_url": f"/generated/{track.wav_filename}",
            "midi_filename": track.midi_filename,
            "wav_filename": track.wav_filename,
        }
    )


@app.route("/generated/<path:filename>", methods=["GET"])
def serve_generated(filename: str):
    """Serve generated MIDI and WAV files for browser playback or download."""
    return send_from_directory(studio.generated_dir, filename)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5002"))
    app.run(host="127.0.0.1", port=port, debug=False)
