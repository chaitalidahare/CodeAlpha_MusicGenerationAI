# AI Music Generation Studio

A deep-learning symbolic music generator built with Python, NumPy, and Flask that trains an LSTM neural network on Classical and Jazz MIDI files to compose new melodies and export playable MIDI and WAV audio.

## Features
- Curated Classical and Jazz MIDI dataset (`data/midi/`) with a custom Standard MIDI parser and writer
- Note-duration tokenization (`C4_q`, `E4_e`, `REST_e`) and sliding-window sequence preprocessing
- NumPy LSTM neural network trained with Backpropagation Through Time (BPTT) and Adam optimizer
- Temperature-controlled music generation with instant `.mid` export and `.wav` audio synthesis
- Interactive web studio with live training loss chart and built-in audio player

## Tech Stack
- **Deep Learning & Audio:** Python, NumPy, Standard MIDI (SMF) & Wave PCM synthesis
- **Backend & Frontend:** Flask, HTML, CSS, JavaScript

## Project Structure
```text
├── app.py                  # Flask server & REST endpoints
├── dataset_builder.py      # Classical & Jazz MIDI dataset generator
├── lstm_model.py           # LSTM neural network, BPTT & sampling
├── midi_utils.py           # MIDI parser/writer, tokenization & WAV synth
├── music_service.py        # Training, checkpointing & export service
├── requirements.txt        # Python dependencies
├── data/
│   └── midi/               # Classical & Jazz training MIDI files
├── templates/
│   └── index.html          # Music studio web interface
├── static/
│   ├── style.css           # Responsive dark-theme styling
│   └── script.js           # Training chart, player & controls
└── tests/
    └── test_music_ai.py    # Unit & API endpoint tests
```
