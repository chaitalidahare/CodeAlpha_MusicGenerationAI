const genreSelectEl = document.getElementById("genre-select");
const epochsInputEl = document.getElementById("epochs-input");
const epochsValEl = document.getElementById("epochs-val");
const trainBtnEl = document.getElementById("train-btn");
const trainStatsEl = document.getElementById("train-stats");
const lossChartEl = document.getElementById("loss-chart");

const lengthInputEl = document.getElementById("length-input");
const lengthValEl = document.getElementById("length-val");
const tempInputEl = document.getElementById("temp-input");
const tempValEl = document.getElementById("temp-val");
const bpmInputEl = document.getElementById("bpm-input");
const bpmValEl = document.getElementById("bpm-val");

const generateBtnEl = document.getElementById("generate-btn");
const statusMessageEl = document.getElementById("status-message");
const playerSectionEl = document.getElementById("player-section");
const audioPlayerEl = document.getElementById("audio-player");
const downloadMidiEl = document.getElementById("download-midi");
const downloadWavEl = document.getElementById("download-wav");
const noteTokensEl = document.getElementById("note-tokens");

function setStatus(message, type = "") {
    statusMessageEl.textContent = message;
    statusMessageEl.className = `status-message ${type}`.trim();
}

function renderLossChart(losses) {
    lossChartEl.innerHTML = "";
    if (!losses || losses.length < 2) {
        return;
    }

    const width = 360;
    const height = 110;
    const pad = 14;
    const minVal = Math.min(...losses);
    const maxVal = Math.max(...losses);
    const span = Math.max(maxVal - minVal, 1e-4);

    const points = losses
        .map((val, idx) => {
            const x = pad + (idx / (losses.length - 1)) * (width - 2 * pad);
            const y = height - pad - ((val - minVal) / span) * (height - 2 * pad);
            return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(" ");

    const polyline = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    polyline.setAttribute("fill", "none");
    polyline.setAttribute("stroke", "#38bdf8");
    polyline.setAttribute("stroke-width", "2.5");
    polyline.setAttribute("points", points);
    lossChartEl.appendChild(polyline);
}

epochsInputEl.addEventListener("input", () => {
    epochsValEl.textContent = epochsInputEl.value;
});
lengthInputEl.addEventListener("input", () => {
    lengthValEl.textContent = lengthInputEl.value;
});
tempInputEl.addEventListener("input", () => {
    tempValEl.textContent = Number(tempInputEl.value).toFixed(2);
});
bpmInputEl.addEventListener("input", () => {
    bpmValEl.textContent = bpmInputEl.value;
});

trainBtnEl.addEventListener("click", async () => {
    trainBtnEl.disabled = true;
    trainStatsEl.textContent = "Training LSTM on MIDI note sequences...";

    try {
        const response = await fetch("/api/train", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                genre: genreSelectEl.value,
                epochs: Number(epochsInputEl.value),
                seq_len: 8,
            }),
        });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || "Training failed.");
        }

        trainStatsEl.textContent =
            `Trained ${data.epochs} epochs on ${data.num_sequences} note windows ` +
            `(vocab: ${data.vocab_size} tokens). Loss: ${data.initial_loss} → ${data.final_loss}`;
        renderLossChart(data.loss_history);
    } catch (err) {
        trainStatsEl.textContent = err.message || "Error during model training.";
    } finally {
        trainBtnEl.disabled = false;
    }
});

generateBtnEl.addEventListener("click", async () => {
    generateBtnEl.disabled = true;
    setStatus("Composing music with LSTM...", "");

    try {
        const response = await fetch("/api/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                genre: genreSelectEl.value,
                length: Number(lengthInputEl.value),
                temperature: Number(tempInputEl.value),
                bpm: Number(bpmInputEl.value),
            }),
        });
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || "Generation failed.");
        }

        audioPlayerEl.src = data.wav_url;
        audioPlayerEl.load();
        downloadMidiEl.href = data.midi_url;
        downloadMidiEl.setAttribute("download", data.midi_filename);
        downloadWavEl.href = data.wav_url;
        downloadWavEl.setAttribute("download", data.wav_filename);

        noteTokensEl.innerHTML = "";
        for (const token of data.tokens) {
            const chip = document.createElement("span");
            chip.className = "note-chip";
            chip.textContent = token;
            noteTokensEl.appendChild(chip);
        }

        playerSectionEl.classList.remove("hidden");
        setStatus(`Generated ${data.note_count} notes in ${data.genre} style at ${data.bpm} BPM.`, "success");
    } catch (err) {
        setStatus(err.message || "Unable to generate music.", "error");
    } finally {
        generateBtnEl.disabled = false;
    }
});
