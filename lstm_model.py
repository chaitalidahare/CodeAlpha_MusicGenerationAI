"""NumPy LSTM neural network for symbolic MIDI music sequence generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from midi_utils import NoteEvent, events_to_tokens, read_midi_file, tokens_to_events


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


@dataclass
class TrainingSummary:
    """Metrics and metadata captured from training the LSTM music generator."""

    epochs: int
    vocab_size: int
    num_sequences: int
    initial_loss: float
    final_loss: float
    loss_history: List[float]


def load_midi_corpus(
    midi_dirs: Sequence[Path | str],
) -> Tuple[List[List[str]], List[str]]:
    """Read MIDI files and preprocess them into discrete note-duration token sequences."""
    sequences: List[List[str]] = []
    file_names: List[str] = []

    for directory in midi_dirs:
        dir_path = Path(directory)
        if not dir_path.exists():
            continue
        for midi_file in sorted(dir_path.glob("*.mid")):
            events = read_midi_file(midi_file)
            tokens = events_to_tokens(events)
            if len(tokens) >= 4:
                sequences.append(tokens)
                file_names.append(midi_file.name)

    if not sequences:
        raise ValueError("No valid MIDI sequences found for training.")
    return sequences, file_names


def build_training_windows(
    token_sequences: Sequence[Sequence[str]],
    token_to_idx: Dict[str, int],
    seq_len: int = 8,
) -> List[Tuple[List[int], List[int]]]:
    """Create sliding-window (input_ids, target_ids) training pairs from note sequences."""
    windows: List[Tuple[List[int], List[int]]] = []
    for seq in token_sequences:
        ids = [token_to_idx[tok] for tok in seq if tok in token_to_idx]
        if len(ids) < 2:
            continue
        if len(ids) <= seq_len:
            windows.append((ids[:-1], ids[1:]))
            continue
        for start in range(0, len(ids) - seq_len):
            x_seq = ids[start : start + seq_len]
            y_seq = ids[start + 1 : start + seq_len + 1]
            windows.append((x_seq, y_seq))
    return windows


class MusicLSTM:
    """Character/token-level LSTM neural network implemented with NumPy and Adam."""

    def __init__(
        self,
        vocab: Sequence[str],
        embed_dim: int = 24,
        hidden_dim: int = 48,
        seed: int = 42,
    ) -> None:
        self.vocab: List[str] = list(vocab)
        self.vocab_size = len(self.vocab)
        self.token_to_idx: Dict[str, int] = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.idx_to_token: Dict[int, str] = {idx: tok for idx, tok in enumerate(self.vocab)}

        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        rng = np.random.default_rng(seed)

        concat_dim = embed_dim + hidden_dim
        scale_emb = 0.1
        scale_z = np.sqrt(2.0 / (concat_dim + hidden_dim))
        scale_y = np.sqrt(2.0 / (hidden_dim + self.vocab_size))

        self.params: Dict[str, np.ndarray] = {
            "W_emb": rng.normal(0.0, scale_emb, size=(self.vocab_size, embed_dim)),
            "W_z": rng.normal(0.0, scale_z, size=(4 * hidden_dim, concat_dim)),
            "b_z": np.zeros(4 * hidden_dim, dtype=np.float64),
            "W_y": rng.normal(0.0, scale_y, size=(self.vocab_size, hidden_dim)),
            "b_y": np.zeros(self.vocab_size, dtype=np.float64),
        }
        # Initialize forget-gate bias to 1.0 to preserve long-range musical phrasing
        self.params["b_z"][hidden_dim : 2 * hidden_dim] = 1.0

        self._adam_m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_step = 0

    def _forward_sequence(
        self, input_ids: Sequence[int]
    ) -> Tuple[List[np.ndarray], List[Dict[str, np.ndarray]]]:
        """Run LSTM forward pass across a sequence of token indices."""
        h = np.zeros(self.hidden_dim, dtype=np.float64)
        c = np.zeros(self.hidden_dim, dtype=np.float64)
        probs_list: List[np.ndarray] = []
        cache: List[Dict[str, np.ndarray]] = []

        H = self.hidden_dim
        for idx in input_ids:
            x = self.params["W_emb"][idx]
            concat = np.concatenate([x, h])
            gates = self.params["W_z"] @ concat + self.params["b_z"]

            i_gate = _sigmoid(gates[0:H])
            f_gate = _sigmoid(gates[H : 2 * H])
            g_gate = np.tanh(gates[2 * H : 3 * H])
            o_gate = _sigmoid(gates[3 * H : 4 * H])

            c_prev = c
            c = f_gate * c_prev + i_gate * g_gate
            tanh_c = np.tanh(c)
            h = o_gate * tanh_c

            logits = self.params["W_y"] @ h + self.params["b_y"]
            probs = _softmax(logits)
            probs_list.append(probs)

            cache.append(
                {
                    "idx": np.array(idx, dtype=np.int64),
                    "concat": concat,
                    "c_prev": c_prev,
                    "i": i_gate,
                    "f": f_gate,
                    "g": g_gate,
                    "o": o_gate,
                    "tanh_c": tanh_c,
                    "h": h,
                    "probs": probs,
                }
            )

        return probs_list, cache

    def _backward_sequence(
        self, target_ids: Sequence[int], cache: Sequence[Dict[str, np.ndarray]]
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """Run Backpropagation Through Time (BPTT) and return loss + gradients."""
        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        H = self.hidden_dim
        E = self.embed_dim

        dh_next = np.zeros(H, dtype=np.float64)
        dc_next = np.zeros(H, dtype=np.float64)
        total_loss = 0.0

        for t in reversed(range(len(target_ids))):
            step = cache[t]
            target = target_ids[t]
            probs = step["probs"]
            total_loss += -float(np.log(max(probs[target], 1e-12)))

            d_logits = probs.copy()
            d_logits[target] -= 1.0

            grads["W_y"] += np.outer(d_logits, step["h"])
            grads["b_y"] += d_logits

            dh = self.params["W_y"].T @ d_logits + dh_next
            do = dh * step["tanh_c"]
            dc = dh * step["o"] * (1.0 - step["tanh_c"] ** 2) + dc_next

            df = dc * step["c_prev"]
            di = dc * step["g"]
            dg = dc * step["i"]
            dc_next = dc * step["f"]

            da_i = di * step["i"] * (1.0 - step["i"])
            da_f = df * step["f"] * (1.0 - step["f"])
            da_g = dg * (1.0 - step["g"] ** 2)
            da_o = do * step["o"] * (1.0 - step["o"])
            dz = np.concatenate([da_i, da_f, da_g, da_o])

            grads["W_z"] += np.outer(dz, step["concat"])
            grads["b_z"] += dz

            d_concat = self.params["W_z"].T @ dz
            dx = d_concat[:E]
            dh_next = d_concat[E:]
            grads["W_emb"][int(step["idx"])] += dx

        seq_count = max(1, len(target_ids))
        for key in grads:
            grads[key] = np.clip(grads[key] / seq_count, -5.0, 5.0)

        return total_loss / seq_count, grads

    def _adam_update(self, grads: Dict[str, np.ndarray], lr: float = 0.01) -> None:
        """Apply one Adam optimization step."""
        self._adam_step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        t = self._adam_step

        for key, param in self.params.items():
            g = grads[key]
            self._adam_m[key] = beta1 * self._adam_m[key] + (1.0 - beta1) * g
            self._adam_v[key] = beta2 * self._adam_v[key] + (1.0 - beta2) * (g * g)

            m_hat = self._adam_m[key] / (1.0 - beta1 ** t)
            v_hat = self._adam_v[key] / (1.0 - beta2 ** t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(
        self,
        token_sequences: Sequence[Sequence[str]],
        epochs: int = 18,
        seq_len: int = 8,
        lr: float = 0.012,
        seed: int = 42,
    ) -> TrainingSummary:
        """Train the LSTM on preprocessed MIDI token sequences."""
        windows = build_training_windows(token_sequences, self.token_to_idx, seq_len=seq_len)
        if not windows:
            raise ValueError("Not enough musical notes to build training sequences.")

        rng = np.random.default_rng(seed)
        loss_history: List[float] = []

        for _epoch in range(max(1, epochs)):
            order = rng.permutation(len(windows))
            epoch_loss = 0.0
            for idx in order:
                x_ids, y_ids = windows[int(idx)]
                _probs, cache = self._forward_sequence(x_ids)
                loss, grads = self._backward_sequence(y_ids, cache)
                self._adam_update(grads, lr=lr)
                epoch_loss += loss
            loss_history.append(round(epoch_loss / len(windows), 4))

        return TrainingSummary(
            epochs=max(1, epochs),
            vocab_size=self.vocab_size,
            num_sequences=len(windows),
            initial_loss=loss_history[0],
            final_loss=loss_history[-1],
            loss_history=loss_history,
        )

    def generate_tokens(
        self,
        seed_tokens: Optional[Sequence[str]] = None,
        length: int = 32,
        temperature: float = 0.85,
        seed: Optional[int] = None,
    ) -> List[str]:
        """Autoregressively sample a new sequence of musical note tokens."""
        rng = np.random.default_rng(seed)
        temp = max(0.2, min(2.0, float(temperature)))

        if seed_tokens:
            seed_ids = [self.token_to_idx[t] for t in seed_tokens if t in self.token_to_idx]
        else:
            seed_ids = []

        if not seed_ids:
            seed_ids = [int(rng.integers(0, self.vocab_size))]

        h = np.zeros(self.hidden_dim, dtype=np.float64)
        c = np.zeros(self.hidden_dim, dtype=np.float64)
        H = self.hidden_dim

        generated_ids: List[int] = list(seed_ids)

        def step(idx: int, h_cur: np.ndarray, c_cur: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            x = self.params["W_emb"][idx]
            concat = np.concatenate([x, h_cur])
            gates = self.params["W_z"] @ concat + self.params["b_z"]
            i_g = _sigmoid(gates[0:H])
            f_g = _sigmoid(gates[H : 2 * H])
            g_g = np.tanh(gates[2 * H : 3 * H])
            o_g = _sigmoid(gates[3 * H : 4 * H])
            c_next = f_g * c_cur + i_g * g_g
            h_next = o_g * np.tanh(c_next)
            logits = self.params["W_y"] @ h_next + self.params["b_y"]
            return logits, h_next, c_next

        last_logits = np.zeros(self.vocab_size, dtype=np.float64)
        for idx in seed_ids:
            last_logits, h, c = step(idx, h, c)

        for _ in range(max(1, length)):
            scaled = last_logits / temp
            probs = _softmax(scaled)
            next_idx = int(rng.choice(self.vocab_size, p=probs))
            generated_ids.append(next_idx)
            last_logits, h, c = step(next_idx, h, c)

        return [self.idx_to_token[i] for i in generated_ids[: len(seed_ids) + length]]

    def generate_events(
        self,
        seed_tokens: Optional[Sequence[str]] = None,
        length: int = 32,
        temperature: float = 0.85,
        seed: Optional[int] = None,
    ) -> Tuple[List[str], List[NoteEvent]]:
        """Generate tokens and decode them into NoteEvent objects."""
        tokens = self.generate_tokens(
            seed_tokens=seed_tokens,
            length=length,
            temperature=temperature,
            seed=seed,
        )
        return tokens, tokens_to_events(tokens)

    def save(self, checkpoint_path: Path | str) -> Path:
        """Persist trained LSTM weights and vocabulary to a compressed .npz archive."""
        out = Path(checkpoint_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            vocab=np.array(self.vocab, dtype=str),
            embed_dim=np.array([self.embed_dim], dtype=np.int64),
            hidden_dim=np.array([self.hidden_dim], dtype=np.int64),
            **self.params,
        )
        return out

    @classmethod
    def load(cls, checkpoint_path: Path | str) -> "MusicLSTM":
        """Restore a trained MusicLSTM instance from a .npz checkpoint."""
        archive = np.load(Path(checkpoint_path), allow_pickle=False)
        vocab = [str(item) for item in archive["vocab"].tolist()]
        embed_dim = int(archive["embed_dim"][0])
        hidden_dim = int(archive["hidden_dim"][0])
        model = cls(vocab=vocab, embed_dim=embed_dim, hidden_dim=hidden_dim)
        for key in model.params:
            model.params[key] = archive[key].astype(np.float64)
        return model
