import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from database import get_characters

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

GAME_CLASSES = ["wuwa", "zzz", "hsr", "gi"]
SENTIMENT_CLASSES = ["Meta / Optimal", "F2P / Accessible", "Team Synergy", "Kit & Rotation"]

_NLP_STATE: Dict[str, Any] = {}


def _build_corpus() -> Tuple[List[str], List[int], List[str], List[int], str]:
    chars = get_characters(include_details=True)
    game_texts: List[str] = []
    game_labels: List[int] = []
    sent_texts: List[str] = []
    sent_labels: List[int] = []
    char_corpus_parts: List[str] = []

    for c in chars:
        gid = c["game_id"]
        g_idx = GAME_CLASSES.index(gid) if gid in GAME_CLASSES else 0
        b = c.get("build") or {}
        bis = " ".join(w["name"] for w in (b.get("bis_weapons") or []))
        f2p = " ".join(w["name"] for w in (b.get("f2p_weapons") or []))
        gears = " ".join(g["name"] for g in (b.get("gear_sets") or []))
        subs = " ".join(b.get("substats") or [])
        rot = b.get("rotation") or ""
        teams = " ".join(" ".join(t.get("members", [])) for t in (c.get("teams") or []))

        full_doc = (
            f"{c['name']} {gid} {c.get('element','')} {c.get('weapon_type','')} "
            f"{c.get('role','')} {bis} {f2p} {gears} {subs} {rot} {teams}"
        ).strip()
        game_texts.append(full_doc)
        game_labels.append(g_idx)

        # Also add weapon/gear focused samples so short prompts classify accurately
        if bis or gears:
            game_texts.append(f"{c['name']} {c.get('weapon_type','')} {bis} {gears}")
            game_labels.append(g_idx)

        # Sentiment / intent samples derived from character build aspects
        sent_texts.append(f"best bis signature tier {c['tier']} build {bis} {gears} {subs} for {c['name']}")
        sent_labels.append(0)  # Meta / Optimal
        sent_texts.append(f"f2p budget accessible 4 star alternative {f2p} for {c['name']}")
        sent_labels.append(1)  # F2P / Accessible
        sent_texts.append(f"best team comp teammates synergy lineup {teams} with {c['name']}")
        sent_labels.append(2)  # Team Synergy
        sent_texts.append(f"skill priority combat rotation combo kit {rot} for {c['name']}")
        sent_labels.append(3)  # Kit & Rotation

        if rot:
            char_corpus_parts.append(f"{c['name']} ({gid.upper()}, {c.get('element','')}): {rot[:180]}")

    char_corpus = "\n".join(char_corpus_parts[:120]) or "Jinhsi uses Celestial Light and Ages of Harvest in Wuthering Waves."
    return game_texts, game_labels, sent_texts, sent_labels, char_corpus


def ensure_nlp_models() -> Dict[str, Any]:
    """Build and train lightweight Keras Bidirectional LSTM classifiers + character-level RNN generator."""
    global _NLP_STATE
    if _NLP_STATE.get("ready"):
        return _NLP_STATE

    import tensorflow as tf
    from tensorflow.keras import layers

    t0 = time.perf_counter()
    game_texts, game_labels, sent_texts, sent_labels, char_corpus = _build_corpus()

    # 1. Game Routing Bidirectional LSTM Classifier
    game_vec = layers.TextVectorization(max_tokens=2500, output_mode="int", output_sequence_length=32)
    game_vec.adapt(game_texts)
    x_game = game_vec(np.array(game_texts, dtype=object))
    y_game = np.array(game_labels, dtype=np.int32)

    game_model = tf.keras.Sequential(
        [
            layers.Input(shape=(32,), dtype="int64"),
            layers.Embedding(input_dim=2500, output_dim=24, mask_zero=True),
            layers.Bidirectional(layers.LSTM(24)),
            layers.Dropout(0.2),
            layers.Dense(24, activation="relu"),
            layers.Dense(len(GAME_CLASSES), activation="softmax"),
        ],
        name="BiLSTM_Game_Classifier",
    )
    game_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    hist_game = game_model.fit(x_game, y_game, epochs=6, batch_size=32, verbose=0)

    # 2. Intent / Sentiment SimpleRNN + LSTM Hybrid Classifier
    sent_vec = layers.TextVectorization(max_tokens=1500, output_mode="int", output_sequence_length=24)
    sent_vec.adapt(sent_texts)
    x_sent = sent_vec(np.array(sent_texts, dtype=object))
    y_sent = np.array(sent_labels, dtype=np.int32)

    sent_model = tf.keras.Sequential(
        [
            layers.Input(shape=(24,), dtype="int64"),
            layers.Embedding(input_dim=1500, output_dim=16, mask_zero=True),
            layers.LSTM(20, return_sequences=True),
            layers.SimpleRNN(16),
            layers.Dense(len(SENTIMENT_CLASSES), activation="softmax"),
        ],
        name="LSTM_SimpleRNN_Intent_Sentiment",
    )
    sent_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    hist_sent = sent_model.fit(x_sent, y_sent, epochs=4, batch_size=64, verbose=0)

    # 3. Character-Level LSTM Generator
    vocab = sorted(set(char_corpus))
    char_to_idx = {ch: i for i, ch in enumerate(vocab)}
    idx_to_char = {i: ch for i, ch in enumerate(vocab)}
    seq_len = 28
    step = 3
    seqs: List[List[int]] = []
    next_chars: List[int] = []
    for i in range(0, max(0, len(char_corpus) - seq_len), step):
        seqs.append([char_to_idx[ch] for ch in char_corpus[i : i + seq_len]])
        next_chars.append(char_to_idx[char_corpus[i + seq_len]])

    x_char = np.array(seqs[:900], dtype=np.int32)
    y_char = np.array(next_chars[:900], dtype=np.int32)

    char_rnn = tf.keras.Sequential(
        [
            layers.Input(shape=(seq_len,), dtype="int32"),
            layers.Embedding(input_dim=max(len(vocab), 2), output_dim=16),
            layers.LSTM(48),
            layers.Dense(max(len(vocab), 2), activation="softmax"),
        ],
        name="CharLevel_LSTM_Generator",
    )
    char_rnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    if len(x_char) > 0:
        char_rnn.fit(x_char, y_char, epochs=4, batch_size=64, verbose=0)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    _NLP_STATE = {
        "ready": True,
        "game_vec": game_vec,
        "game_model": game_model,
        "game_acc": round(float(hist_game.history["accuracy"][-1]) * 100.0, 1),
        "sent_vec": sent_vec,
        "sent_model": sent_model,
        "sent_acc": round(float(hist_sent.history["accuracy"][-1]) * 100.0, 1),
        "char_rnn": char_rnn,
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
        "seq_len": seq_len,
        "char_corpus": char_corpus,
        "vocab_size": len(vocab),
        "corpus_docs": len(game_texts),
        "train_ms": elapsed_ms,
    }
    return _NLP_STATE


def analyze_text_nlp(text: str, generate_len: int = 110) -> Dict[str, Any]:
    """Run Bidirectional LSTM game prediction, LSTM+SimpleRNN intent/sentiment, and char-RNN generation."""
    state = ensure_nlp_models()
    clean = re.sub(r"\s+", " ", text or "").strip() or "Best build and team for Jinhsi"

    g_tokens = state["game_vec"](np.array([clean], dtype=object))
    g_probs = state["game_model"](g_tokens, training=False).numpy()[0]
    g_idx = int(np.argmax(g_probs))

    s_tokens = state["sent_vec"](np.array([clean], dtype=object))
    s_probs = state["sent_model"](s_tokens, training=False).numpy()[0]
    s_idx = int(np.argmax(s_probs))

    # Character-level RNN generation seeded from user text or corpus prefix
    generated = _generate_char_rnn(state, clean, length=min(max(generate_len, 40), 180))

    return {
        "input_text": clean,
        "predicted_game": GAME_CLASSES[g_idx],
        "game_confidence": round(float(g_probs[g_idx]) * 100.0, 1),
        "game_probabilities": {
            GAME_CLASSES[i]: round(float(g_probs[i]) * 100.0, 1) for i in range(len(GAME_CLASSES))
        },
        "predicted_intent": SENTIMENT_CLASSES[s_idx],
        "intent_confidence": round(float(s_probs[s_idx]) * 100.0, 1),
        "intent_probabilities": {
            SENTIMENT_CLASSES[i]: round(float(s_probs[i]) * 100.0, 1) for i in range(len(SENTIMENT_CLASSES))
        },
        "char_rnn_generation": generated,
        "model_metrics": {
            "game_bilstm_train_acc": state["game_acc"],
            "intent_lstm_rnn_train_acc": state["sent_acc"],
            "corpus_documents": state["corpus_docs"],
            "char_vocab_size": state["vocab_size"],
            "architecture": "TextVectorization + Embedding + BiLSTM & LSTM+SimpleRNN + Char-LSTM",
        },
    }


def _generate_char_rnn(state: Dict[str, Any], seed: str, length: int = 110) -> str:
    char_to_idx: Dict[str, int] = state["char_to_idx"]
    idx_to_char: Dict[int, str] = state["idx_to_char"]
    seq_len: int = state["seq_len"]
    model = state["char_rnn"]
    fallback_seed = state["char_corpus"][:seq_len]

    clean_seed = "".join(ch for ch in seed if ch in char_to_idx)
    if len(clean_seed) < seq_len:
        clean_seed = (fallback_seed + " " + clean_seed)[-seq_len:]
    else:
        clean_seed = clean_seed[-seq_len:]

    window = [char_to_idx.get(ch, 0) for ch in clean_seed]
    out_chars: List[str] = []
    temperature = 0.65

    for _ in range(length):
        x = np.array([window[-seq_len:]], dtype=np.int32)
        probs = model(x, training=False).numpy()[0].astype(np.float64)
        probs = np.log(np.maximum(probs, 1e-8)) / temperature
        exp_p = np.exp(probs - np.max(probs))
        probs = exp_p / np.sum(exp_p)
        next_idx = int(np.random.choice(len(probs), p=probs))
        ch = idx_to_char.get(next_idx, " ")
        out_chars.append(ch)
        window.append(next_idx)

    return clean_seed + "".join(out_chars)
