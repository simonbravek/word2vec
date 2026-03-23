import re
from collections import Counter
from itertools import chain
from typing import Generator

import matplotlib.pyplot as plt
import numpy as np
from nltk.corpus import brown, gutenberg, reuters
from numba import njit
from tqdm import tqdm

from config import *

# Single RNG instance (faster, reproducible if seeded)
# Seed for reproducibility while debugging.
# If you want nondeterminism, remove the seed.
rng = np.random.default_rng(0)


# the ' problen to solve I'm
class CorpusVocabulary:
    def __init__(self, raw_tokens, max_size: int = 10_000, unk_token: str = "<UNK>"):
        valid_characters = re.compile(r"^[a-z']+$")
        all_counts = Counter()
        self.clean_tokens = []
        for token in raw_tokens:
            token = token.strip().lower()
            if valid_characters.match(token):
                self.clean_tokens.append(token)
                all_counts[token] += 1

        # Limit vocab and add the unknown token.
        self.vocab, counts = map(list, zip(*all_counts.most_common(max_size - 1)))
        unk_count = sum(all_counts.values()) - sum(counts)
        self.vocab = [unk_token] + self.vocab
        self.vocab_length = len(self.vocab)
        counts = [unk_count] + counts
        self.counts = np.asarray(counts, dtype=np.int32)

        # Generate mapping
        self.id_to_word = []
        self.word_to_id = {}
        for index, word in enumerate(self.vocab):
            self.id_to_word.append(word)
            self.word_to_id[word] = index

        # Create the encoded words (list of ids)
        self.encoded_words = np.fromiter(
            (
                self.word_to_id.get(token, self.word_to_id[unk_token])
                for token in self.clean_tokens
            ),
            dtype=np.int32,
        )
        self.training_words = self.encoded_words

        # Negative subsampling
        normalised_counts = np.power(self.counts, np.float32(LINEARISER_POWER))
        self.cdf = np.cumsum(normalised_counts / normalised_counts.sum())
        self.cdf[-1] = ONE

    # Subsampling to eliminate frequent words randomly
    # Could be done once, during every epoch or each iteration to improve data diversity
    def subsample(self, threshold=SUBSAMPLING_THRESHOLD):
        frequencies = self.counts / self.counts.sum()
        # No need for max(0, p) as the negative result does not break the logic
        probabilities = ONE - np.sqrt(threshold / frequencies)
        mask = (
            rng.random(self.encoded_words.size, dtype=np.float32)
            > probabilities[self.encoded_words]
        )
        return self.encoded_words[mask]


@njit(cache=True, fastmath=True)
def sigmoid1(x):
    # Numerically stable scalar sigmoid.
    if x >= 0.0:
        z = np.exp(-x)
        return 1.0 / (1.0 + z)
    z = np.exp(x)
    return z / (1.0 + z)


@njit(cache=True, fastmath=True)
def softplus1(x):
    # Stable scalar softplus: log(1 + exp(x))
    if x > 0.0:
        return x + np.log1p(np.exp(-x))
    return np.log1p(np.exp(x))


@njit(cache=True, fastmath=True)
def dot_rows(a, ai, b, bi):
    s = 0.0
    for k in range(a.shape[1]):
        s += a[ai, k] * b[bi, k]
    return s


@njit(cache=True)
def sample_one_negative(cdf_, center, target):
    # Rejection sampling: ensure negative != center/target.
    # Uses Numba-supported np.random + np.searchsorted.
    while True:
        r = np.random.random()
        idx = np.searchsorted(cdf_, r)
        if idx != center and idx != target:
            return idx


@njit(cache=True, fastmath=True)
def train_epoch_numba(
    training_words,
    w_in_,
    w_out_,
    cdf_,
    max_window,
    neg_k,
    lr0,
    lr_min,
    plot_batch,
    total_words,
    word_count0,
    updates0,
    batch_loss_sum0,
    batch_count0,
    seed,
):
    np.random.seed(seed)

    n = training_words.size
    dim = w_in_.shape[1]

    max_pairs = n * (2 * max_window)
    hist_len = max_pairs // plot_batch + 2
    hist = np.empty(hist_len, dtype=np.float32)
    iters = np.empty(hist_len, dtype=np.int64)
    hist_i = 0

    updates = updates0
    batch_loss_sum = batch_loss_sum0
    batch_count = batch_count0
    word_count = word_count0

    in_grad = np.empty(dim, dtype=np.float32)

    for i in range(n):
        progress = word_count / total_words
        lr = lr0 * (1.0 - progress)
        if lr < lr_min:
            lr = lr_min

        center = training_words[i]
        window = np.random.randint(1, max_window + 1)
        left = i - window
        if left < 0:
            left = 0
        right = i + window + 1
        if right > n:
            right = n

        for j in range(left, right):
            if j == i:
                continue

            target = training_words[j]

            # --- positive ---
            pos_score = dot_rows(w_in_, center, w_out_, target)
            s_pos = sigmoid1(pos_score)
            g_pos = s_pos - 1.0  # dL/dpos_score

            for d in range(dim):
                in_grad[d] = g_pos * w_out_[target, d]

            # --- negatives ---
            loss = softplus1(-pos_score)
            for kk in range(neg_k):
                neg_id = sample_one_negative(cdf_, center, target)

                neg_score = dot_rows(w_in_, center, w_out_, neg_id)
                s_neg = sigmoid1(neg_score)
                g_neg = s_neg  # dL/dneg_score

                for d in range(dim):
                    in_grad[d] += g_neg * w_out_[neg_id, d]

                # Update negative output vector (uses current w_in[center], before w_in update)
                for d in range(dim):
                    w_out_[neg_id, d] -= lr * g_neg * w_in_[center, d]

                loss += softplus1(neg_score)

            # Update positive output vector
            for d in range(dim):
                w_out_[target, d] -= lr * g_pos * w_in_[center, d]

            # Update input vector (after all output updates; uses grads from pre-update w_out)
            for d in range(dim):
                w_in_[center, d] -= lr * in_grad[d]

            updates += 1
            batch_loss_sum += loss
            batch_count += 1
            if batch_count == plot_batch:
                hist[hist_i] = batch_loss_sum / batch_count
                iters[hist_i] = updates
                hist_i += 1
                batch_loss_sum = 0.0
                batch_count = 0

        word_count += 1

    return (
        hist,
        iters,
        hist_i,
        updates,
        batch_loss_sum,
        batch_count,
        word_count,
    )


def sample_negatives(K, forbid_ids):
    center, target = forbid_ids
    negs = np.searchsorted(cdf, rng.random(K, dtype=np.float32)).astype(np.int32)
    bad = (negs == center) | (negs == target)
    while bad.any():
        negs[bad] = np.searchsorted(
            cdf, rng.random(bad.sum(), dtype=np.float32)
        ).astype(np.int32)
        bad = (negs == center) | (negs == target)
    return negs


def sigmoid(x):
    # Numerically stable sigmoid for float32.
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    out[pos] = ONE / (ONE + np.exp(-x[pos]))
    expx = np.exp(x[~pos])
    out[~pos] = expx / (ONE + expx)
    return out


def softplus(x):
    # Stable: log(1 + exp(x))
    return np.logaddexp(np.float32(0.0), x)


def save_weights(filename, vocab, weights, vector_dim=VECTOR_DIM):
    """
    filename: 'embeddings.txt'
    vocab: list of words in the order they appear in the weight matrix
    weights: the w_in matrix (NumPy array)
    """
    num_words, vector_dim = weights.shape

    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"{num_words} {vector_dim}\n")
        for i, word in enumerate(vocab):
            # Convert the row of weights to a space-separated string
            vector_str = " ".join(map(str, weights[i]))
            f.write(f"{word} {vector_str}\n")


def save_loss(filename, loss_history):
    with open(filename, "w", encoding="utf-8") as f:
        for loss in loss_history:
            f.write(f"{loss}\n")


def plot_history(filename, iterations, history):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(iterations, history, linestyle="-", color="blue")
    ax.set_title("Model Loss over Iterations")
    ax.set_xlabel("Total Iterations")
    ax.set_ylabel("Loss Value")
    ax.grid(True)
    fig.savefig(filename, dpi=300)
