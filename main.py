import re
from collections import Counter
from itertools import chain

import matplotlib.pyplot as plt
import numpy as np
from nltk.corpus import brown, gutenberg, reuters
from tqdm import tqdm

# Single RNG instance (faster, reproducible if seeded)
# Seed for reproducibility while debugging.
# If you want nondeterminism, remove the seed.
rng = np.random.default_rng(0)

# Hyper-parameters
MAX_VOCAB_SIZE = 10_000
UNKNOWN_TOKEN = "<UNK>"
SUBSAMPLING_THRESHOLD = 1e-5
VECTOR_DIM = 100
MAX_WINDOW = 5
LEARNING_RATE = np.float32(0.05)
MIN_LEARNING_RATE = np.float32(0.0001)
EPOCHS = 1
NEGATIVE_CONTEXT = 5
LINEARISER_POWER = 0.75
INIT_SCALE = 1 / np.sqrt(VECTOR_DIM)
PLOT_BATCH = 1_000

ONE = np.float32(1.0)

# Prepare and clean data
valid_characters = re.compile(r"^[a-z']+$")

word_counts = Counter()
clean_words = []

for word in chain(brown.words(), reuters.words(), gutenberg.words()):
    word = word.strip().lower()
    if valid_characters.match(word):
        clean_words.append(word)
        word_counts[word] += 1

# Limit vocab and add the unknown token.
# IMPORTANT: UNK count should reflect how often OOV words occur; otherwise subsampling
# and negative sampling are badly miscalibrated when many tokens map to UNK.
top = word_counts.most_common(MAX_VOCAB_SIZE - 1)
total_tokens = sum(word_counts.values())
top_tokens = sum(c for _, c in top)
unk_count = max(1, total_tokens - top_tokens)
vocab_counts = top + [(UNKNOWN_TOKEN, unk_count)]


# Make an indexed dictionary
vocab, counts = map(list, zip(*vocab_counts))
counts = np.asarray(counts, dtype=np.int32)

id_to_word = []
word_to_id = {}


# Generate mapping
for index, word in enumerate(vocab):
    id_to_word.append(word)
    word_to_id[word] = index


# Create the encoded words (list of ids)
encoded_words = np.fromiter(
    (word_to_id.get(word, word_to_id[UNKNOWN_TOKEN]) for word in clean_words),
    dtype=np.int32,
)


# Subsampling to eliminate frequent words randomly
# Could be done once, during every epoch or each iteration to improve data diversity
def subsample(words, counts, threshold=SUBSAMPLING_THRESHOLD):
    frequencies = counts / counts.sum()
    # No need for max(0, p) as the negative result does not break the logic
    probabilities = ONE - np.sqrt(threshold / frequencies)
    mask = rng.random(words.size, dtype=np.float32) > probabilities[words]
    return words[mask]


# Negative subsampling
normalised_counts = np.power(counts, np.float32(LINEARISER_POWER))
cdf = np.cumsum(normalised_counts / normalised_counts.sum())
cdf[-1] = ONE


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


w_in = np.float32(0.01) * rng.standard_normal(
    (len(vocab), VECTOR_DIM), dtype=np.float32
)
w_out = np.float32(0.01) * rng.standard_normal(
    (len(vocab), VECTOR_DIM), dtype=np.float32
)

# Epoch
loss_history = []
iterations = []

updates = 0
batch_loss_sum = np.float64(0.0)
batch_count = 0
word_count = 0

for epoch in tqdm(range(EPOCHS), leave=False):
    training_words = subsample(encoded_words, counts)
    total_words = max(1, EPOCHS * len(training_words))
    for i in tqdm(range(len(training_words)), leave=False):
        # Linear learning-rate decay (word2vec uses a linear schedule).
        # Mikolov et al., 2013.
        progress = np.float32(word_count / total_words)
        lr = np.maximum(MIN_LEARNING_RATE, LEARNING_RATE * (ONE - progress))

        center = training_words[i]
        # Use MAX_WINDOW (context size), not NEGATIVE_CONTEXT (negative samples).
        window = rng.integers(1, MAX_WINDOW + 1)
        left = max(0, i - window)
        right = min(len(training_words), i + window + 1)
        for j in range(left, right):
            if j == i:
                continue

            target = training_words[j]
            negs = sample_negatives(NEGATIVE_CONTEXT, (center, target))

            # Forward pass
            pos_score = w_in[center] @ w_out[target]
            neg_scores = w_in[center] @ w_out[negs].T
            s = sigmoid(pos_score)
            n = sigmoid(neg_scores)

            # Negative sampling loss (Mikolov et al., 2013)
            # -log sigma(pos) - sum log sigma(-neg)
            # = softplus(-pos) + sum softplus(neg)
            loss = softplus(-pos_score) + softplus(neg_scores).sum()

            pos_out_grad = lr * (s - ONE) * w_in[center]
            neg_out_grad = lr * np.outer(n, w_in[center])
            pos_in_grad = lr * ((s - ONE) * w_out[target] + n @ w_out[negs])

            w_out[target] -= pos_out_grad
            np.subtract.at(w_out, negs, neg_out_grad)
            w_in[center] -= pos_in_grad

            updates += 1
            batch_loss_sum += float(loss)
            batch_count += 1
            if batch_count == PLOT_BATCH:
                loss_history.append(np.float32(batch_loss_sum / batch_count))
                iterations.append(updates)
                batch_loss_sum = np.float64(0.0)
                batch_count = 0

        word_count += 1

if batch_count:
    loss_history.append(np.float32(batch_loss_sum / batch_count))
    iterations.append(updates)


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


save_weights("vectors.txt", vocab, w_in)
save_loss("loss_history.txt", loss_history)
plot_history("loss_history.png", iterations, loss_history)
