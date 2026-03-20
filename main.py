# Python native libraries
import re
import string
from collections import Counter

import matplotlib.pyplot as plt

# external libraries
import nltk
import numpy as np
from nltk.corpus import brown
from tqdm import tqdm

# Single RNG instance (faster, reproducible if seeded)
rng = np.random.default_rng()

# Hyper-parameters
F32 = np.float32
ONE = F32(1.0)

MAX_VOCAB_SIZE = 10_000
UNKNOWN_TOKEN = "<UNK>"
SUBSAMPLING_THRESHOLD = 1e-5
EMBED_DIM = 100
MAX_WINDOW = 5
LEARNING_RATE = F32(0.05)
EPOCHS = 1
NEGATIVE_CONTEXT = 5
LINEARISER_POWER = 0.75
INIT_SCALE = 1 / np.sqrt(EMBED_DIM)
PLOT_BATCH = 10_000


# Prepare and clean data
valid_characters = re.compile(r"^[a-z']+$")

word_counts = Counter()
clean_words = []

for word in brown.words():
    word = word.strip().lower()
    if valid_characters.match(word):
        clean_words.append(word)
        word_counts[word] += 1

# Limit vocab and add the unknown token
# The count is set to one so that I do not filter all of them out based on probability
vocab_counts = word_counts.most_common(MAX_VOCAB_SIZE - 1) + [(UNKNOWN_TOKEN, 1)]


# Make an indexed dictionary
vocab, counts = map(list, zip(*vocab_counts))
counts = np.asarray(counts, dtype=np.int64)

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
# Could also be done once every epoch or iteration to improve data diversity
def subsample(words, counts, threshold=SUBSAMPLING_THRESHOLD):
    freqs = counts.astype(F32)
    frequencies = freqs / freqs.sum(dtype=F32)
    probabilities = ONE - np.sqrt(F32(threshold) / frequencies)
    mask = rng.random(words.size, dtype=F32) > probabilities[words]
    return words[mask]


# Negative subsampling
p = np.power(counts.astype(F32), F32(LINEARISER_POWER)).astype(F32, copy=False)
p /= p.sum(dtype=F32)
cdf = np.cumsum(p, dtype=F32)
cdf[-1] = ONE


def sample_negatives(K, forbid_ids):
    center, target = forbid_ids
    negs = np.searchsorted(cdf, rng.random(K, dtype=F32)).astype(np.int32)
    bad = (negs == center) | (negs == target)
    while bad.any():
        negs[bad] = np.searchsorted(cdf, rng.random(bad.sum(), dtype=F32)).astype(
            np.int32
        )
        bad = (negs == center) | (negs == target)
    return negs


def sigmoid(x):
    return ONE / (ONE + np.exp(-x))


V = len(vocab)
D = EMBED_DIM
w_in = (F32(0.01) * rng.standard_normal((V, D), dtype=F32)).astype(F32, copy=False)
w_out = (F32(0.01) * rng.standard_normal((V, D), dtype=F32)).astype(F32, copy=False)

# Epoch
loss_history = []
center_iterations = []
last_logged_step = -1

for epoch in tqdm(range(EPOCHS), leave=False):
    training_words = subsample(encoded_words, counts)
    for i in tqdm(range(len(training_words)), leave=False):
        center = training_words[i]
        window = rng.integers(1, NEGATIVE_CONTEXT + 1)
        left = max(0, i - window)
        right = min(len(training_words), i + window + 1)
        for j in range(left, right):
            if j == i:
                continue

            target = training_words[j]
            negs = sample_negatives(NEGATIVE_CONTEXT, (center, target))

            # Forward pass
            s = sigmoid(w_in[center] @ w_out[target])
            n = sigmoid(w_in[center] @ w_out[negs].T)

            pos_out_grad = LEARNING_RATE * (s - ONE) * w_in[center]
            neg_out_grad = LEARNING_RATE * np.outer(n, w_in[center])
            pos_in_grad = LEARNING_RATE * ((s - ONE) * w_out[target] + n @ w_out[negs])

            w_out[target] -= pos_out_grad
            np.subtract.at(w_out, negs, neg_out_grad)
            w_in[center] -= pos_in_grad

            step = epoch * len(training_words) + i
            if (step % PLOT_BATCH == 0) and (step != last_logged_step):
                loss = -np.log(s) - np.sum(np.log(ONE - n))
                loss_history.append(loss)
                center_iterations.append(step + 1)
                last_logged_step = step


plt.figure(figsize=(10, 6))
plt.plot(center_iterations, loss_history, marker="o", linestyle="-", color="blue")
plt.title("Model Loss over Iterations")
plt.xlabel("Total Iterations")
plt.ylabel("Loss Value")
plt.grid(True)
plt.savefig("loss_history.png", dpi=300)
