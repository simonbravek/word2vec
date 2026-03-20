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

# Hyper-parameters
MAX_VOCAB_SIZE = 10_000
UNKNOWN_TOKEN = "<UNK>"
SUBSAMPLING_THRESHOLD = 1e-5
EMBED_DIM = 100
MAX_WINDOW = 5
LEARNING_RATE = 0.05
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
counts = np.array(counts)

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
    frequencies = np.array(counts / counts.sum())
    probabilities = 1 - np.sqrt(threshold / frequencies)
    mask = np.random.rand(words.size) > probabilities[words]
    return words[mask]


# Negative subsampling
p = counts.astype(np.float64) ** LINEARISER_POWER
p /= p.sum()
cdf = np.cumsum(p)


def sample_negatives(K, forbid_ids):
    while True:
        negs = np.searchsorted(cdf, np.random.rand(K))
        if not np.isin(forbid_ids, negs).any():
            return negs


def sample_negatives2(K, forbid_ids):
    negs = np.empty(K, dtype=np.int32)
    filled = 0
    forbid = np.asarray(tuple(forbid_ids), dtype=np.int32)
    forbid_n = forbid.size
    # Vectorized inverse-CDF sampling: draw candidates in batches, filter out
    # forbidden ids, and only loop if we didn't get enough samples.
    while filled < K:
        remaining = K - filled
        draw_n = max(32, remaining * 4)
        r = np.random.rand(draw_n)
        cand = np.searchsorted(cdf, r).astype(np.int32, copy=False)
        if forbid_n == 1:
            cand = cand[cand != forbid[0]]
        elif forbid_n == 2:
            cand = cand[(cand != forbid[0]) & (cand != forbid[1])]
        elif forbid_n > 2:
            cand = cand[~np.isin(cand, forbid)]
        take = min(remaining, cand.size)
        if take:
            negs[filled : filled + take] = cand[:take]
            filled += take
    return negs


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


V = len(vocab)
D = EMBED_DIM
w_in = 0.01 * np.random.randn(V, D)
w_out = 0.01 * np.random.randn(V, D)

# Epoch
loss_history = []
center_iterations = []
last_logged_step = -1

for epoch in tqdm(range(EPOCHS), leave=False):
    training_words = subsample(encoded_words, counts)
    for i in tqdm(range(len(training_words)), leave=False):
        center = training_words[i]
        window = np.random.randint(1, NEGATIVE_CONTEXT + 1)
        left = max(0, i - window)
        right = min(len(training_words), i + window + 1)
        for j in range(left, right):
            if j == i:
                continue

            target = training_words[j]
            negs = sample_negatives2(NEGATIVE_CONTEXT, (center, target))

            # Forward pass
            s = sigmoid(w_in[center] @ w_out[target])
            n = sigmoid(w_in[center] @ w_out[negs].T)

            pos_out_grad = LEARNING_RATE * (s - 1) * w_in[center]
            neg_out_grad = LEARNING_RATE * np.outer(n, w_in[center])
            pos_in_grad = LEARNING_RATE * ((s - 1) * w_out[target] + n @ w_out[negs])

            w_out[target] -= pos_out_grad
            np.subtract.at(w_out, negs, neg_out_grad)
            w_in[center] -= pos_in_grad

            step = epoch * len(training_words) + i
            if (step % PLOT_BATCH == 0) and (step != last_logged_step):
                loss = -np.log(s) - np.sum(np.log(1 - n))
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
