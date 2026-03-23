import re
from collections import Counter
from itertools import chain

import matplotlib.pyplot as plt
import numpy as np
from nltk.corpus import brown, gutenberg, reuters
from numba import njit
from tqdm import tqdm

from config import *
from utils import *

# Seed for reproducibility while debugging.
# If you want nondeterminism, remove the seed.
rng = np.random.default_rng(0)

vocabulary = CorpusVocabulary(chain(brown.words(), reuters.words(), gutenberg.words()))


w_in = np.float32(0.01) * rng.standard_normal(
    (len(vocabulary.vocab), VECTOR_DIM), dtype=np.float32
)
w_out = np.float32(0.01) * rng.standard_normal(
    (len(vocabulary.vocab), VECTOR_DIM), dtype=np.float32
)

# Epoch
loss_history = []
iterations = []

updates = 0
batch_loss_sum = np.float64(0.0)
batch_count = 0
word_count = 0

for epoch in tqdm(range(EPOCHS), leave=False):
    training_words = vocabulary.subsample()
    total_words = max(1, EPOCHS * len(training_words))

    training_words = np.ascontiguousarray(training_words, dtype=np.int32)
    w_in = np.ascontiguousarray(w_in, dtype=np.float32)
    w_out = np.ascontiguousarray(w_out, dtype=np.float32)
    cdf = np.ascontiguousarray(vocabulary.cdf, dtype=np.float32)

    (
        hist,
        iters,
        hist_n,
        updates,
        batch_loss_sum,
        batch_count,
        word_count,
    ) = train_epoch_numba(
        training_words,
        w_in,
        w_out,
        cdf,
        MAX_WINDOW,
        NEGATIVE_CONTEXT,
        float(LEARNING_RATE),
        float(MIN_LEARNING_RATE),
        int(PLOT_BATCH),
        float(total_words),
        float(word_count),
        int(updates),
        float(batch_loss_sum),
        int(batch_count),
        seed=epoch,
    )

    for k in range(hist_n):
        loss_history.append(hist[k])
        iterations.append(int(iters[k]))


if batch_count:
    loss_history.append(np.float32(batch_loss_sum / batch_count))
    iterations.append(updates)


save_weights(OUTPUT / "vectors.txt", vocabulary.vocab, w_in)
save_loss(OUTPUT / "loss_history.txt", loss_history)
plot_history(OUTPUT / "loss_plot.png", iterations, loss_history)
print("done")
