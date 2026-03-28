import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from tqdm import tqdm

import config as cfg

ONE = np.float32(1.0)


class CorpusVocabulary:
    """
    Parses and encodes corpus sentences into training form.

    Input: sentences generator, eg. from nltk
    """

    def __init__(self, sentences, max_size: int = 10_000):
        valid_characters = re.compile(r"^[a-z]+(?:'[a-z]+)*$")

        all_tokens_flat = []
        sentence_pointers = [0]
        all_counts = Counter()

        for sentence in sentences:
            valid_count_in_this_sentence = 0
            for token in sentence:
                token = token.strip().lower()
                if valid_characters.match(token):
                    all_tokens_flat.append(token)
                    all_counts[token] += 1
                    valid_count_in_this_sentence += 1

            # The next sentence starts where this one ends
            new_pointer = sentence_pointers[-1] + valid_count_in_this_sentence
            sentence_pointers.append(new_pointer)

        self.sentence_pointers = sentence_pointers
        # Limit vocab
        self.vocab, counts = map(list, zip(*all_counts.most_common(max_size)))
        self.vocab_length = len(self.vocab)
        self.counts = np.asarray(counts, dtype=np.int32)

        # Generate mapping
        id_to_word = []
        word_to_id = {}
        for index, word in enumerate(self.vocab):
            id_to_word.append(word)
            word_to_id[word] = index

        # Create the encoded words (list of ids)
        self.encoded_tokens = np.fromiter(
            (word_to_id[token] for token in all_tokens_flat if token in self.vocab),
            dtype=np.int32,
        )
        self.training_sentences = self.encoded_tokens

        # Negative subsampling
        normalised_counts = np.power(self.counts, np.float32(cfg.LINEARISER_POWER))
        self.cdf = np.cumsum(normalised_counts / normalised_counts.sum())
        self.cdf[-1] = ONE
        self.word_to_id = word_to_id
        self.id_to_word = id_to_word

    # Subsampling to eliminate frequent words randomly
    # Could be done once, during every epoch or each iteration to improve data diversity
    def subsample(self):
        frequencies = self.counts / self.counts.sum()
        # No need for max(0, p) as the negative result does not break the logic
        probabilities = ONE - np.sqrt(cfg.SUBSAMPLING_THRESHOLD / frequencies)
        mask = (
            cfg.RNG.random(self.encoded_tokens.size, dtype=np.float32)
            > probabilities[self.encoded_tokens]
        )
        return self.encoded_tokens[mask]


class Word2VecTrainer:
    """
    Skip-gram with negative sampling.
    """

    def __init__(self, corpus_vocabulary: CorpusVocabulary):

        self.corpus_vocabulary = corpus_vocabulary

        self.w_in = np.float32(0.01) * cfg.RNG.standard_normal(
            (self.corpus_vocabulary.vocab_length, cfg.VECTOR_DIM), dtype=np.float32
        )

        self.w_out = np.float32(0.01) * cfg.RNG.standard_normal(
            (self.corpus_vocabulary.vocab_length, cfg.VECTOR_DIM), dtype=np.float32
        )
        self.loss_history = []
        self.iterations = []

    def train(self, epochs):
        updates = 0
        batch_loss_sum = np.float64(0.0)
        batch_count = 0
        words_count = 0
        loss_history = []
        iterations = []
        s = 0
        for _ in tqdm(range(epochs), leave=False):
            training_words = self.corpus_vocabulary.subsample()

            for i in tqdm(range(len(training_words)), leave=False):
                # Linear learning-rate decay
                # Heuristics for the subsampling should be enough
                progress = np.float32(
                    max(1, words_count / (len(training_words) * epochs))
                )
                lr = np.maximum(
                    cfg.MIN_LEARNING_RATE, cfg.LEARNING_RATE * (ONE - progress)
                )

                # Skip-gram
                window = cfg.RNG.integers(1, cfg.MAX_WINDOW + 1)
                s = 0
                while self.corpus_vocabulary.sentence_pointers[s] < i:
                    s += 1

                left = max(self.corpus_vocabulary.sentence_pointers[s], i - window)
                right = min(
                    self.corpus_vocabulary.sentence_pointers[s + 1] - 1, i + window + 1
                )
                if s == len(self.corpus_vocabulary.sentence_pointers):
                    right = len(self.corpus_vocabulary.sentence_pointers)

                for j in range(left, right):
                    if j == i:
                        continue

                    self.w_in, self.w_out, loss = forward_pass(
                        training_words[j],
                        training_words[i],
                        self.w_in,
                        self.w_out,
                        self.corpus_vocabulary.cdf,
                        lr,
                    )

                    updates += 1
                    batch_loss_sum += loss
                    batch_count += 1
                    if batch_count == cfg.PLOT_BATCH:
                        loss_history.append(np.float32(batch_loss_sum / batch_count))
                        iterations.append(updates)
                        batch_loss_sum = np.float64(0.0)
                        batch_count = 0

                words_count += 1

            if batch_count:
                loss_history.append(np.float32(batch_loss_sum / batch_count))
                iterations.append(updates)

            self.loss_history = loss_history
            self.iterations = iterations


def forward_pass(target, center, w_in, w_out, cdf, lr):
    negs = sample_negatives(
        cfg.NEGATIVE_CONTEXT,
        (center, target),
        cdf,
    )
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

    return w_in, w_out, loss


def sample_negatives(K, forbid_ids, cdf):
    center, target = forbid_ids
    negs = np.searchsorted(cdf, cfg.RNG.random(K, dtype=np.float32)).astype(np.int32)
    bad = (negs == center) | (negs == target)
    while bad.any():
        negs[bad] = np.searchsorted(
            cdf, cfg.RNG.random(bad.sum(), dtype=np.float32)
        ).astype(np.int32)
        bad = (negs == center) | (negs == target)
    return negs


def sigmoid(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    # Create the output array with the same type as the input
    out = np.empty_like(x)

    # Masking for stability
    pos = x >= 0
    neg = ~pos  # Pre-calculating the inverse mask is slightly cleaner

    # Positive case: 1 / (1 + exp(-x))
    out[pos] = ONE / (ONE + np.exp(-x[pos]))

    # Negative case: exp(x) / (1 + exp(x))
    expx = np.exp(x[neg])
    out[neg] = expx / (ONE + expx)

    return out


def softplus(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    # Stable: log(1 + exp(x))
    return np.logaddexp(np.float32(0.0), x)


def save_weights(filename, vocab, weights, vector_dim=cfg.VECTOR_DIM):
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
