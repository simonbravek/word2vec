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
        valid = re.compile(r"^[a-z]+(?:'[a-z]+)*$")

        all_tokens_flat = []
        pointers = [0]
        all_counts = Counter()

        for sentence in sentences:
            valid_count_in_this_sentence = 0
            for token in sentence:
                token = token.strip().lower()
                if valid.match(token):
                    all_tokens_flat.append(token)
                    all_counts[token] += 1
                    valid_count_in_this_sentence += 1

            # The next sentence starts where this one ends
            new_pointer = pointers[-1] + valid_count_in_this_sentence
            pointers.append(new_pointer)

        pointers = np.array(pointers, dtype=np.int32)

        # Limit vocab
        vocab, word_counts = map(list, zip(*all_counts.most_common(max_size)))
        vocab_length = len(vocab)
        word_counts = np.asarray(word_counts, dtype=np.int32)

        # Generate mapping
        id_to_word = []
        word_to_id = {}
        for index, word in enumerate(vocab):
            id_to_word.append(word)
            word_to_id[word] = index

        # Create the encoded words (list of ids)
        encoded_tokens = np.fromiter(
            (word_to_id[token] for token in all_tokens_flat if token in word_to_id),
            dtype=np.int32,
        )
        mask = np.array(
            [token in word_to_id for token in all_tokens_flat], dtype=np.bool_
        )
        keep_prefix = np.empty(mask.size + 1, dtype=np.int32)
        keep_prefix[0] = 0
        np.cumsum(mask, out=keep_prefix[1:])
        # Shift boundaries to filtered-token coordinates
        pointers = keep_prefix[pointers]

        windows = cfg.RNG.integers(1, cfg.MAX_WINDOW + 1, encoded_tokens.size)

        # 2. Broadcast sentence boundaries to every individual token
        lengths = np.diff(pointers)
        starts = np.repeat(pointers[:-1], lengths)
        ends = np.repeat(pointers[1:], lengths)

        # 3. Compute lefts and rights, clamped to sentence starts and ends
        i = np.arange(encoded_tokens.size)
        lefts = np.maximum(starts, i - windows)
        rights = np.minimum(ends, i + windows + 1)

        # 4. Generate center-target index pairings
        # Count how many targets each center token has in its window
        context_sizes = rights - lefts

        # Filter out any 0-length windows (just in case) to avoid cumsum offset bugs
        valid_mask = context_sizes > 0
        v_context_sizes = context_sizes[valid_mask]
        v_lefts = lefts[valid_mask]

        centers_indexes = np.repeat(
            i, context_sizes
        )  # Center token index repeated for each target
        total_pairs = v_context_sizes.sum()

        # We construct targets by starting at `lefts` and incrementing by 1
        # `indices` acts as a step counter. We reset it to -v_context_sizes+1 at the start of each new window
        indices = np.ones(total_pairs, dtype=np.int32)
        indices[0] = 0
        indices[np.cumsum(v_context_sizes)[:-1]] = -v_context_sizes[:-1] + 1
        target_indexes = np.repeat(v_lefts, v_context_sizes) + np.cumsum(indices)

        # Remove self-context pairs (center token cannot be its own context target).
        non_self = target_indexes != centers_indexes
        centers_indexes = centers_indexes[non_self]
        target_indexes = target_indexes[non_self]

        centers = encoded_tokens[centers_indexes]
        targets = encoded_tokens[target_indexes]

        # Negative sampling
        normalised_counts = np.power(word_counts, np.float32(cfg.LINEARISER_POWER))
        cdf = np.cumsum(normalised_counts / normalised_counts.sum())
        cdf[-1] = ONE

        # 1. Generate random probabilities for all pairs at once -> shape (N, K)
        # We pass the shape as a tuple to RNG.random

        self.vocab = vocab
        self.vocab_length = vocab_length
        self.word_counts = word_counts
        self.encoded_tokens = encoded_tokens
        self.sentence_pointers = pointers
        self.centers = centers
        self.tokens_length = len(centers)
        self.centers_indexes = centers_indexes
        self.targets = targets
        self.target_indexes = target_indexes
        self.cdf = cdf
        self.word_to_id = word_to_id
        self.id_to_word = id_to_word

    # Subsampling to eliminate frequent words randomly
    # Could be done once, during every epoch or each iteration to improve data diversity
    def subsample(self):
        frequencies = self.word_counts / self.word_counts.sum()
        # No need for max(0, p) as the negative result does not break the logic
        probabilities = ONE - np.sqrt(cfg.SUBSAMPLING_THRESHOLD / frequencies)
        token_keep = (
            cfg.RNG.random(self.encoded_tokens.size, dtype=np.float32)
            > probabilities[self.encoded_tokens]
        )
        pair_keep = token_keep[self.centers_indexes] & token_keep[self.target_indexes]
        self.sampled_r_center_indexes = self.centers_indexes[pair_keep]
        self.sampled_r_centers = self.centers[pair_keep]
        self.sampled_r_targets = self.targets[pair_keep]
        self.sampled_r_negatives = self.negatives[pair_keep]

    def generate_negatives(self):

        random_probs = cfg.RNG.random(
            (self.centers.size, cfg.NEGATIVE_CONTEXT), dtype=np.float32
        )
        # np.searchsorted works seamlessly on multi-dimensional arrays
        negs = np.searchsorted(self.cdf, random_probs).astype(np.int32)

        # 2. Broadcast centers and targets to match the (N, K) shape of negs
        # [:, None] adds a new axis so (N,) becomes (N, 1) and broadcasts to (N, K)
        centers_expanded = self.centers[:, None]
        targets_expanded = self.targets[:, None]

        # Create a boolean mask of shape (N, K)
        bad = (negs == centers_expanded) | (negs == targets_expanded)

        # 3. Resample any bad indices
        while bad.any():
            num_bad = bad.sum()

            # Only generate new random numbers for the exact spots that failed
            new_probs = cfg.RNG.random(num_bad, dtype=np.float32)
            new_negs = np.searchsorted(self.cdf, new_probs).astype(np.int32)

            # NumPy advanced indexing lets us replace exactly the bad spots seamlessly
            negs[bad] = new_negs

            # Re-evaluate the mask (it will only trigger on the newly assigned values)
            bad = (negs == centers_expanded) | (negs == targets_expanded)
        self.negatives = negs


class Word2VecTrainer:
    """
    Skip-gram with negative sampling.
    """

    def __init__(self, corpus_vocabulary: CorpusVocabulary):
        self.corpus_vocabulary = corpus_vocabulary

    def train(self, epochs):
        vocab_length = self.corpus_vocabulary.vocab_length
        tokens_length = self.corpus_vocabulary.tokens_length

        w_in = np.float32(0.01) * cfg.RNG.standard_normal(
            (vocab_length, cfg.VECTOR_DIM), dtype=np.float32
        )

        w_out = np.float32(0.01) * cfg.RNG.standard_normal(
            (vocab_length, cfg.VECTOR_DIM), dtype=np.float32
        )

        cdf = self.corpus_vocabulary.cdf

        batch_loss_sum = np.float32(0.0)
        batch_count = 0
        loss_history = []
        iterations = []
        global_step = 0
        ema_updates_per_epoch = np.float32(tokens_length)

        for e in tqdm(range(epochs), leave=False):
            self.corpus_vocabulary.generate_negatives()
            self.corpus_vocabulary.subsample()
            centers = self.corpus_vocabulary.sampled_r_centers
            targets = self.corpus_vocabulary.sampled_r_targets
            negs = self.corpus_vocabulary.sampled_r_negatives
            epoch_updates = len(centers)

            if epoch_updates == 0:
                continue

            perm = cfg.RNG.permutation(epoch_updates)
            centers = centers[perm]
            targets = targets[perm]
            negs = negs[perm]

            if e == 0:
                ema_updates_per_epoch = np.float32(epoch_updates)
            else:
                ema_updates_per_epoch = np.float32(
                    0.9 * ema_updates_per_epoch + 0.1 * epoch_updates
                )

            remaining_epochs = epochs - e
            est_total_updates = max(
                global_step + 1,
                int(global_step + ema_updates_per_epoch * remaining_epochs),
            )

            for i in tqdm(range(epoch_updates), leave=False):
                # Linear learning-rate decay
                # Estimate total updates from observed sampled sizes.
                progress = np.float32(global_step / est_total_updates)
                lr = np.maximum(
                    cfg.MIN_LEARNING_RATE,
                    cfg.LEARNING_RATE * (ONE - progress),
                    dtype=np.float32,
                )

                w_in, w_out, loss = forward_pass(
                    centers[i],
                    targets[i],
                    negs[i],
                    w_in,
                    w_out,
                    cdf,
                    lr,
                )

                batch_loss_sum += loss
                batch_count += 1
                global_step += 1
                if batch_count == cfg.PLOT_BATCH:
                    loss_history.append(np.float32(batch_loss_sum / batch_count))
                    iterations.append(global_step)
                    batch_loss_sum = np.float64(0.0)
                    batch_count = 0

        if batch_count:
            loss_history.append(np.float32(batch_loss_sum / batch_count))
            iterations.append(global_step)

        self.w_in = w_in
        self.w_out = w_out
        self.loss_history = loss_history
        self.iterations = iterations


def forward_pass(center, target, negs, w_in, w_out, cdf, lr):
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
