# Python native libraries
import re
import string
from collections import Counter

# external libraries
import nltk
import numpy as np
from nltk.corpus import brown

# Hyper-parameters
MAX_VOCAB_SIZE = 10_000
UNKNOWN_TOKEN = "<UNK>"
SUBSAMPLING_THRESHOLD = 1e-5
EMBED_DIM = 100
MAX_WINDOW = 5
LEARNING_RATE = 0.025
EPOCHS = 1
NEGATIVE_CONTEXT = 5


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


training_words = subsample(encoded_words, counts)


breakpoint()
