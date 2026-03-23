from pathlib import Path

import numpy as np

# Paths
REPO_ROOT = Path(__file__).parent.resolve()
OUTPUT = REPO_ROOT / "output"

# Hyper-parameters
VECTOR_DIM = 100
EPOCHS = 1
PLOT_BATCH = 1_000
MAX_WINDOW = 5
NEGATIVE_CONTEXT = 5
SUBSAMPLING_THRESHOLD = np.float32(1e-5)
LEARNING_RATE = np.float32(0.05)
MIN_LEARNING_RATE = np.float32(0.0001)
LINEARISER_POWER = np.float32(0.75)
INIT_SCALE = np.float32(1 / np.sqrt(VECTOR_DIM))
RNG = np.random.default_rng(0)
