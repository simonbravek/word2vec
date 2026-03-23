Tests
=====

This repo keeps tests in a single script: `tests.py`.

How To Run

- Run the core unit/sanity tests:

  ```bash
  python3 tests.py
  ```

- Print nearest neighbors ("twins") for a word:

  ```bash
  python3 tests.py --twins output/vectors.txt queen
  ```

  If you omit the query word, it prints a few probe words (if present):

  ```bash
  python3 tests.py --twins output/vectors.txt
  ```

- Run a single analogy query (vector arithmetic):

  ```bash
  python3 tests.py --analogy output/vectors.txt paris france germany
  ```

- Run an analogy showcase (tries a curated set of capital/country pairs that exist in the vocab and prints 10 cases):

  ```bash
  python3 tests.py --analogies output/vectors.txt
  ```

What Each Test Does

Core tests (run by default)

- `test_sgns_initial_loss_is_log2ish()`
  - Verifies the SGNS loss at near-zero scores is approximately `(K + 1) * log(2)`.
  - With `K=5` negatives this is ~`4.15888`, matching the expected random-init baseline.

- `test_sgns_gradients_match_finite_differences()`
  - Implements SGNS loss/gradients for a single triple (center, positive target, negative targets).
  - Compares analytic gradients to finite-difference gradients.
  - Tolerances are intentionally loose because `softplus`/`sigmoid` operate in `float32`.

- `test_single_sgd_step_reduces_loss()`
  - Runs one SGD step using the analytic gradients and checks the loss decreases.

CLI utilities (not part of the default test run)

- `print_twins(w_in, vocab, query, k=10, exclude=...)`
  - Prints the top-k nearest neighbors of `query` by cosine similarity.
  - Intended for quick qualitative inspection of embedding quality.

- `print_analogy(w_in, vocab, a, b, c, k=10, exclude=...)`
  - Prints the nearest neighbors for the vector arithmetic query `a - b + c`.
  - Example: `paris - france + germany`.

- `test_print_analogies(w_in, vocab, n_cases=10)`
  - Uses a small curated list of (capital, country) pairs.
  - Prints a "showcase" of analogy queries and marks the expected answer if it appears in the top 10.

Inputs / Artifacts

- The CLI utilities load vectors from `output/vectors.txt`, produced by `main.py` via `word2vec.save_weights()`.
- The vectors file format is:

  ```text
  <num_words> <vector_dim>
  <word_1> <f1> <f2> ... <fD>
  ...
  ```
