
import math
import sys
from pathlib import Path

import numpy as np

from word2vec import sigmoid, softplus


def sgns_loss_and_grads(
    v_in: np.ndarray,
    u_pos: np.ndarray,
    u_negs: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """SGNS loss + gradients for a single (center, target, negatives) triple.

    Loss:
      softplus(-v·u_pos) + sum_i softplus(v·u_neg_i)
    """

    # Use float64 internally for stable finite-difference checks.
    v = np.asarray(v_in, dtype=np.float64)
    up = np.asarray(u_pos, dtype=np.float64)
    un = np.asarray(u_negs, dtype=np.float64)

    pos = float(v @ up)
    neg = (un @ v).astype(np.float64)  # shape (K,)

    loss = float(softplus(-pos) + softplus(neg).sum())

    s_pos = float(sigmoid(pos))
    s_neg = sigmoid(neg).astype(np.float64)

    dpos = s_pos - 1.0  # d/dpos softplus(-pos)
    dneg = s_neg  # d/dneg softplus(neg)

    grad_v = dpos * up + dneg @ un
    grad_up = dpos * v
    grad_un = dneg[:, None] * v[None, :]

    return loss, grad_v, grad_up, grad_un


def finite_diff_grad(loss_fn, x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    g = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(x[idx])
        x[idx] = orig + eps
        lp = float(loss_fn(x))
        x[idx] = orig - eps
        lm = float(loss_fn(x))
        x[idx] = orig
        g[idx] = (lp - lm) / (2.0 * eps)
        it.iternext()
    return g


def test_sgns_initial_loss_is_log2ish() -> None:
    # At near-zero scores, expected loss ~ (K+1)*log(2)
    d = 8
    k = 5
    v = np.zeros(d, dtype=np.float64)
    up = np.zeros(d, dtype=np.float64)
    un = np.zeros((k, d), dtype=np.float64)
    loss, *_ = sgns_loss_and_grads(v, up, un)
    expected = (k + 1) * math.log(2.0)
    # The implementation uses float32 internally in softplus/sigmoid.
    assert abs(loss - expected) < 1e-7


def test_sgns_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(0)
    d = 6
    k = 4

    v0 = rng.standard_normal(d).astype(np.float64) * 0.1
    up0 = rng.standard_normal(d).astype(np.float64) * 0.1
    un0 = rng.standard_normal((k, d)).astype(np.float64) * 0.1

    loss0, gv, gup, gun = sgns_loss_and_grads(v0, up0, un0)

    def loss_v(v: np.ndarray) -> float:
        return sgns_loss_and_grads(v, up0, un0)[0]

    def loss_up(up: np.ndarray) -> float:
        return sgns_loss_and_grads(v0, up, un0)[0]

    def loss_un(un: np.ndarray) -> float:
        return sgns_loss_and_grads(v0, up0, un.reshape(k, d))[0]

    fd_v = finite_diff_grad(loss_v, v0.copy())
    fd_up = finite_diff_grad(loss_up, up0.copy())
    fd_un = finite_diff_grad(loss_un, un0.reshape(-1).copy()).reshape(k, d)

    # Tolerances are intentionally loose: the model uses float32 internally,
    # while finite differences are sensitive to step size and rounding.
    assert np.allclose(gv, fd_v, rtol=5e-2, atol=1e-3), (loss0, np.max(np.abs(gv - fd_v)))
    assert np.allclose(gup, fd_up, rtol=5e-2, atol=1e-3), (
        loss0,
        np.max(np.abs(gup - fd_up)),
    )
    assert np.allclose(gun, fd_un, rtol=5e-2, atol=1e-3), (
        loss0,
        np.max(np.abs(gun - fd_un)),
    )


def test_single_sgd_step_reduces_loss() -> None:
    rng = np.random.default_rng(1)
    d = 10
    k = 5

    v = rng.standard_normal(d).astype(np.float64) * 0.1
    up = rng.standard_normal(d).astype(np.float64) * 0.1
    un = rng.standard_normal((k, d)).astype(np.float64) * 0.1

    loss0, gv, gup, gun = sgns_loss_and_grads(v, up, un)
    lr = 1e-2

    v1 = v - lr * gv
    up1 = up - lr * gup
    un1 = un - lr * gun
    loss1, *_ = sgns_loss_and_grads(v1, up1, un1)

    assert loss1 < loss0


def run_all() -> None:
    test_sgns_initial_loss_is_log2ish()
    test_sgns_gradients_match_finite_differences()
    test_single_sgd_step_reduces_loss()


def load_vectors_txt(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Loads embeddings saved by word2vec.save_weights.

    Format:
      <num_words> <vector_dim>\n
      <word> <f1> <f2> ... <fD>\n
    """

    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split()
        if len(header) != 2:
            raise ValueError(f"Invalid header in {p}: {header!r}")
        n, d = map(int, header)

        vocab: list[str] = []
        w = np.empty((n, d), dtype=np.float32)
        for i, line in enumerate(f):
            parts = line.rstrip("\n").split()
            if len(parts) != d + 1:
                raise ValueError(
                    f"Invalid row {i+2} in {p}: expected {d+1} fields, got {len(parts)}"
                )
            vocab.append(parts[0])
            w[i] = np.asarray(parts[1:], dtype=np.float32)

    if len(vocab) != n:
        raise ValueError(f"Expected {n} rows, got {len(vocab)}")
    return vocab, w


def print_twins(
    w_in: np.ndarray,
    vocab: list[str],
    query: str,
    k: int = 10,
    *,
    exclude: set[str] | None = None,
) -> None:
    """Pretty-prints the k nearest neighbors of `query` by cosine similarity."""

    if exclude is None:
        exclude = set()

    if w_in.ndim != 2:
        raise ValueError(f"w_in must be 2D, got shape {w_in.shape}")
    if w_in.shape[0] != len(vocab):
        raise ValueError(
            f"w_in rows ({w_in.shape[0]}) must match vocab size ({len(vocab)})"
        )
    if k <= 0:
        raise ValueError("k must be positive")

    try:
        q_idx = vocab.index(query)
    except ValueError as e:
        raise ValueError(f"Query word not in vocab: {query!r}") from e

    # Cosine similarity with safe normalization.
    w = np.asarray(w_in, dtype=np.float32)
    norms = np.linalg.norm(w, axis=1)
    norms = np.maximum(norms, np.float32(1e-12))
    w_norm = w / norms[:, None]
    q = w_norm[q_idx]
    sims = (w_norm @ q).astype(np.float32)

    # Exclude query itself and any explicitly excluded tokens.
    sims[q_idx] = np.float32(-np.inf)
    for tok in exclude:
        try:
            sims[vocab.index(tok)] = np.float32(-np.inf)
        except ValueError:
            pass

    topk = int(min(k, len(vocab) - 1))
    idx = np.argpartition(-sims, topk)[:topk]
    idx = idx[np.argsort(-sims[idx])]

    rows = [(int(r + 1), vocab[i], float(sims[i])) for r, i in enumerate(idx)]

    print(f"Nearest neighbors for: {query}")
    print(f"vocab={len(vocab)} dim={w.shape[1]} metric=cosine top_k={topk}")
    print("-" * 60)
    w_rank = max(4, len(str(topk)))
    w_word = max(8, max(len(word) for _, word, _ in rows))
    print(f"{'rank':>{w_rank}}  {'word':<{w_word}}  cosine")
    print(f"{'-'*w_rank}  {'-'*w_word}  {'-'*6}")
    for r, word, sim in rows:
        print(f"{r:>{w_rank}}  {word:<{w_word}}  {sim: .4f}")


def test_print_twins(w_in: np.ndarray, vocab: list[str]) -> None:
    """Utility: print 10 nearest neighbors for a few probe words.

    This is intentionally not part of run_all(); call it from the CLI.
    """

    probes = [w for w in ("king", "queen", "man", "woman", "city") if w in vocab]
    if not probes:
        probes = [vocab[0]]

    for q in probes:
        print_twins(w_in, vocab, q, 10, exclude={"<UNK>"})
        print()


def _build_normalized_vectors(w_in: np.ndarray) -> np.ndarray:
    w = np.asarray(w_in, dtype=np.float32)
    norms = np.linalg.norm(w, axis=1)
    norms = np.maximum(norms, np.float32(1e-12))
    return w / norms[:, None]


def analogy_neighbors(
    w_in: np.ndarray,
    vocab: list[str],
    a: str,
    b: str,
    c: str,
    k: int = 10,
    *,
    exclude: set[str] | None = None,
) -> tuple[str, list[tuple[int, str, float]]]:
    """Returns nearest neighbors for the analogy: a - b + c = ? (cosine)."""

    if exclude is None:
        exclude = set()
    for w in (a, b, c):
        if w not in vocab:
            raise ValueError(f"Word not in vocab: {w!r}")

    w_norm = _build_normalized_vectors(w_in)
    idx_a = vocab.index(a)
    idx_b = vocab.index(b)
    idx_c = vocab.index(c)

    query = w_norm[idx_a] - w_norm[idx_b] + w_norm[idx_c]
    qn = float(np.linalg.norm(query))
    if qn <= 0.0:
        query = query.astype(np.float32)
    else:
        query = (query / np.float32(qn)).astype(np.float32)

    sims = (w_norm @ query).astype(np.float32)

    # Exclude inputs and any explicitly excluded tokens.
    sims[idx_a] = np.float32(-np.inf)
    sims[idx_b] = np.float32(-np.inf)
    sims[idx_c] = np.float32(-np.inf)
    for tok in exclude:
        try:
            sims[vocab.index(tok)] = np.float32(-np.inf)
        except ValueError:
            pass

    topk = int(min(k, len(vocab) - 3))
    idx = np.argpartition(-sims, topk)[:topk]
    idx = idx[np.argsort(-sims[idx])]
    rows = [(int(r + 1), vocab[i], float(sims[i])) for r, i in enumerate(idx)]
    expr = f"{a} - {b} + {c}"
    return expr, rows


def print_analogy(
    w_in: np.ndarray,
    vocab: list[str],
    a: str,
    b: str,
    c: str,
    k: int = 10,
    *,
    exclude: set[str] | None = None,
) -> None:
    expr, rows = analogy_neighbors(w_in, vocab, a, b, c, k, exclude=exclude)

    print(f"Analogy: {expr} = ?")
    print(f"vocab={len(vocab)} dim={w_in.shape[1]} metric=cosine top_k={len(rows)}")
    print("-" * 72)
    w_rank = max(4, len(str(len(rows))))
    w_word = max(8, max(len(word) for _, word, _ in rows))
    print(f"{'rank':>{w_rank}}  {'word':<{w_word}}  cosine")
    print(f"{'-'*w_rank}  {'-'*w_word}  {'-'*6}")
    for r, word, sim in rows:
        print(f"{r:>{w_rank}}  {word:<{w_word}}  {sim: .4f}")


def test_print_analogies(w_in: np.ndarray, vocab: list[str], n_cases: int = 10) -> None:
    """Prints a small set of analogy evaluations.

    Picks the most "confident" cases (highest margin between top-1 and top-2)
    from a curated set of (capital, country) pairs that exist in the vocab.
    """

    capital_country = [
        ("paris", "france"),
        ("berlin", "germany"),
        ("rome", "italy"),
        ("madrid", "spain"),
        ("lisbon", "portugal"),
        ("vienna", "austria"),
        ("prague", "czech"),
        ("warsaw", "poland"),
        ("athens", "greece"),
        ("oslo", "norway"),
        ("stockholm", "sweden"),
        ("copenhagen", "denmark"),
        ("helsinki", "finland"),
        ("london", "england"),
        ("dublin", "ireland"),
        ("moscow", "russia"),
        ("tokyo", "japan"),
        ("beijing", "china"),
        ("ottawa", "canada"),
        ("washington", "america"),
    ]

    pairs = [(cap, ctry) for cap, ctry in capital_country if cap in vocab and ctry in vocab]
    if len(pairs) < 4:
        print("Not enough known capital/country pairs in vocab to run analogies.")
        return

    exclude = {"<UNK>"}
    cases: list[
        tuple[
            int,  # hit? 1/0
            float,  # margin
            str,
            str,
            str,
            str,
            int | None,  # expected rank within shown rows
            list[tuple[int, str, float]],
        ]
    ] = []

    # For each (a,b) and (c,d), test a - b + d ~ c.
    for a, b in pairs:
        for c, d in pairs:
            if (a, b) == (c, d):
                continue
            _, rows = analogy_neighbors(w_in, vocab, a, b, d, 10, exclude=exclude)
            top1_sim = rows[0][2]
            top2_sim = rows[1][2] if len(rows) > 1 else float("-inf")
            margin = top1_sim - top2_sim

            expected = c
            rank = next((r for r, w, _ in rows if w == expected), None)
            hit = 1 if rank == 1 else 0
            cases.append((hit, margin, a, b, d, expected, rank, rows))

    cases.sort(key=lambda t: (t[0], t[1]), reverse=True)
    shown = cases[: max(1, int(n_cases))]

    hits = sum(1 for h, *_ in shown if h)
    print(
        f"Analogy showcase (showing {len(shown)} cases; capital/country; hits@1={hits})"
    )
    print("=" * 72)
    for hit, _, a, b, d, expected, rank, rows in shown:
        rank_str = "-" if rank is None else str(rank)
        suffix = "HIT" if hit else ""
        print(f"{a} - {b} + {d} = ?   (expected: {expected}, rank: {rank_str}) {suffix}")
        w_rank = max(4, len(str(len(rows))))
        w_word = max(8, max(len(word) for _, word, _ in rows))
        print(f"{'rank':>{w_rank}}  {'word':<{w_word}}  cosine")
        print(f"{'-'*w_rank}  {'-'*w_word}  {'-'*6}")
        for r, word, sim in rows:
            mark = "*" if word == expected else " "
            print(f"{r:>{w_rank}}{mark} {word:<{w_word}}  {sim: .4f}")
        print("-" * 72)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--twins":
        # Usage:
        #   uv run python tests.py --twins output/vectors.txt queen
        #   uv run python tests.py --twins output/vectors.txt
        path = sys.argv[2] if len(sys.argv) >= 3 else "output/vectors.txt"
        vocab, w_in = load_vectors_txt(path)
        if len(sys.argv) >= 4:
            print_twins(w_in, vocab, sys.argv[3], 10, exclude={"<UNK>"})
        else:
            test_print_twins(w_in, vocab)
    elif len(sys.argv) >= 2 and sys.argv[1] == "--analogy":
        # Usage:
        #   uv run python tests.py --analogy output/vectors.txt paris france germany
        if len(sys.argv) < 6:
            raise SystemExit(
                "Usage: tests.py --analogy <vectors.txt> <a> <b> <c>  (a - b + c = ?)"
            )
        vocab, w_in = load_vectors_txt(sys.argv[2])
        print_analogy(w_in, vocab, sys.argv[3], sys.argv[4], sys.argv[5], 10, exclude={"<UNK>"})
    elif len(sys.argv) >= 2 and sys.argv[1] == "--analogies":
        # Usage:
        #   uv run python tests.py --analogies output/vectors.txt
        path = sys.argv[2] if len(sys.argv) >= 3 else "output/vectors.txt"
        vocab, w_in = load_vectors_txt(path)
        test_print_analogies(w_in, vocab, n_cases=10)
    else:
        run_all()
        print("OK")
