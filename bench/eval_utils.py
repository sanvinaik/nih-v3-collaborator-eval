
import hashlib
import math
from pathlib import Path
from typing import Sequence

import numpy as np


def tie_aware_mrr(
    scores: np.ndarray,
    target_positions: Sequence[int],
    tol: float = 1e-12,
) -> tuple[float, bool, int, bool]:
    """
    Exact expected reciprocal rank under uniform random tie-breaking.

    Returns:
        (expected_rr, is_tied, tie_block_size, is_zero_tie)
    """
    scores = np.asarray(scores, dtype=float)

    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("scores must be a non-empty 1D array")

    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must contain only finite values")

    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be a finite non-negative value")

    t_pos = list(target_positions)

    if not t_pos:
        raise ValueError("target_positions cannot be empty")

    if any(
        not isinstance(p, (int, np.integer))
        or isinstance(p, (bool, np.bool_))
        for p in t_pos
    ):
        raise TypeError("target positions must be integers")

    if len(set(t_pos)) != len(t_pos):
        raise ValueError("target_positions cannot contain duplicates")

    if any(p < 0 or p >= len(scores) for p in t_pos):
        raise IndexError("target position outside score array")

    t_scores = scores[t_pos]
    s_star = float(np.max(t_scores))

    strictly_better = int(np.sum(scores > s_star + tol))
    tied_all = int(np.sum(np.abs(scores - s_star) <= tol))
    tied_rel = int(np.sum(np.abs(t_scores - s_star) <= tol))

    if tied_all <= 1:
        return 1.0 / (strictly_better + 1), False, 1, False

    denom = math.comb(tied_all, tied_rel)
    expected_rr = 0.0

    for k in range(1, tied_all - tied_rel + 2):
        probability = (
            math.comb(tied_all - k, tied_rel - 1) / denom
        )
        expected_rr += probability / (strictly_better + k)

    return (
        float(expected_rr),
        True,
        tied_all,
        abs(s_star) <= tol,
    )


def cluster_boot_diff_null_v2(
    diffs: Sequence[float],
    labels: Sequence[int],
    clusters: Sequence[str],
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float, float, int]:
    """
    Anchor-clustered paired, null-centered percentile bootstrap.

    Observed statistic:
        mean(diffs | label=1) - mean(diffs | label=0)

    Confidence interval:
        Ordinary anchor-cluster bootstrap percentile interval.

    P-value:
        Two-sided null-centered cluster bootstrap p-value with
        finite-sample correction.

    Returns:
        (observed_difference, ci_lower, ci_upper, p_value, skipped_draws)
    """
    arr = np.asarray(diffs, dtype=float)
    lab = np.asarray(labels)
    cluster_arr = np.asarray(clusters, dtype=str)

    if arr.ndim != 1 or lab.ndim != 1 or cluster_arr.ndim != 1:
        raise ValueError("diffs, labels, and clusters must be 1D")

    if not (len(arr) == len(lab) == len(cluster_arr)):
        raise ValueError("diffs, labels, and clusters must have equal lengths")

    if len(arr) == 0:
        raise ValueError("Input arrays cannot be empty")

    if not np.all(np.isfinite(arr)):
        raise ValueError("diffs must contain only finite values")

    if not np.all(np.isin(lab, [0, 1])):
        raise ValueError("labels must contain only 0 and 1")

    if not np.any(lab == 0) or not np.any(lab == 1):
        raise ValueError("Both label groups must contain observations")

    if np.any(cluster_arr == ""):
        raise ValueError("Cluster identifiers cannot be empty")

    if not isinstance(n_boot, (int, np.integer)) or n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")

    m1 = float(np.mean(arr[lab == 1]))
    m0 = float(np.mean(arr[lab == 0]))
    obs = m1 - m0

    arr_null = np.where(lab == 1, arr - m1, arr - m0)

    idx_by_cluster: dict[str, list[int]] = {}

    for i, cluster in enumerate(cluster_arr):
        idx_by_cluster.setdefault(str(cluster), []).append(i)

    unique_clusters = sorted(idx_by_cluster)
    n_clusters = len(unique_clusters)

    if n_clusters < 2:
        raise ValueError("At least two distinct clusters are required")

    rng = np.random.default_rng(seed)

    bootstrap_stats = []
    null_stats = []
    skipped = 0

    for _ in range(n_boot):
        sampled = rng.integers(0, n_clusters, size=n_clusters)

        selected = []

        for draw in sampled:
            selected.extend(idx_by_cluster[unique_clusters[draw]])

        selected = np.asarray(selected, dtype=int)

        sampled_labels = lab[selected]

        if not np.any(sampled_labels == 0) or not np.any(sampled_labels == 1):
            skipped += 1
            continue

        sampled_diffs = arr[selected]
        sampled_null = arr_null[selected]

        stat = (
            np.mean(sampled_diffs[sampled_labels == 1])
            - np.mean(sampled_diffs[sampled_labels == 0])
        )

        null_stat = (
            np.mean(sampled_null[sampled_labels == 1])
            - np.mean(sampled_null[sampled_labels == 0])
        )

        bootstrap_stats.append(float(stat))
        null_stats.append(float(null_stat))

    if not bootstrap_stats:
        raise RuntimeError(
            "No valid bootstrap draws. Check cluster/group distribution."
        )

    bootstrap_stats = np.asarray(bootstrap_stats)
    null_stats = np.asarray(null_stats)

    ci_lower, ci_upper = np.percentile(
        bootstrap_stats, [2.5, 97.5]
    )

    p_value = (
        1 + np.sum(np.abs(null_stats) >= abs(obs))
    ) / (len(null_stats) + 1)

    return (
        float(obs),
        float(ci_lower),
        float(ci_upper),
        float(p_value),
        int(skipped),
    )


def hash_texts_and_model(
    texts: Sequence[str],
    model_name: str,
    model_revision: str = "",
) -> str:
    """
    Hash model identity and ordered input texts.

    Length-prefixing avoids ambiguous concatenation.
    Include model_revision when model weights/configuration change.
    """
    h = hashlib.sha256()

    def update_field(value: str):
        if not isinstance(value, str):
            raise TypeError("Hash inputs must be strings")

        encoded = value.encode("utf-8")
        h.update(len(encoded).to_bytes(8, byteorder="big"))
        h.update(encoded)

    update_field(model_name)
    update_field(model_revision)

    h.update(len(texts).to_bytes(8, byteorder="big"))

    for text in texts:
        update_field(text)

    return h.hexdigest()


def load_or_encode_hashed(
    cache_path: Path,
    key: str,
    texts: Sequence[str],
    model_name: str,
    encoder,
    batch_size: int = 64,
    model_revision: str = "",
) -> np.ndarray:
    """
    Content-hash-validated embedding cache.

    Validates:
        - Exact ordered text content
        - Model name and revision
        - Embedding dimensions
        - Finite embedding values

    Uses atomic replacement when writing the cache.
    """
    cache_path = Path(cache_path)
    texts = list(texts)

    if not key or not isinstance(key, str):
        raise ValueError("key must be a non-empty string")

    if not texts:
        raise ValueError("texts cannot be empty")

    if not all(isinstance(t, str) for t in texts):
        raise TypeError("All texts must be strings")

    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    digest = hash_texts_and_model(
        texts,
        model_name,
        model_revision,
    )

    hash_key = f"{key}__sha256"

    data = {}

    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                data = {
                    name: cached[name].copy()
                    for name in cached.files
                }
        except (OSError, ValueError, EOFError):
            data = {}

    if key in data and hash_key in data:
        cached_embs = data[key]
        cached_hash = str(data[hash_key].item())

        if (
            cached_hash == digest
            and cached_embs.ndim == 2
            and cached_embs.shape[0] == len(texts)
            and cached_embs.shape[1] > 0
            and np.all(np.isfinite(cached_embs))
        ):
            return cached_embs.astype(np.float32, copy=False)

    embeddings = encoder.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
        raise ValueError(
            "Encoder returned an unexpected embedding shape: "
            f"{embeddings.shape}"
        )

    if embeddings.shape[1] == 0:
        raise ValueError("Encoder returned zero-dimensional embeddings")

    if not np.all(np.isfinite(embeddings)):
        raise ValueError("Encoder returned non-finite embeddings")

    data[key] = embeddings
    data[hash_key] = np.array(digest)

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = cache_path.with_name(
        cache_path.name + ".tmp.npz"
    )

    try:
        np.savez_compressed(temp_path, **data)
        temp_path.replace(cache_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return embeddings


def cluster_boot_mean_null_v2(
    values: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float, float, int]:
    """
    Anchor-clustered percentile bootstrap for a single mean.

    Returns:
        (observed_mean, ci_lower, ci_upper, p_value, skipped_draws)

    The p-value uses a null-centered bootstrap distribution.
    """
    arr = np.asarray(values, dtype=float)
    cluster_arr = np.asarray(clusters, dtype=str)

    if arr.ndim != 1 or cluster_arr.ndim != 1:
        raise ValueError("values and clusters must be 1D")

    if len(arr) != len(cluster_arr) or len(arr) == 0:
        raise ValueError("values and clusters must have equal nonzero lengths")

    if not np.all(np.isfinite(arr)):
        raise ValueError("values must contain only finite values")

    if np.any(cluster_arr == ""):
        raise ValueError("Cluster identifiers cannot be empty")

    if not isinstance(n_boot, (int, np.integer)) or n_boot <= 0:
        raise ValueError("n_boot must be a positive integer")

    idx_by_cluster: dict[str, list[int]] = {}

    for i, cluster in enumerate(cluster_arr):
        idx_by_cluster.setdefault(str(cluster), []).append(i)

    unique_clusters = sorted(idx_by_cluster)
    n_clusters = len(unique_clusters)

    if n_clusters < 2:
        raise ValueError("At least two distinct clusters are required")

    obs = float(np.mean(arr))
    arr_null = arr - obs

    rng = np.random.default_rng(seed)

    bootstrap_stats = []
    null_stats = []

    for _ in range(n_boot):
        sampled = rng.integers(0, n_clusters, size=n_clusters)

        selected = []

        for draw in sampled:
            selected.extend(idx_by_cluster[unique_clusters[draw]])

        selected = np.asarray(selected, dtype=int)

        bootstrap_stats.append(float(np.mean(arr[selected])))
        null_stats.append(float(np.mean(arr_null[selected])))

    bootstrap_stats = np.asarray(bootstrap_stats)
    null_stats = np.asarray(null_stats)

    ci_lower, ci_upper = np.percentile(
        bootstrap_stats, [2.5, 97.5]
    )

    p_value = (
        1 + np.sum(np.abs(null_stats) >= abs(obs))
    ) / (len(null_stats) + 1)

    return (
        obs,
        float(ci_lower),
        float(ci_upper),
        float(p_value),
        0,
    )

