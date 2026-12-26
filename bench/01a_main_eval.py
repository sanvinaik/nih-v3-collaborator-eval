
import json
import math
import re
import platform
from collections import Counter
from pathlib import Path

import numpy as np

from bench.eval_utils import (
    tie_aware_mrr,
    cluster_boot_diff_null_v2,
    cluster_boot_mean_null_v2,
)


# =============================================================
# CONFIGURATION
# =============================================================

DATA = Path("bench/data")

CACHE_PATH = DATA / "v3_emb_cache.npz"
CACHE_LOOKUP_PATH = DATA / "v3_emb_cache_texts.json"

N_BOOT = 10000
BOOT_SEED = 42

BM25_K1 = 1.5
BM25_B = 0.75

DOMAIN_WEIGHT = 0.80
SKILL_WEIGHT = 0.20

OVERLAP_THRESHOLD = 0.50

MODEL_NAMES = {
    "const_BGE": "BAAI/bge-small-en-v1.5",
    "const_MiniLM": "all-MiniLM-L6-v2",
}

CACHE_KEYS = {
    "const_BGE": {
        "queries": "bge_queries",
        "profiles": "bge_profiles",
    },
    "const_MiniLM": {
        "queries": "minilm_queries",
        "profiles": "minilm_profiles",
    },
}

STOP = {
    "the", "and", "for", "with", "from", "that", "this",
    "are", "was", "were", "into", "over", "under", "using",
    "based", "study", "project", "summary", "grant", "nih",
    "research", "aim", "aims", "specific", "data", "analysis",
    "of", "in", "to", "a", "an", "on", "by", "as", "at",
    "is", "be", "or",
}


# =============================================================
# 1. DATA LOADING AND PREPROCESSING
# =============================================================

def load_jsonl(path: Path) -> list[dict]:
    records = []

    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_no}: {exc}"
                ) from exc

    return records


def tok(s: str) -> list[str]:
    return [
        w
        for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    ]


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """
    Cosine similarity transformed from [-1, 1] to [0, 1].

    Assumes input embeddings are L2-normalized.
    """
    return np.clip((1.0 + mat @ vec) * 0.5, 0.0, 1.0)


def profile_at(
    hist_by_uid: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    query_core: str,
) -> list[dict]:
    """
    Strictly pre-cutoff history, excluding the query core.
    """
    return [
        h
        for h in hist_by_uid.get(uid, [])
        if int(h["fiscal_year"]) < cutoff_fy
        and h["core_project_num"] != query_core
    ]


def build_profile_texts(
    grants: list[dict],
) -> tuple[str, str]:
    """
    Must remain identical to the cache-building implementation.
    """
    titles = " | ".join(
        dict.fromkeys(
            g["title"]
            for g in grants
            if g.get("title")
        )
    )

    terms = " ".join(
        dict.fromkeys(
            g["terms"]
            for g in grants
            if g.get("terms")
        )
    )

    return titles, terms[:4000]


def prior_co_pi_ids_at(
    hist_by_uid: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    query_core: str,
) -> set[str]:
    out = set()

    for grant in profile_at(
        hist_by_uid,
        uid,
        cutoff_fy,
        query_core,
    ):
        for pid in grant.get("pi_ids", []):
            if pid != uid:
                out.add(pid)

    return out


# =============================================================
# 2. DATASET VALIDATION AND EVALUATION SET
# =============================================================

def validate_project_membership(
    project: dict,
    hist_by_uid: dict[str, list[dict]],
) -> None:
    """
    Verify that the project PI list includes the anchor and
    every target collaborator, and that all relevant IDs have
    investigator histories.
    """
    core = project["core_project_num"]

    anchor = project["anchor_user_id"]
    targets_list = project["collaborator_user_ids"]
    pi_list = project["pi_ids"]

    targets = set(targets_list)
    pi_ids = set(pi_list)

    if len(targets_list) != len(targets):
        raise AssertionError(
            f"{core}: duplicate collaborator IDs"
        )

    if len(pi_list) != len(pi_ids):
        raise AssertionError(
            f"{core}: duplicate PI IDs"
        )

    if not targets:
        raise AssertionError(
            f"{core}: project has no collaborator targets"
        )

    if anchor in targets:
        raise AssertionError(
            f"{core}: anchor is also listed as a target"
        )

    expected = {anchor} | targets

    missing_from_pi_list = expected - pi_ids

    if missing_from_pi_list:
        raise AssertionError(
            f"{core}: anchor/targets missing from pi_ids: "
            f"{missing_from_pi_list}"
        )

    missing_histories = pi_ids - set(hist_by_uid)

    if missing_histories:
        raise AssertionError(
            f"{core}: PI IDs missing investigator histories: "
            f"{missing_histories}"
        )


def build_evaluation_set(
    raw_projects: list[dict],
    hist_by_uid: dict[str, list[dict]],
) -> list[dict]:
    """
    Primary evaluation set:
    anchor and every target have at least one prior grant
    at the true first fiscal year of the query core.
    """
    eval_projects = []

    for project in raw_projects:
        validate_project_membership(project, hist_by_uid)

        core = project["core_project_num"]

        representative_fy = int(
            project.get(
                "representative_fiscal_year",
                project["fiscal_year"],
            )
        )

        project_fys = [
            int(grant["fiscal_year"])
            for uid in project["pi_ids"]
            for grant in hist_by_uid[uid]
            if grant["core_project_num"] == core
        ]

        if not project_fys:
            raise AssertionError(
                f"{core}: no matching project history found"
            )

        true_first_fy = min(
            [representative_fy] + project_fys
        )

        anchor = project["anchor_user_id"]
        targets = project["collaborator_user_ids"]

        if not profile_at(
            hist_by_uid,
            anchor,
            true_first_fy,
            core,
        ):
            continue

        if not all(
            profile_at(
                hist_by_uid,
                target,
                true_first_fy,
                core,
            )
            for target in targets
        ):
            continue

        eval_projects.append({
            **project,
            "cutoff_fy": true_first_fy,
        })

    return eval_projects


# =============================================================
# 3. LABELS: PRIOR TIE AND TITLE OVERLAP
# =============================================================

def calculate_title_coverage(
    project: dict,
    hist_by_uid: dict[str, list[dict]],
) -> tuple[float, float]:
    """
    Calculate query-title token coverage against historical
    collaborator titles.

    Returns:
        (maximum target-level coverage, mean target-level coverage)

    Coverage = |query title tokens intersect historical title tokens|
               / |query title tokens|

    This is asymmetric query-title token coverage, not a
    symmetric semantic similarity measure.
    """
    query_tokens = set(tok(project.get("title", "")))

    if not query_tokens:
        return 0.0, 0.0

    coverages = []

    for target in project["collaborator_user_ids"]:
        grants = profile_at(
            hist_by_uid,
            target,
            project["cutoff_fy"],
            project["core_project_num"],
        )

        historical_titles, _ = build_profile_texts(grants)

        target_tokens = set(tok(historical_titles))

        coverage = (
            len(query_tokens & target_tokens)
            / len(query_tokens)
        )

        coverages.append(coverage)

    if not coverages:
        return 0.0, 0.0

    return max(coverages), float(np.mean(coverages))


def build_labels(
    eval_projects: list[dict],
    hist_by_uid: dict[str, list[dict]],
):
    n = len(eval_projects)

    prior_flag = np.zeros(n, dtype=bool)
    overlap_max = np.zeros(n, dtype=np.float64)
    overlap_mean = np.zeros(n, dtype=np.float64)

    anchors = []

    for i, project in enumerate(eval_projects):
        core = project["core_project_num"]
        cutoff = project["cutoff_fy"]
        anchor = project["anchor_user_id"]

        anchors.append(anchor)

        prior_ids = prior_co_pi_ids_at(
            hist_by_uid,
            anchor,
            cutoff,
            core,
        )

        prior_flag[i] = any(
            target in prior_ids
            for target in project["collaborator_user_ids"]
        )

        maximum, mean = calculate_title_coverage(
            project,
            hist_by_uid,
        )

        overlap_max[i] = maximum
        overlap_mean[i] = mean

    overlap_high = overlap_max >= OVERLAP_THRESHOLD
    overlap_mean_high = overlap_mean >= OVERLAP_THRESHOLD

    return (
        prior_flag,
        overlap_max,
        overlap_mean,
        overlap_high,
        overlap_mean_high,
        anchors,
    )


# =============================================================
# 4. BM25
# =============================================================

def bm25_rank_mrr(
    query_text: str,
    docs: list[list[str]],
    candidate_indices: list[int],
    target_set: set[int],
) -> float:
    q = tok(query_text)

    if not q or not candidate_indices:
        return 0.0

    sub_docs = [
        docs[i]
        for i in candidate_indices
    ]

    n = len(sub_docs)

    dl = np.array(
        [len(doc) for doc in sub_docs],
        dtype=np.float64,
    )

    avgdl = float(dl.mean()) or 1.0

    tfs = [
        Counter(doc)
        for doc in sub_docs
    ]

    df = Counter()

    for tf in tfs:
        for word in tf:
            df[word] += 1

    scores = np.zeros(n, dtype=np.float64)

    for pos, tf in enumerate(tfs):
        doc_length = dl[pos]
        score = 0.0

        for word in q:
            if word not in tf:
                continue

            idf = math.log(
                1.0
                + (n - df[word] + 0.5)
                / (df[word] + 0.5)
            )

            numerator = tf[word] * (BM25_K1 + 1.0)

            denominator = (
                tf[word]
                + BM25_K1 * (
                    1.0 - BM25_B
                    + BM25_B * doc_length / avgdl
                )
            )

            score += idf * numerator / denominator

        scores[pos] = score

    target_positions = [
        pos
        for pos, candidate_idx in enumerate(candidate_indices)
        if candidate_idx in target_set
    ]

    if not target_positions:
        raise AssertionError(
            "No target found in BM25 candidate ranking"
        )

    return tie_aware_mrr(scores, target_positions)[0]


# =============================================================
# 5. CACHE RECONSTRUCTION AND VALIDATION
# =============================================================

def build_query_texts(
    eval_projects: list[dict],
) -> list[str]:
    """
    Must match the cache builder's query construction exactly.
    """
    return [
        (
            p.get("title", "")
            + " "
            + p.get("sanitized_desc", "")
        ).strip()
        for p in eval_projects
    ]


def build_expected_profile_texts(
    eval_projects: list[dict],
    unique_cutoffs: list[int],
    all_uids: list[str],
    hist_by_uid: dict[str, list[dict]],
) -> list[str]:
    """
    Reconstruct the exact profile-text collection created by
    the cache-building script.

    Includes:
      1. Base strictly pre-cutoff profiles for every UID and
         every unique cutoff.
      2. Query-specific profiles for every PI associated with
         every evaluation project, excluding that query core.

    The final list is sorted, matching the cache builder.
    """
    profile_texts = set()

    # Base pre-cutoff profiles.
    for cutoff in unique_cutoffs:
        for uid in all_uids:
            grants = [
                h
                for h in hist_by_uid[uid]
                if int(h["fiscal_year"]) < cutoff
            ]

            domain_text, skill_text = build_profile_texts(grants)

            profile_texts.add(domain_text)
            profile_texts.add(skill_text)

    # Query-specific excluded profiles.
    for project in eval_projects:
        cutoff = project["cutoff_fy"]
        core = project["core_project_num"]

        for uid in project["pi_ids"]:
            grants = profile_at(
                hist_by_uid,
                uid,
                cutoff,
                core,
            )

            domain_text, skill_text = build_profile_texts(grants)

            profile_texts.add(domain_text)
            profile_texts.add(skill_text)

    return sorted(profile_texts)


def validate_normalized_embeddings(
    name: str,
    array_name: str,
    embeddings: np.ndarray,
    expected_rows: int,
) -> None:
    """
    Validate shape, finite values, nonzero rows, and L2 norms.
    """
    if embeddings.ndim != 2:
        raise ValueError(
            f"{name}/{array_name}: expected 2D array, "
            f"got shape {embeddings.shape}"
        )

    if embeddings.shape[0] != expected_rows:
        raise ValueError(
            f"{name}/{array_name}: expected {expected_rows} rows, "
            f"got {embeddings.shape[0]}"
        )

    if embeddings.shape[1] == 0:
        raise ValueError(
            f"{name}/{array_name}: embedding dimension is zero"
        )

    if not np.issubdtype(embeddings.dtype, np.number):
        raise TypeError(
            f"{name}/{array_name}: non-numeric embedding dtype"
        )

    if not np.all(np.isfinite(embeddings)):
        raise ValueError(
            f"{name}/{array_name}: non-finite embedding values"
        )

    norms = np.linalg.norm(embeddings, axis=1)

    if np.any(norms < 1e-8):
        raise ValueError(
            f"{name}/{array_name}: zero or near-zero embedding row"
        )

    if not np.allclose(norms, 1.0, atol=1e-3, rtol=1e-3):
        max_deviation = float(np.max(np.abs(norms - 1.0)))

        raise ValueError(
            f"{name}/{array_name}: embeddings are not L2-normalized; "
            f"maximum norm deviation={max_deviation:.6f}"
        )


def load_and_validate_embedding_cache(
    expected_queries: list[str],
    expected_profile_texts: list[str],
) -> tuple[dict, dict[str, int]]:
    """
    Load cached embeddings and validate exact text alignment.

    Expected NPZ arrays:
        bge_queries
        bge_profiles
        minilm_queries
        minilm_profiles

    Expected lookup JSON:
        queries
        unique_profile_texts
    """
    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Embedding cache not found: {CACHE_PATH}. "
            "Run the cache-building script first."
        )

    if not CACHE_LOOKUP_PATH.exists():
        raise FileNotFoundError(
            f"Embedding lookup file not found: {CACHE_LOOKUP_PATH}. "
            "Run the cache-building script first."
        )

    print("\n[cache] Loading text lookup...")

    with CACHE_LOOKUP_PATH.open(encoding="utf-8") as f:
        lookup = json.load(f)

    if not isinstance(lookup, dict):
        raise ValueError("Cache lookup JSON must be an object")

    if "queries" not in lookup:
        raise ValueError("Cache lookup is missing 'queries'")

    if "unique_profile_texts" not in lookup:
        raise ValueError(
            "Cache lookup is missing 'unique_profile_texts'"
        )

    cached_queries = lookup["queries"]
    cached_profile_texts = lookup["unique_profile_texts"]

    if not isinstance(cached_queries, list):
        raise TypeError("Cached queries must be a list")

    if not isinstance(cached_profile_texts, list):
        raise TypeError("Cached profile texts must be a list")

    # Exact ordered query validation.
    if cached_queries != expected_queries:
        raise ValueError(
            "Cached query texts do not exactly match the current "
            "evaluation set and ordering. Rebuild the embedding cache."
        )

    # Exact ordered profile validation.
    if cached_profile_texts != expected_profile_texts:
        raise ValueError(
            "Cached profile texts do not exactly match the current "
            "dataset/profile construction. Rebuild the embedding cache."
        )

    if len(set(cached_profile_texts)) != len(cached_profile_texts):
        raise ValueError(
            "Cache lookup contains duplicate profile strings"
        )

    if len(cached_queries) != len(expected_queries):
        raise AssertionError("Unexpected query count after validation")

    if len(cached_profile_texts) != len(expected_profile_texts):
        raise AssertionError("Unexpected profile count after validation")

    text_to_index = {
        text: i
        for i, text in enumerate(cached_profile_texts)
    }

    print(
        f"[cache] Lookup validated: "
        f"{len(cached_queries)} queries, "
        f"{len(cached_profile_texts)} unique profiles"
    )

    # Load arrays and copy them out of the NPZ context.
    print("[cache] Loading embedding matrices...")

    embedding_arrays = {}

    with np.load(CACHE_PATH, allow_pickle=False) as cache:
        available_keys = set(cache.files)

        required_keys = {
            key
            for model_keys in CACHE_KEYS.values()
            for key in model_keys.values()
        }

        missing_keys = required_keys - available_keys

        if missing_keys:
            raise ValueError(
                f"Embedding NPZ is missing arrays: {sorted(missing_keys)}"
            )

        for name, keys in CACHE_KEYS.items():
            query_key = keys["queries"]
            profile_key = keys["profiles"]

            embedding_arrays[name] = {
                "queries": np.asarray(
                    cache[query_key],
                    dtype=np.float32,
                ).copy(),
                "profiles": np.asarray(
                    cache[profile_key],
                    dtype=np.float32,
                ).copy(),
            }

    # Validate every model's arrays.
    for name, arrays in embedding_arrays.items():
        query_embeddings = arrays["queries"]
        profile_embeddings = arrays["profiles"]

        validate_normalized_embeddings(
            name,
            "queries",
            query_embeddings,
            len(expected_queries),
        )

        validate_normalized_embeddings(
            name,
            "profiles",
            profile_embeddings,
            len(expected_profile_texts),
        )

        if query_embeddings.shape[1] != profile_embeddings.shape[1]:
            raise ValueError(
                f"{name}: query/profile embedding dimensions differ: "
                f"{query_embeddings.shape[1]} vs "
                f"{profile_embeddings.shape[1]}"
            )

        print(
            f"[cache] {name}: "
            f"queries={query_embeddings.shape}, "
            f"profiles={profile_embeddings.shape}"
        )

    return embedding_arrays, text_to_index


def build_base_profile_indices(
    unique_cutoffs: list[int],
    all_uids: list[str],
    hist_by_uid: dict[str, list[dict]],
    text_to_index: dict[str, int],
) -> tuple[dict, dict]:
    """
    Build UID/cutoff -> cached profile row mappings.

    These point to base pre-cutoff profile texts. Query-specific
    overrides are handled separately during evaluation.
    """
    base_domain_index = {}
    base_skill_index = {}

    for cutoff in unique_cutoffs:
        for uid in all_uids:
            grants = [
                h
                for h in hist_by_uid[uid]
                if int(h["fiscal_year"]) < cutoff
            ]

            domain_text, skill_text = build_profile_texts(grants)

            if domain_text not in text_to_index:
                raise KeyError(
                    f"Missing base domain profile in cache: "
                    f"uid={uid}, cutoff={cutoff}"
                )

            if skill_text not in text_to_index:
                raise KeyError(
                    f"Missing base skill profile in cache: "
                    f"uid={uid}, cutoff={cutoff}"
                )

            base_domain_index[(uid, cutoff)] = (
                text_to_index[domain_text]
            )

            base_skill_index[(uid, cutoff)] = (
                text_to_index[skill_text]
            )

    return base_domain_index, base_skill_index


def validate_query_specific_profile_coverage(
    eval_projects: list[dict],
    hist_by_uid: dict[str, list[dict]],
    text_to_index: dict[str, int],
) -> None:
    """
    Preflight validation: every query-specific PI domain/skill
    string must be represented in the cache.
    """
    required_profile_texts = set()

    for project in eval_projects:
        cutoff = project["cutoff_fy"]
        core = project["core_project_num"]

        for uid in project["pi_ids"]:
            grants = profile_at(
                hist_by_uid,
                uid,
                cutoff,
                core,
            )

            domain_text, skill_text = build_profile_texts(grants)

            required_profile_texts.add(domain_text)
            required_profile_texts.add(skill_text)

    missing = required_profile_texts - set(text_to_index)

    if missing:
        examples = list(missing)[:5]

        raise ValueError(
            f"{len(missing)} query-specific profile strings are "
            f"missing from the embedding cache. Examples: {examples}. "
            "Rebuild the cache."
        )

    print(
        "[cache] Query-specific profile coverage validated: "
        f"{len(required_profile_texts)} distinct strings"
    )


# =============================================================
# 6. BOOTSTRAP REPORTING
# =============================================================

def report_group_difference(
    values: np.ndarray,
    labels: np.ndarray,
    anchors: list[str],
    description: str,
):
    if len(values) != len(labels) or len(values) != len(anchors):
        raise ValueError(
            "Bootstrap inputs have inconsistent lengths"
        )

    labels = np.asarray(labels, dtype=bool)

    if not np.any(labels) or not np.any(~labels):
        print(
            f"  {description}: cannot calculate; one group is empty"
        )
        return None

    if len(set(anchors)) < 2:
        print(
            f"  {description}: cannot calculate; "
            "fewer than two independent anchor clusters"
        )
        return None

    obs, lo, hi, p, skipped = cluster_boot_diff_null_v2(
        values,
        labels.astype(int),
        anchors,
        n_boot=N_BOOT,
        seed=BOOT_SEED,
    )

    print(
        f"  {description}: {obs:+.4f} "
        f"[{lo:+.4f}, {hi:+.4f}] "
        f"| p={p:.4f} | skipped={skipped}"
    )

    return obs, lo, hi, p


def report_mean_difference(
    values: np.ndarray,
    anchors: list[str],
    description: str,
):
    if len(values) == 0:
        print(f"  {description}: no observations")
        return None

    if len(values) != len(anchors):
        raise ValueError(
            "Bootstrap values and anchors have inconsistent lengths"
        )

    if len(set(anchors)) < 2:
        print(
            f"  {description}: cannot calculate; "
            "fewer than two independent anchor clusters"
        )
        return None

    obs, lo, hi, p, skipped = cluster_boot_mean_null_v2(
        values,
        anchors,
        n_boot=N_BOOT,
        seed=BOOT_SEED,
    )

    print(
        f"  {description}: {obs:+.4f} "
        f"[{lo:+.4f}, {hi:+.4f}] "
        f"| p={p:.4f} | skipped={skipped}"
    )

    return obs, lo, hi, p


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """
    Holm step-down adjustment.
    """
    p = np.asarray(pvals, dtype=float)

    if p.ndim != 1 or np.any(~np.isfinite(p)):
        raise ValueError(
            "p-values must be a finite 1D array"
        )

    if np.any((p < 0) | (p > 1)):
        raise ValueError(
            "p-values must lie between 0 and 1"
        )

    m = len(p)

    if m == 0:
        return []

    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)

    running = 0.0

    for rank, idx in enumerate(order):
        value = (m - rank) * p[idx]
        running = max(running, value)
        adjusted[idx] = min(running, 1.0)

    return adjusted.tolist()


# =============================================================
# 7. MAIN EXPERIMENT
# =============================================================

def main() -> None:
    print("[load] Reading dataset...")

    projects_path = DATA / "nih_v3_projects.jsonl"
    histories_path = DATA / "nih_v3_pi_history.jsonl"

    raw_projects = load_jsonl(projects_path)
    raw_histories = load_jsonl(histories_path)

    hist_by_uid = {}

    for record in raw_histories:
        uid = record["user_id"]

        if uid in hist_by_uid:
            raise ValueError(
                f"Duplicate investigator history: {uid}"
            )

        hist_by_uid[uid] = record["history"]

    all_uids = sorted(hist_by_uid)

    u2i = {
        uid: i
        for i, uid in enumerate(all_uids)
    }

    # ---------------------------------------------------------
    # Build evaluation set.
    # ---------------------------------------------------------

    eval_projects = build_evaluation_set(
        raw_projects,
        hist_by_uid,
    )

    n_projects = len(eval_projects)

    if n_projects == 0:
        raise RuntimeError(
            "Primary evaluation set is empty"
        )

    print(
        f"[load] Primary evaluation set: {n_projects} projects, "
        f"{len(all_uids)} investigators"
    )

    # Confirm all project PIs can be mapped to the history index.
    for project in eval_projects:
        missing = set(project["pi_ids"]) - set(u2i)

        if missing:
            raise AssertionError(
                f"{project['core_project_num']}: "
                f"PI IDs absent from investigator index: {missing}"
            )

    # ---------------------------------------------------------
    # Labels and overlap measurements.
    # ---------------------------------------------------------

    (
        prior_flag,
        overlap_max,
        overlap_mean,
        overlap_high,
        overlap_mean_high,
        anchors,
    ) = build_labels(
        eval_projects,
        hist_by_uid,
    )

    print(
        f"[labels] Prior NIH co-PI: {int(prior_flag.sum())} | "
        f"No prior NIH co-PI: {int((~prior_flag).sum())}"
    )

    print(
        f"[labels] Max query-title coverage >= "
        f"{OVERLAP_THRESHOLD:.2f}: "
        f"{int(overlap_high.sum())} | "
        f"Below: {int((~overlap_high).sum())}"
    )

    print(
        f"[sensitivity] Mean target coverage >= "
        f"{OVERLAP_THRESHOLD:.2f}: "
        f"{int(overlap_mean_high.sum())} | "
        f"Below: {int((~overlap_mean_high).sum())}"
    )

    tp = int((prior_flag & overlap_high).sum())
    fp = int(((~prior_flag) & overlap_high).sum())
    fn = int((prior_flag & (~overlap_high)).sum())

    precision = (
        tp / (tp + fp)
        if tp + fp
        else float("nan")
    )

    recall = (
        tp / (tp + fn)
        if tp + fn
        else float("nan")
    )

    print(
        f"[audit] Maximum coverage vs prior co-PI: "
        f"precision={precision:.3f}, recall={recall:.3f}"
    )

    target_counts = np.array(
        [
            len(p["collaborator_user_ids"])
            for p in eval_projects
        ],
        dtype=int,
    )

    print(
        "[overlap] Target count: "
        f"mean={target_counts.mean():.2f}, "
        f"median={np.median(target_counts):.1f}"
    )

    if np.any(overlap_high):
        print(
            "[overlap] Mean target count in high-coverage group:",
            f"{target_counts[overlap_high].mean():.2f}",
        )

    if np.any(~overlap_high):
        print(
            "[overlap] Mean target count in low-coverage group:",
            f"{target_counts[~overlap_high].mean():.2f}",
        )

    # ---------------------------------------------------------
    # Environment and model metadata.
    # ---------------------------------------------------------

    print("\n[environment]")
    print("  Python:", platform.python_version())
    print("  NumPy:", np.__version__)

    print("\n[models]")

    for name, model_name in MODEL_NAMES.items():
        print(f"  {name}: {model_name}")

    # ---------------------------------------------------------
    # Construct query texts and profile lookup expectations.
    # ---------------------------------------------------------

    q_texts = build_query_texts(eval_projects)

    unique_cutoffs = sorted({
        p["cutoff_fy"]
        for p in eval_projects
    })

    print("\n[cache] Unique cutoff years:", unique_cutoffs)

    expected_profile_texts = build_expected_profile_texts(
        eval_projects,
        unique_cutoffs,
        all_uids,
        hist_by_uid,
    )

    print(
        f"[cache] Expected query texts: {len(q_texts)}"
    )

    print(
        f"[cache] Expected unique profile texts: "
        f"{len(expected_profile_texts)}"
    )

    # ---------------------------------------------------------
    # Load and validate precomputed embeddings.
    # ---------------------------------------------------------

    embedding_arrays, text_to_index = (
        load_and_validate_embedding_cache(
            q_texts,
            expected_profile_texts,
        )
    )

    validate_query_specific_profile_coverage(
        eval_projects,
        hist_by_uid,
        text_to_index,
    )

    # ---------------------------------------------------------
    # Build base profile lookup indices.
    # ---------------------------------------------------------

    (
        base_domain_index,
        base_skill_index,
    ) = build_base_profile_indices(
        unique_cutoffs,
        all_uids,
        hist_by_uid,
        text_to_index,
    )

    print(
        f"[cache] Base profile mappings constructed for "
        f"{len(unique_cutoffs) * len(all_uids)} "
        "UID/cutoff combinations"
    )

    # ---------------------------------------------------------
    # Retrieve cached query embeddings.
    # ---------------------------------------------------------

    q_embs = {}

    for name, arrays in embedding_arrays.items():
        q_embs[name] = arrays["queries"]

    # One shared profile matrix per model.
    profile_mats = {
        name: arrays["profiles"]
        for name, arrays in embedding_arrays.items()
    }

    # ---------------------------------------------------------
    # Evaluate Protocol A.
    # ---------------------------------------------------------

    method_names = [
        "BM25",
        "const_BGE",
        "const_MiniLM",
    ]

    mrr = {
        name: np.zeros(n_projects, dtype=np.float64)
        for name in method_names
    }

    pool_sizes = []

    for pi, project in enumerate(eval_projects):
        cutoff = project["cutoff_fy"]
        core = project["core_project_num"]

        anchor = project["anchor_user_id"]
        anchor_idx = u2i[anchor]

        targets = {
            u2i[t]
            for t in project["collaborator_user_ids"]
        }

        # -----------------------------------------------------
        # Candidate pool: all investigators with at least one
        # valid pre-cutoff grant, excluding the anchor.
        # -----------------------------------------------------

        candidate_indices = [
            i
            for i, uid in enumerate(all_uids)
            if i != anchor_idx
            and profile_at(
                hist_by_uid,
                uid,
                cutoff,
                core,
            )
        ]

        pool_sizes.append(len(candidate_indices))

        missing_targets = targets - set(candidate_indices)

        if missing_targets:
            raise AssertionError(
                f"{core}: targets absent from candidate pool: "
                f"{missing_targets}"
            )

        target_positions = [
            pos
            for pos, candidate_idx in enumerate(candidate_indices)
            if candidate_idx in targets
        ]

        if not target_positions:
            raise AssertionError(
                f"{core}: no target found in candidate ranking"
            )

        # -----------------------------------------------------
        # BM25: query-specific candidate profiles.
        # -----------------------------------------------------

        docs = [
            tok(
                base_domain_text
                + " "
                + base_skill_text
            )
            for base_domain_text, base_skill_text in [
                (
                    # Reconstruct from the same base profile
                    # definition used to build the cache.
                    build_profile_texts([
                        h
                        for h in hist_by_uid[uid]
                        if int(h["fiscal_year"]) < cutoff
                    ])
                )
                for uid in all_uids
            ]
        ]

        # Replace profiles for every PI associated with the
        # query project, explicitly excluding the query core.
        for uid in project["pi_ids"]:
            grants = profile_at(
                hist_by_uid,
                uid,
                cutoff,
                core,
            )

            domain_text, skill_text = build_profile_texts(grants)

            docs[u2i[uid]] = tok(
                domain_text + " " + skill_text
            )

        mrr["BM25"][pi] = bm25_rank_mrr(
            q_texts[pi],
            docs,
            candidate_indices,
            targets,
        )

        # -----------------------------------------------------
        # Factored zero-shot dense baselines.
        # -----------------------------------------------------

        for name in MODEL_NAMES:
            matrix = profile_mats[name]

            # Gather base pre-cutoff profile embeddings.
            domain_indices = np.array(
                [
                    base_domain_index[(uid, cutoff)]
                    for uid in all_uids
                ],
                dtype=np.int64,
            )

            skill_indices = np.array(
                [
                    base_skill_index[(uid, cutoff)]
                    for uid in all_uids
                ],
                dtype=np.int64,
            )

            domain_embeddings = matrix[domain_indices].copy()
            skill_embeddings = matrix[skill_indices].copy()

            # Override every PI associated with this query
            # using the query-core-excluded cached profile.
            for uid in project["pi_ids"]:
                grants = profile_at(
                    hist_by_uid,
                    uid,
                    cutoff,
                    core,
                )

                domain_text, skill_text = build_profile_texts(
                    grants
                )

                domain_cache_idx = text_to_index[domain_text]
                skill_cache_idx = text_to_index[skill_text]

                domain_embeddings[u2i[uid]] = (
                    matrix[domain_cache_idx]
                )

                skill_embeddings[u2i[uid]] = (
                    matrix[skill_cache_idx]
                )

            domain_similarity = bcos(
                domain_embeddings[candidate_indices],
                domain_embeddings[anchor_idx],
            )

            skill_query_similarity = bcos(
                skill_embeddings[candidate_indices],
                q_embs[name][pi],
            )

            scores = (
                DOMAIN_WEIGHT * np.sqrt(domain_similarity)
                + SKILL_WEIGHT * skill_query_similarity
            )

            mrr[name][pi] = tie_aware_mrr(
                scores,
                target_positions,
            )[0]

        if (pi + 1) % 25 == 0:
            print(
                f"[eval] Completed {pi + 1}/{n_projects} projects",
                flush=True,
            )

    # ---------------------------------------------------------
    # Protocol A summary.
    # ---------------------------------------------------------

    print("\n[pool] Protocol A candidate pool:")
    print(
        f"  Mean={np.mean(pool_sizes):.1f}, "
        f"Min={min(pool_sizes)}, Max={max(pool_sizes)}"
    )

    # ---------------------------------------------------------
    # TABLE 1: MRR by prior-tie status.
    # ---------------------------------------------------------

    print(
        "\n=== TABLE 1. PER-METHOD MRR BY HISTORICAL TIE "
        "(ANCHOR-CLUSTERED BOOTSTRAP) ==="
    )

    if not np.any(prior_flag) or not np.any(~prior_flag):
        raise RuntimeError(
            "Prior-tie comparison requires both groups"
        )

    for name in method_names:
        values = mrr[name]

        if len(set(anchors)) < 2:
            raise RuntimeError(
                "Prior-tie comparison requires at least two "
                "distinct anchor clusters"
            )

        obs, lo, hi, p, skipped = cluster_boot_diff_null_v2(
            values,
            prior_flag.astype(int),
            anchors,
            n_boot=N_BOOT,
            seed=BOOT_SEED,
        )

        print(
            f"  {name:12s} | "
            f"Agg={values.mean():.4f} | "
            f"Prior={values[prior_flag].mean():.4f} | "
            f"NoPrior={values[~prior_flag].mean():.4f} | "
            f"Diff={obs:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
            f"p={p:.4f} | skipped={skipped}"
        )

    # ---------------------------------------------------------
    # TABLE 2: No-prior-tie BM25 advantage.
    # ---------------------------------------------------------

    print(
        "\n=== TABLE 2. BM25 ADVANTAGE IN NO-PRIOR-TIE PROJECTS ==="
    )

    no_prior_indices = np.where(~prior_flag)[0]

    no_prior_anchors = [
        anchors[i]
        for i in no_prior_indices
    ]

    no_prior_diffs = {}

    for name in ["const_BGE", "const_MiniLM"]:
        differences = (
            mrr["BM25"] - mrr[name]
        )[no_prior_indices]

        no_prior_diffs[name] = differences

        report_mean_difference(
            differences,
            no_prior_anchors,
            f"BM25 - {name} (n={len(differences)})",
        )

    # ---------------------------------------------------------
    # TABLE 3: Prior-tie interaction.
    # ---------------------------------------------------------

    print(
        "\n=== TABLE 3. PRIOR-TIE INTERACTIONS "
        "(BM25 ADVANTAGE: PRIOR MINUS NO-PRIOR) ==="
    )

    interaction_results = []

    for name in ["const_MiniLM", "const_BGE"]:
        differences = mrr["BM25"] - mrr[name]

        result = report_group_difference(
            differences,
            prior_flag,
            anchors,
            f"Interaction BM25 - {name}",
        )

        if result is not None:
            interaction_results.append(
                (name, *result)
            )

    adjusted_p = holm_bonferroni(
        [row[4] for row in interaction_results]
    )

    for row, adjusted in zip(
        interaction_results,
        adjusted_p,
    ):
        name, obs, lo, hi, raw_p = row

        print(
            f"  Holm-adjusted {name}: "
            f"raw p={raw_p:.4f}, adjusted p={adjusted:.4f}"
        )

    # ---------------------------------------------------------
    # TABLE 4: Prior tie x maximum query-title coverage.
    # ---------------------------------------------------------

    print(
        "\n=== TABLE 4. PRIOR TIE x MAXIMUM QUERY-TITLE COVERAGE ==="
    )

    for prior_value, prior_label in [
        (False, "NoPrior"),
        (True, "Prior"),
    ]:
        for overlap_value, overlap_label in [
            (False, "<0.50"),
            (True, ">=0.50"),
        ]:
            mask = (
                (prior_flag == prior_value)
                & (overlap_high == overlap_value)
            )

            count = int(mask.sum())

            if count == 0:
                print(
                    f"  {prior_label} | {overlap_label} | n=0"
                )
                continue

            print(
                f"  {prior_label} | {overlap_label} | "
                f"n={count:3d} | "
                f"BM25={mrr['BM25'][mask].mean():.4f} | "
                f"BGE={mrr['const_BGE'][mask].mean():.4f} | "
                f"MiniLM={mrr['const_MiniLM'][mask].mean():.4f}"
            )

    # ---------------------------------------------------------
    # TABLE 5: Mean-coverage sensitivity classification.
    # ---------------------------------------------------------

    print(
        "\n=== TABLE 5. SENSITIVITY: MEAN TARGET-LEVEL COVERAGE ==="
    )

    for prior_value, prior_label in [
        (False, "NoPrior"),
        (True, "Prior"),
    ]:
        for overlap_value, overlap_label in [
            (False, "<0.50"),
            (True, ">=0.50"),
        ]:
            mask = (
                (prior_flag == prior_value)
                & (overlap_mean_high == overlap_value)
            )

            count = int(mask.sum())

            if count == 0:
                print(
                    f"  {prior_label} | {overlap_label} | n=0"
                )
                continue

            print(
                f"  {prior_label} | {overlap_label} | "
                f"n={count:3d} | "
                f"BM25={mrr['BM25'][mask].mean():.4f} | "
                f"BGE={mrr['const_BGE'][mask].mean():.4f} | "
                f"MiniLM={mrr['const_MiniLM'][mask].mean():.4f}"
            )

    # ---------------------------------------------------------
    # TABLE 6: Cleanest discovery cell.
    # ---------------------------------------------------------

    clean_mask = (
        (~prior_flag)
        & (~overlap_high)
    )

    clean_indices = np.where(clean_mask)[0]

    clean_anchors = [
        anchors[i]
        for i in clean_indices
    ]

    print(
        "\n=== TABLE 6. NO PRIOR TIE + MAXIMUM COVERAGE < 0.50 ==="
    )

    print("  n =", len(clean_indices))

    if len(clean_indices) > 0:
        for name in ["const_BGE", "const_MiniLM"]:
            differences = (
                mrr["BM25"] - mrr[name]
            )[clean_indices]

            report_mean_difference(
                differences,
                clean_anchors,
                f"BM25 - {name}",
            )

    # ---------------------------------------------------------
    # Save project-level results for reproducibility.
    # ---------------------------------------------------------

    output_path = DATA / "nih_v3_primary_eval_results.json"

    results = []

    for i, project in enumerate(eval_projects):
        results.append({
            "core_project_num": project["core_project_num"],
            "anchor_user_id": project["anchor_user_id"],
            "cutoff_fy": project["cutoff_fy"],
            "prior_tie": bool(prior_flag[i]),
            "max_query_title_coverage": float(overlap_max[i]),
            "mean_query_title_coverage": float(overlap_mean[i]),
            "max_coverage_high": bool(overlap_high[i]),
            "mean_coverage_high": bool(overlap_mean_high[i]),
            "n_targets": len(project["collaborator_user_ids"]),
            "mrr_bm25": float(mrr["BM25"][i]),
            "mrr_bge": float(mrr["const_BGE"][i]),
            "mrr_minilm": float(mrr["const_MiniLM"][i]),
            "candidate_pool_size": int(pool_sizes[i]),
        })

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    print("\n[save] Project-level results:", output_path)
    print("[done] Evaluation completed.")


if __name__ == "__main__":
    main()