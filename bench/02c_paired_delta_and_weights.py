import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.eval_utils import tie_aware_mrr


DATA = Path("bench/data")

# Existing caches built earlier in the suite
PRIMARY_CACHE_PATH = DATA / "v3_emb_cache.npz"
PRIMARY_TEXTS_PATH = DATA / "v3_emb_cache_texts.json"

FULLTEXT_CACHE_PATH = DATA / "v3_emb_cache_fulltext.npz"
FULLTEXT_KEY = "minilm_fulltext_all"

SHARED_MINILM_NPZ = DATA / "v3_shared_removal_minilm.npz"
SHARED_MINILM_JSON = DATA / "v3_shared_removal_minilm_texts.json"

SHARED_BGE_NPZ = DATA / "v3_shared_removal_bge.npz"
SHARED_BGE_JSON = DATA / "v3_shared_removal_bge_texts.json"

MINILM_MODEL = "all-MiniLM-L6-v2"
BGE_MODEL = "BAAI/bge-small-en-v1.5"

N_BOOT = 10_000
BOOT_SEED = 42

STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was",
    "were", "into", "over", "under", "using", "based", "study",
    "project", "summary", "grant", "nih", "research", "aim", "aims",
    "specific", "data", "analysis", "of", "in", "to", "a", "an",
    "on", "by", "as", "at", "is", "be", "or",
}


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL records and report malformed lines."""
    records = []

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
    """Apply the fixed BM25 tokenization rules."""
    return [
        w
        for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    ]


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Map cosine similarity from [-1, 1] to [0, 1]."""
    return np.clip(
        (1.0 + (mat @ vec)) * 0.5,
        0.0,
        1.0,
    )


def profile_at(
    hist: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    core_num: str,
    exclude_cores: set[str] | None = None,
) -> list[dict]:
    """Return historical grants strictly before the cutoff."""
    excluded = exclude_cores or set()

    return [
        grant
        for grant in hist.get(uid, [])
        if int(grant["fiscal_year"]) < cutoff_fy
        and grant["core_project_num"] != core_num
        and grant["core_project_num"] not in excluded
    ]


def build_dom_skills(
    grants: list[dict],
) -> tuple[str, str, str]:
    """Build deterministic domain, skill, and combined profile texts."""
    dom = " | ".join(
        dict.fromkeys(
            g["title"]
            for g in grants
            if g.get("title")
        )
    )

    skills = " ".join(
        dict.fromkeys(
            g["terms"]
            for g in grants
            if g.get("terms")
        )
    )[:4000]

    return (
        dom.strip(),
        skills.strip(),
        f"{dom} {skills}".strip(),
    )


def prior_ids(
    hist: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    core_num: str,
) -> set[str]:
    """Return historical co-PI IDs before the project cutoff."""
    return {
        pid
        for grant in profile_at(
            hist,
            uid,
            cutoff_fy,
            core_num,
        )
        for pid in grant.get("pi_ids", [])
        if pid != uid
    }


def bm25_scores(
    q_toks: list[str],
    docs: list[list[str]],
) -> np.ndarray:
    """Reference BM25 implementation."""
    n = len(docs)

    if not q_toks or n == 0:
        return np.zeros(n, dtype=np.float64)

    tfs = [Counter(doc) for doc in docs]

    # Document frequency counts documents, not term occurrences.
    df = Counter(
        word
        for tf in tfs
        for word in tf
    )

    avgdl = float(
        np.mean([len(doc) for doc in docs])
    ) or 1.0

    scores = np.zeros(n, dtype=np.float64)

    for pos, tf in enumerate(tfs):
        dl = len(docs[pos])
        score = 0.0

        for word in q_toks:
            if word not in tf:
                continue

            idf = math.log(
                1.0
                + (n - df[word] + 0.5)
                / (df[word] + 0.5)
            )

            score += (
                idf
                * (tf[word] * 2.5)
                / (
                    tf[word]
                    + 1.5 * (
                        0.25
                        + 0.75 * dl / avgdl
                    )
                )
            )

        scores[pos] = score

    return scores


def mrr_from_scores(
    scores: np.ndarray,
    candidate_indices: list[int],
    targets: set[int],
) -> float:
    """Calculate tie-aware MRR."""
    target_positions = [
        pos
        for pos, candidate_idx in enumerate(candidate_indices)
        if candidate_idx in targets
    ]

    if not target_positions:
        return 0.0

    return float(
        tie_aware_mrr(scores, target_positions)[0]
    )


def cluster_boot_diff_null(
    vec: np.ndarray,
    mask: np.ndarray,
    anchor_ids: list[str],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float, float]:
    """
    Estimate the difference in group means using anchor-clustered
    bootstrap confidence intervals and a centered bootstrap null.

    The estimand is:
        mean(vec | mask) - mean(vec | not mask)
    """
    vec = np.asarray(vec, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)

    if vec.ndim != 1 or mask.ndim != 1:
        raise ValueError("vec and mask must be one-dimensional")

    if len(vec) != len(mask) or len(vec) != len(anchor_ids):
        raise ValueError(
            "vec, mask, and anchor_ids must have equal lengths"
        )

    if len(vec) == 0:
        raise ValueError("Cannot bootstrap an empty dataset")

    if not np.all(np.isfinite(vec)):
        raise ValueError("vec contains non-finite values")

    if not mask.any() or mask.all():
        raise ValueError(
            "Both groups must contain at least one observation"
        )

    clusters_by_anchor = defaultdict(list)

    for i, anchor in enumerate(anchor_ids):
        clusters_by_anchor[anchor].append(i)

    cluster_keys = list(clusters_by_anchor)

    if len(cluster_keys) < 2:
        raise ValueError(
            "At least two distinct anchors are required"
        )

    clusters = [
        np.asarray(clusters_by_anchor[key], dtype=np.int64)
        for key in cluster_keys
    ]

    mean_1 = float(vec[mask].mean())
    mean_0 = float(vec[~mask].mean())
    observed = mean_1 - mean_0

    vec_null = vec.copy()
    vec_null[mask] -= mean_1
    vec_null[~mask] -= mean_0

    rng = np.random.default_rng(seed)

    boots = []
    boots_null = []

    n_clusters = len(clusters)

    for _ in range(n_boot):
        sampled_clusters = rng.integers(
            0,
            n_clusters,
            size=n_clusters,
        )

        sampled_indices = np.concatenate(
            [clusters[i] for i in sampled_clusters]
        )

        sampled_mask = mask[sampled_indices]

        if not sampled_mask.any() or sampled_mask.all():
            continue

        sampled_values = vec[sampled_indices]
        sampled_null = vec_null[sampled_indices]

        boots.append(
            float(
                sampled_values[sampled_mask].mean()
                - sampled_values[~sampled_mask].mean()
            )
        )

        boots_null.append(
            float(
                sampled_null[sampled_mask].mean()
                - sampled_null[~sampled_mask].mean()
            )
        )

    if len(boots) < 100:
        raise RuntimeError(
            "Too few valid bootstrap replicates: "
            f"{len(boots)} out of {n_boot}"
        )

    lo, hi = np.percentile(
        np.asarray(boots),
        [2.5, 97.5],
    )

    null_values = np.asarray(boots_null)

    p_value = (
        1.0
        + np.sum(np.abs(null_values) >= abs(observed))
    ) / (
        1.0 + len(null_values)
    )

    return (
        observed,
        float(lo),
        float(hi),
        float(p_value),
    )


def _ingest_shared_removal_cache(
    npz_path: Path,
    json_path: Path,
    target_dict: dict[str, np.ndarray],
    label: str,
) -> int:
    if not npz_path.exists() or not json_path.exists():
        return 0
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    texts = meta.get("texts", [])
    with np.load(npz_path, allow_pickle=False) as z:
        embs = np.asarray(z["embeddings"], dtype=np.float32)
    added = 0
    for text, vec in zip(texts, embs):
        if text not in target_dict:
            target_dict[text] = vec
            added += 1
    print(f"[cache] Reused {added:,} vectors from {npz_path.name} ({label})")
    return added


def _ingest_primary_cache(
    minilm_dict: dict[str, np.ndarray],
    bge_dict: dict[str, np.ndarray],
) -> None:
    if not PRIMARY_CACHE_PATH.exists() or not PRIMARY_TEXTS_PATH.exists():
        return
    lookup = json.loads(PRIMARY_TEXTS_PATH.read_text(encoding="utf-8"))
    q_texts = lookup.get("query_texts", [])
    p_texts = lookup.get("unique_profile_texts", [])
    with np.load(PRIMARY_CACHE_PATH, allow_pickle=False) as z:
        if "minilm_queries" in z.files and len(q_texts) == len(z["minilm_queries"]):
            for t, v in zip(q_texts, np.asarray(z["minilm_queries"], dtype=np.float32)):
                minilm_dict.setdefault(t, v)
        if "minilm_profiles" in z.files and len(p_texts) == len(z["minilm_profiles"]):
            for t, v in zip(p_texts, np.asarray(z["minilm_profiles"], dtype=np.float32)):
                minilm_dict.setdefault(t, v)
        if "bge_queries" in z.files and len(q_texts) == len(z["bge_queries"]):
            for t, v in zip(q_texts, np.asarray(z["bge_queries"], dtype=np.float32)):
                bge_dict.setdefault(t, v)
        if "bge_profiles" in z.files and len(p_texts) == len(z["bge_profiles"]):
            for t, v in zip(p_texts, np.asarray(z["bge_profiles"], dtype=np.float32)):
                bge_dict.setdefault(t, v)
    print(f"[cache] Checked primary cache {PRIMARY_CACHE_PATH.name}")


def _encode_missing(
    missing_texts: list[str],
    model_name: str,
    label: str,
) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    print(f"[encode] Encoding {len(missing_texts):,} missing texts with {label} ({model_name})...")
    encoder = SentenceTransformer(model_name)
    embs = encoder.encode(
        missing_texts,
        batch_size=256,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    del encoder
    return np.asarray(embs, dtype=np.float32)


def load_or_merge_embedding_caches(
    expected_texts: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """
    Merge vectors from all existing v3 caches and encode only any
    strings not already cached.
    """
    minilm_map: dict[str, np.ndarray] = {}
    bge_map: dict[str, np.ndarray] = {}

    _ingest_shared_removal_cache(
        SHARED_MINILM_NPZ, SHARED_MINILM_JSON, minilm_map, "MiniLM"
    )
    _ingest_shared_removal_cache(
        SHARED_BGE_NPZ, SHARED_BGE_JSON, bge_map, "BGE"
    )
    _ingest_primary_cache(minilm_map, bge_map)

    missing_m = [t for t in expected_texts if t not in minilm_map]
    if missing_m:
        new_m = _encode_missing(missing_m, MINILM_MODEL, "MiniLM")
        for t, v in zip(missing_m, new_m):
            minilm_map[t] = v
    else:
        print("[cache] All MiniLM texts satisfied by existing caches.")

    missing_b = [t for t in expected_texts if t not in bge_map]
    if missing_b:
        new_b = _encode_missing(missing_b, BGE_MODEL, "BGE")
        for t, v in zip(missing_b, new_b):
            bge_map[t] = v
    else:
        print("[cache] All BGE texts satisfied by existing caches.")

    mat_m = np.vstack([minilm_map[t] for t in expected_texts]).astype(np.float32)
    mat_b = np.vstack([bge_map[t] for t in expected_texts]).astype(np.float32)

    for name, matrix in [("MiniLM", mat_m), ("BGE", mat_b)]:
        if matrix.ndim != 2 or matrix.shape[0] != len(expected_texts):
            raise ValueError(f"{name} matrix shape mismatch: {matrix.shape}")
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} matrix contains non-finite values")
        norms = np.linalg.norm(matrix, axis=1)
        if not np.allclose(norms, 1.0, rtol=0.0, atol=2e-3):
            raise ValueError(
                f"{name} embeddings are not L2-normalized. "
                f"Range: [{norms.min():.6f}, {norms.max():.6f}]"
            )

    text_to_index = {text: i for i, text in enumerate(expected_texts)}
    return mat_m, mat_b, text_to_index


def main():
    projects_path = DATA / "nih_v3_projects.jsonl"
    history_path = DATA / "nih_v3_pi_history.jsonl"

    raw_projects = load_jsonl(projects_path)
    raw_history_records = load_jsonl(history_path)

    # ---------------------------------------------------------
    # 1. Load investigator histories and validate IDs.
    # ---------------------------------------------------------
    hist = {}
    for record in raw_history_records:
        uid = record["user_id"]
        if uid in hist:
            raise ValueError(f"Duplicate investigator history record: {uid}")
        hist[uid] = record["history"]

    uids = sorted(hist)
    u2i = {uid: i for i, uid in enumerate(uids)}

    # ---------------------------------------------------------
    # 2. Construct the temporally valid evaluation set.
    # ---------------------------------------------------------
    eval_projects = []

    for project in raw_projects:
        core = project["core_project_num"]
        anchor = project["anchor_user_id"]
        targets = project["collaborator_user_ids"]
        pi_ids = project["pi_ids"]

        if anchor not in hist or not targets:
            continue

        if len(targets) != len(set(targets)):
            raise ValueError(f"Project {core!r} has duplicate collaborator IDs")

        if any(target not in hist for target in targets):
            continue

        if any(uid not in hist for uid in pi_ids):
            continue

        if not set(targets).issubset(set(pi_ids)):
            raise ValueError(
                f"Project {core!r}: collaborator IDs are not all included in pi_ids."
            )

        representative_fy = int(
            project.get("representative_fiscal_year", project["fiscal_year"])
        )

        project_fys = [
            int(grant["fiscal_year"])
            for uid in pi_ids
            for grant in hist.get(uid, [])
            if grant["core_project_num"] == core
        ]

        if not project_fys:
            raise ValueError(
                f"Project {core!r} has no matching grant-history record."
            )

        cutoff_fy = min([representative_fy] + project_fys)

        if not profile_at(hist, anchor, cutoff_fy, core):
            continue

        if not all(profile_at(hist, target, cutoff_fy, core) for target in targets):
            continue

        eval_projects.append({**project, "cutoff_fy": cutoff_fy})

    n = len(eval_projects)
    print("Evaluation projects:", n)
    print("Investigators in history:", len(uids))

    if n == 0:
        raise RuntimeError("No eligible evaluation projects found")

    # ---------------------------------------------------------
    # 3. Prepare query and project metadata.
    # ---------------------------------------------------------
    anchors = [project["anchor_user_id"] for project in eval_projects]
    q_texts = [
        (project.get("title", "") + " " + project.get("sanitized_desc", "")).strip()
        for project in eval_projects
    ]
    cutoffs = sorted({project["cutoff_fy"] for project in eval_projects})

    # ---------------------------------------------------------
    # 4. Build exact embedding-cache text inventory.
    # ---------------------------------------------------------
    base_dom = {}
    base_sk = {}
    base_full = {}
    all_texts = set(q_texts)

    for cutoff_fy in cutoffs:
        for uid in uids:
            grants = [
                grant
                for grant in hist[uid]
                if int(grant["fiscal_year"]) < cutoff_fy
            ]
            dom, skills, full = build_dom_skills(grants)
            base_dom[(uid, cutoff_fy)] = dom
            base_sk[(uid, cutoff_fy)] = skills
            base_full[(uid, cutoff_fy)] = full
            all_texts.update((dom, skills, full))

    project_shared_by_target = []
    project_shared_union = []

    for project in eval_projects:
        cutoff_fy = project["cutoff_fy"]
        core = project["core_project_num"]
        anchor = project["anchor_user_id"]

        anchor_profile = profile_at(hist, anchor, cutoff_fy, core)
        anchor_cores = {g["core_project_num"] for g in anchor_profile}

        shared_by_target = {}
        for target in project["collaborator_user_ids"]:
            target_profile = profile_at(hist, target, cutoff_fy, core)
            target_cores = {g["core_project_num"] for g in target_profile}
            target_shared = anchor_cores & target_cores
            if target_shared:
                shared_by_target[target] = target_shared

        shared_union = (
            set().union(*shared_by_target.values())
            if shared_by_target
            else set()
        )

        project_shared_by_target.append(shared_by_target)
        project_shared_union.append(shared_union)

        all_texts.update(build_dom_skills(anchor_profile))
        if shared_union:
            all_texts.update(
                build_dom_skills(
                    profile_at(hist, anchor, cutoff_fy, core, exclude_cores=shared_union)
                )
            )

        for target in project["collaborator_user_ids"]:
            all_texts.update(
                build_dom_skills(profile_at(hist, target, cutoff_fy, core))
            )
            target_shared = shared_by_target.get(target, set())
            if target_shared:
                all_texts.update(
                    build_dom_skills(
                        profile_at(hist, target, cutoff_fy, core, exclude_cores=target_shared)
                    )
                )

        for uid in project["pi_ids"]:
            if uid in project["collaborator_user_ids"]:
                continue
            all_texts.update(
                build_dom_skills(profile_at(hist, uid, cutoff_fy, core))
            )

    text_list = sorted(all_texts)
    print("Unique embedding texts required:", len(text_list))

    # ---------------------------------------------------------
    # 5. Merge existing caches (encode only missing texts).
    # ---------------------------------------------------------
    mat_m, mat_b, text_to_index = load_or_merge_embedding_caches(text_list)

    def vec(matrix: np.ndarray, text: str) -> np.ndarray:
        return matrix[text_to_index[text]]

    # ---------------------------------------------------------
    # 6. Allocate evaluation results.
    # ---------------------------------------------------------
    prior_flag = np.zeros(n, dtype=bool)
    prior_copi_counts = np.zeros(n, dtype=np.int64)

    metric_names = ["bm25", "const_MiniLM", "const_BGE", "qd_MiniLM"]
    orig = {name: np.zeros(n, dtype=np.float64) for name in metric_names}
    no_shared = {name: np.zeros(n, dtype=np.float64) for name in metric_names}

    weights = [(0.0, 1.0), (0.2, 0.8), (0.5, 0.5), (0.8, 0.2), (1.0, 0.0)]
    sweep_m = {w: np.zeros(n, dtype=np.float64) for w in weights}
    sweep_b = {w: np.zeros(n, dtype=np.float64) for w in weights}

    # ---------------------------------------------------------
    # 7. Evaluate original and shared-core-removed profiles.
    # ---------------------------------------------------------
    for project_idx, project in enumerate(eval_projects):
        cutoff_fy = project["cutoff_fy"]
        core = project["core_project_num"]
        anchor = project["anchor_user_id"]

        anchor_idx = u2i[anchor]
        targets = {u2i[t] for t in project["collaborator_user_ids"]}
        own_ids = set(project["pi_ids"])

        candidate_indices = [
            i
            for i, uid in enumerate(uids)
            if i != anchor_idx
            and any(
                int(grant["fiscal_year"]) < cutoff_fy
                and grant["core_project_num"] != core
                for grant in hist[uid]
            )
        ]

        if not targets.issubset(set(candidate_indices)):
            raise AssertionError(
                f"Project {core!r}: target missing from candidate pool"
            )

        pids = prior_ids(hist, anchor, cutoff_fy, core)
        prior_flag[project_idx] = any(
            t in pids for t in project["collaborator_user_ids"]
        )
        prior_copi_counts[project_idx] = sum(
            1 for ci in candidate_indices if uids[ci] in pids
        )

        anchor_profile = profile_at(hist, anchor, cutoff_fy, core)
        shared_by_target = project_shared_by_target[project_idx]
        shared_union = project_shared_union[project_idx]

        docs_original = []
        dom_original, skills_original, full_original = [], [], []
        dom_removed, skills_removed, full_removed = [], [], []

        for ci in candidate_indices:
            uid = uids[ci]
            if uid in own_ids:
                dom_o, skills_o, full_o = build_dom_skills(
                    profile_at(hist, uid, cutoff_fy, core)
                )
                target_shared = shared_by_target.get(uid, set())
                if target_shared:
                    dom_n, skills_n, full_n = build_dom_skills(
                        profile_at(hist, uid, cutoff_fy, core, exclude_cores=target_shared)
                    )
                else:
                    dom_n, skills_n, full_n = dom_o, skills_o, full_o
            else:
                dom_o = base_dom[(uid, cutoff_fy)]
                skills_o = base_sk[(uid, cutoff_fy)]
                full_o = base_full[(uid, cutoff_fy)]
                dom_n, skills_n, full_n = dom_o, skills_o, full_o

            docs_original.append(tok(full_o))
            dom_original.append(dom_o)
            skills_original.append(skills_o)
            full_original.append(full_o)
            dom_removed.append(dom_n)
            skills_removed.append(skills_n)
            full_removed.append(full_n)

        query_tokens = tok(q_texts[project_idx])

        orig["bm25"][project_idx] = mrr_from_scores(
            bm25_scores(query_tokens, docs_original), candidate_indices, targets
        )
        no_shared["bm25"][project_idx] = mrr_from_scores(
            bm25_scores(query_tokens, [tok(t) for t in full_removed]),
            candidate_indices,
            targets,
        )

        anchor_dom_original = build_dom_skills(anchor_profile)[0]
        if shared_union:
            anchor_dom_removed = build_dom_skills(
                profile_at(hist, anchor, cutoff_fy, core, exclude_cores=shared_union)
            )[0]
        else:
            anchor_dom_removed = anchor_dom_original

        # MiniLM
        qv_m = vec(mat_m, q_texts[project_idx])
        av_m_o = vec(mat_m, anchor_dom_original)
        av_m_n = vec(mat_m, anchor_dom_removed)

        dm_o = np.sqrt(bcos(np.asarray([vec(mat_m, t) for t in dom_original]), av_m_o))
        sm_o = bcos(np.asarray([vec(mat_m, t) for t in skills_original]), qv_m)
        dm_n = np.sqrt(bcos(np.asarray([vec(mat_m, t) for t in dom_removed]), av_m_n))
        sm_n = bcos(np.asarray([vec(mat_m, t) for t in skills_removed]), qv_m)

        orig["const_MiniLM"][project_idx] = mrr_from_scores(
            0.80 * dm_o + 0.20 * sm_o, candidate_indices, targets
        )
        no_shared["const_MiniLM"][project_idx] = mrr_from_scores(
            0.80 * dm_n + 0.20 * sm_n, candidate_indices, targets
        )

        orig["qd_MiniLM"][project_idx] = mrr_from_scores(
            bcos(np.asarray([vec(mat_m, t) for t in full_original]), qv_m),
            candidate_indices,
            targets,
        )
        no_shared["qd_MiniLM"][project_idx] = mrr_from_scores(
            bcos(np.asarray([vec(mat_m, t) for t in full_removed]), qv_m),
            candidate_indices,
            targets,
        )

        # BGE
        qv_b = vec(mat_b, q_texts[project_idx])
        av_b_o = vec(mat_b, anchor_dom_original)
        av_b_n = vec(mat_b, anchor_dom_removed)

        db_o = np.sqrt(bcos(np.asarray([vec(mat_b, t) for t in dom_original]), av_b_o))
        sb_o = bcos(np.asarray([vec(mat_b, t) for t in skills_original]), qv_b)
        db_n = np.sqrt(bcos(np.asarray([vec(mat_b, t) for t in dom_removed]), av_b_n))
        sb_n = bcos(np.asarray([vec(mat_b, t) for t in skills_removed]), qv_b)

        orig["const_BGE"][project_idx] = mrr_from_scores(
            0.80 * db_o + 0.20 * sb_o, candidate_indices, targets
        )
        no_shared["const_BGE"][project_idx] = mrr_from_scores(
            0.80 * db_n + 0.20 * sb_n, candidate_indices, targets
        )

        for w in weights:
            dw, tw = w
            sweep_m[w][project_idx] = mrr_from_scores(
                dw * dm_o + tw * sm_o, candidate_indices, targets
            )
            sweep_b[w][project_idx] = mrr_from_scores(
                dw * db_o + tw * sb_o, candidate_indices, targets
            )

        if (project_idx + 1) % 25 == 0:
            print(f"Processed {project_idx + 1}/{n} projects", flush=True)

    # ---------------------------------------------------------
    # 8. Paired interaction-change analysis.
    # ---------------------------------------------------------
    print("\n=== 1. PAIRED INTERACTION-CHANGE CIs ===")
    print(
        "(Original - No-shared) change in "
        "[Prior - No-prior difference on (BM25 - Dense)]"
    )

    for name in ["const_MiniLM", "const_BGE", "qd_MiniLM"]:
        delta_vec = (
            (orig["bm25"] - orig[name])
            - (no_shared["bm25"] - no_shared[name])
        )
        obs, lo, hi, p_value = cluster_boot_diff_null(
            delta_vec, prior_flag, anchors
        )
        print(
            f"  BM25 - {name:<12}: "
            f"{obs:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | p={p_value:.4f}"
        )

    # ---------------------------------------------------------
    # 9. Eligible prior co-PI count per anchor.
    # ---------------------------------------------------------
    print("\n=== 2. ELIGIBLE PRIOR CO-PI COUNT PER ANCHOR (IN CANDIDATE POOL) ===")
    for label, subset in [
        ("All", prior_copi_counts),
        ("Prior-Tie", prior_copi_counts[prior_flag]),
        ("No-Prior", prior_copi_counts[~prior_flag]),
    ]:
        if len(subset) == 0:
            print(f"  {label:<12}: no observations")
            continue
        q25, q50, q75 = np.percentile(subset, [25, 50, 75])
        print(
            f"  {label:<12}: n={len(subset)}, mean={subset.mean():.2f}, "
            f"median={q50:.1f}, IQR=[{q25:.1f}, {q75:.1f}], max={subset.max()}"
        )

    # ---------------------------------------------------------
    # 10. Weight sweep.
    # ---------------------------------------------------------
    print(
        "\n=== 3. WEIGHT SWEEP "
        "(w_dom * sqrt(d_sim) + w_task * s_sim, ORIGINAL PROFILES) ==="
    )
    print("  Weights (dom,task) | MiniLM (Agg / P / NP)   | BGE (Agg / P / NP)")
    for w in weights:
        mini, bge = sweep_m[w], sweep_b[w]
        print(
            f"  ({w[0]:.1f}, {w[1]:.1f})         | "
            f"{mini.mean():.4f} / {mini[prior_flag].mean():.4f} / {mini[~prior_flag].mean():.4f} | "
            f"{bge.mean():.4f} / {bge[prior_flag].mean():.4f} / {bge[~prior_flag].mean():.4f}"
        )

    # ---------------------------------------------------------
    # 11. Basic experiment accounting.
    # ---------------------------------------------------------
    print("\n=== 4. EXPERIMENT VALIDATION ===")
    print("  Evaluation projects:", n)
    print("  Prior-tie projects:", int(prior_flag.sum()))
    print("  No-prior-tie projects:", int((~prior_flag).sum()))
    print("  Unique anchors:", len(set(anchors)))
    print("  Unique embedding texts:", len(text_list))
    print("  MiniLM embedding dimension:", mat_m.shape[1])
    print("  BGE embedding dimension:", mat_b.shape[1])
    print("  Bootstrap replicates:", N_BOOT)
    print("  Bootstrap seed:", BOOT_SEED)
    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()