import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from bench.eval_utils import tie_aware_mrr


DATA = Path("bench/data")
N_BOOT = 10_000
BOOT_SEED = 42

BM25_K1 = 1.5
BM25_B = 0.75

MODELS = [
    ("all-MiniLM-L6-v2", "const_MiniLM", "minilm"),
    ("BAAI/bge-small-en-v1.5", "const_BGE", "bge"),
]

STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was",
    "were", "into", "over", "under", "using", "based", "study", "project",
    "summary", "grant", "nih", "research", "aim", "aims", "specific",
    "data", "analysis", "of", "in", "to", "a", "an", "on", "by", "as",
    "at", "is", "be", "or",
}


def tok(s):
    return [
        w for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    ]


def bcos(mat, vec):
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def build_dom_skills(grants):
    dom = " | ".join(
        dict.fromkeys(g["title"] for g in grants if g.get("title"))
    )
    skills = " ".join(
        dict.fromkeys(g["terms"] for g in grants if g.get("terms"))
    )[:4000]

    return dom.strip(), skills.strip(), f"{dom} {skills}".strip()


def profile_at(history, user_id, cutoff_fy, current_core, exclude=None):
    exclude = exclude or set()

    return [
        grant
        for grant in history.get(user_id, [])
        if int(grant["fiscal_year"]) < cutoff_fy
        and grant["core_project_num"] != current_core
        and grant["core_project_num"] not in exclude
    ]


def prior_ids(history, user_id, cutoff_fy, current_core):
    return {
        pi_id
        for grant in profile_at(
            history, user_id, cutoff_fy, current_core
        )
        for pi_id in grant.get("pi_ids", [])
        if pi_id != user_id
    }


def candidate_indices(history, uids, anchor_id, cutoff_fy, current_core):
    result = []

    for i, user_id in enumerate(uids):
        if user_id == anchor_id:
            continue

        has_prior_history = any(
            int(grant["fiscal_year"]) < cutoff_fy
            and grant["core_project_num"] != current_core
            for grant in history.get(user_id, [])
        )

        if has_prior_history:
            result.append(i)

    return result


def expected_rr_uniform(n_pool, n_rel):
    """
    Expected reciprocal rank of the first relevant item when n_rel
    relevant items are uniformly distributed among n_pool positions.
    """
    if n_rel <= 0:
        return 0.0

    if n_pool <= 0 or n_rel > n_pool:
        raise ValueError(
            f"Invalid uniform oracle dimensions: "
            f"n_pool={n_pool}, n_rel={n_rel}"
        )

    log_denom = (
        math.lgamma(n_pool + 1)
        - math.lgamma(n_rel + 1)
        - math.lgamma(n_pool - n_rel + 1)
    )

    total = 0.0

    for rank in range(1, n_pool - n_rel + 2):
        log_num = (
            math.lgamma(n_pool - rank + 1)
            - math.lgamma(n_rel)
            - math.lgamma(n_pool - rank - n_rel + 2)
        )

        probability = math.exp(log_num - log_denom)
        total += probability / rank

    return total


def expected_rr_shifted(n_pool, n_rel, offset):
    """
    Expected reciprocal rank when the relevant items are uniformly
    distributed over a remaining block whose first position is
    offset + 1 in the complete ranking.
    """
    if n_rel <= 0:
        return 0.0

    if n_pool <= 0 or n_rel > n_pool:
        raise ValueError(
            f"Invalid shifted oracle dimensions: "
            f"n_pool={n_pool}, n_rel={n_rel}"
        )

    if offset < 0:
        raise ValueError("Rank offset cannot be negative.")

    log_denom = (
        math.lgamma(n_pool + 1)
        - math.lgamma(n_rel + 1)
        - math.lgamma(n_pool - n_rel + 1)
    )

    total = 0.0

    for rank in range(1, n_pool - n_rel + 2):
        log_num = (
            math.lgamma(n_pool - rank + 1)
            - math.lgamma(n_rel)
            - math.lgamma(n_pool - rank - n_rel + 2)
        )

        probability = math.exp(log_num - log_denom)
        total += probability / (offset + rank)

    return total


def mrr(scores, candidate_indices_list, target_indices):
    """
    Tie-aware MRR.

    tie_aware_mrr expects the positions of relevant candidates in the
    score array, not the original user indices.
    """
    target_positions = [
        pos
        for pos, candidate_index in enumerate(candidate_indices_list)
        if candidate_index in target_indices
    ]

    if not target_positions:
        raise ValueError("No relevant target is present in the candidate pool.")

    return float(tie_aware_mrr(scores, target_positions)[0])


def cluster_ci(values, anchors, rng, n_boot=N_BOOT):
    values = np.asarray(values, dtype=float)
    anchors = list(anchors)

    if len(values) != len(anchors):
        raise ValueError("Values and anchor arrays have different lengths.")

    if len(values) == 0:
        raise ValueError("Cannot bootstrap an empty sample.")

    by_anchor = {}

    for value, anchor in zip(values, anchors):
        by_anchor.setdefault(anchor, []).append(float(value))

    clusters = [
        np.asarray(cluster_values, dtype=float)
        for cluster_values in by_anchor.values()
    ]

    if len(clusters) < 2:
        raise ValueError(
            f"Need at least two distinct anchor clusters; got {len(clusters)}."
        )

    boot = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        sampled = rng.integers(0, len(clusters), len(clusters))
        sampled_values = np.concatenate([clusters[i] for i in sampled])
        boot[b] = sampled_values.mean()

    return (
        float(values.mean()),
        tuple(np.percentile(boot, [2.5, 97.5]).round(4)),
    )


def load_jsonl(path):
    rows = []

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

    return rows


def load_data():
    projects = load_jsonl(DATA / "nih_v3_projects.jsonl")
    history_rows = load_jsonl(DATA / "nih_v3_pi_history.jsonl")

    history = {}

    for row in history_rows:
        user_id = row["user_id"]

        if user_id in history:
            raise ValueError(
                f"Duplicate history record for user_id={user_id!r}"
            )

        history[user_id] = row["history"]

    uids = sorted(history)
    user_to_index = {user_id: i for i, user_id in enumerate(uids)}

    return projects, history, uids, user_to_index


def prepare_evaluation_projects(projects, history):
    evaluation_projects = []

    for project in projects:
        core = project["core_project_num"]
        representative_fy = int(
            project.get("representative_fiscal_year", project["fiscal_year"])
        )

        matching_fys = [
            int(grant["fiscal_year"])
            for user_id in project["pi_ids"]
            for grant in history.get(user_id, [])
            if grant["core_project_num"] == core
        ]

        if not matching_fys:
            raise ValueError(
                f"No matching history record found for project {core!r}."
            )

        cutoff_fy = min([representative_fy] + matching_fys)

        anchor_id = project["anchor_user_id"]
        target_ids = project["collaborator_user_ids"]

        if anchor_id not in history:
            raise ValueError(
                f"Anchor {anchor_id!r} has no history record."
            )

        missing_targets = [
            target_id for target_id in target_ids
            if target_id not in history
        ]

        if missing_targets:
            raise ValueError(
                f"Project {core!r} has targets missing history: "
                f"{missing_targets}"
            )

        if not profile_at(history, anchor_id, cutoff_fy, core):
            continue

        if not all(
            profile_at(history, target_id, cutoff_fy, core)
            for target_id in target_ids
        ):
            continue

        evaluation_projects.append({
            **project,
            "cutoff_fy": cutoff_fy,
        })

    if not evaluation_projects:
        raise ValueError("No eligible evaluation projects were found.")

    return evaluation_projects


def validate_targets_in_pool(project, candidate_idx, user_to_index):
    target_indices = {
        user_to_index[target_id]
        for target_id in project["collaborator_user_ids"]
    }

    missing = target_indices - set(candidate_idx)

    if missing:
        missing_ids = [
            user_id
            for user_id, index in user_to_index.items()
            if index in missing
        ]

        raise ValueError(
            f"Project {project['core_project_num']!r}: "
            f"targets missing from candidate pool: {missing_ids}"
        )

    return target_indices


def bm25_scores(query_tokens, docs, term_frequencies, document_frequency,
                average_doc_length):
    n_docs = len(docs)
    scores = np.zeros(n_docs, dtype=float)

    if n_docs == 0:
        raise ValueError("BM25 candidate document collection is empty.")

    k1 = BM25_K1
    b = BM25_B

    for position, tf in enumerate(term_frequencies):
        doc_length = len(docs[position])
        score = 0.0

        for word in query_tokens:
            if word not in tf:
                continue

            df = document_frequency[word]

            idf = math.log(
                1.0 + (n_docs - df + 0.5) / (df + 0.5)
            )

            denominator = (
                tf[word]
                + k1 * (
                    1.0 - b
                    + b * doc_length / average_doc_length
                )
            )

            score += (
                idf
                * tf[word]
                * (k1 + 1.0)
                / denominator
            )

        scores[position] = score

    return scores


def get_project_shared_sets(project, history):
    """
    Returns:
      anchor_cores: all historical anchor grant cores
      shared_by_target: target_id -> cores shared with the anchor
      anchor_shared_union: union of shared cores across true targets

    The target-specific sets are used when removing grants from each
    target profile. The union is used when removing grants from the
    single anchor representation for this project-level ranking.
    """
    cutoff_fy = project["cutoff_fy"]
    core = project["core_project_num"]
    anchor_id = project["anchor_user_id"]

    anchor_profile = profile_at(history, anchor_id, cutoff_fy, core)

    anchor_cores = {
        grant["core_project_num"]
        for grant in anchor_profile
    }

    shared_by_target = {}

    for target_id in project["collaborator_user_ids"]:
        target_profile = profile_at(history, target_id, cutoff_fy, core)

        target_cores = {
            grant["core_project_num"]
            for grant in target_profile
        }

        shared_by_target[target_id] = anchor_cores & target_cores

    anchor_shared_union = set().union(*shared_by_target.values())

    return anchor_cores, shared_by_target, anchor_shared_union


def cache_paths(model_key):
    base = DATA / f"v3_shared_removal_{model_key}"

    return (
        base.with_suffix(".npz"),
        base.with_name(base.name + "_texts.json"),
    )


def collect_dense_text_inventory(
    evaluation_projects,
    history,
    uids,
):
    """
    Collects every exact text required by the original and no-shared
    dense evaluations. The same inventory is used for both encoders.
    """
    texts = set()

    for project in evaluation_projects:
        cutoff_fy = project["cutoff_fy"]
        core = project["core_project_num"]
        anchor_id = project["anchor_user_id"]

        query_text = (
            project.get("title", "")
            + " "
            + project.get("sanitized_desc", "")
        ).strip()

        texts.add(query_text)

        anchor_profile = profile_at(
            history, anchor_id, cutoff_fy, core
        )

        anchor_dom = build_dom_skills(anchor_profile)[0]
        texts.add(anchor_dom)

        _, shared_by_target, anchor_shared_union = get_project_shared_sets(
            project, history
        )

        anchor_ns_profile = profile_at(
            history,
            anchor_id,
            cutoff_fy,
            core,
            exclude=anchor_shared_union,
        )

        texts.add(build_dom_skills(anchor_ns_profile)[0])

        own_ids = set(project["pi_ids"])

        for user_id in uids:
            base_profile = [
                grant
                for grant in history.get(user_id, [])
                if int(grant["fiscal_year"]) < cutoff_fy
            ]

            base_dom, base_skills, _ = build_dom_skills(base_profile)
            texts.add(base_dom)
            texts.add(base_skills)

        for user_id in own_ids:
            original_profile = profile_at(
                history, user_id, cutoff_fy, core
            )

            original_dom, original_skills, _ = build_dom_skills(
                original_profile
            )

            texts.add(original_dom)
            texts.add(original_skills)

        for target_id, shared_cores in shared_by_target.items():
            if not shared_cores:
                continue

            no_shared_profile = profile_at(
                history,
                target_id,
                cutoff_fy,
                core,
                exclude=shared_cores,
            )

            no_shared_dom, no_shared_skills, _ = build_dom_skills(
                no_shared_profile
            )

            texts.add(no_shared_dom)
            texts.add(no_shared_skills)

    return sorted(texts)


def build_dense_caches(evaluation_projects, history, uids):
    """
    Cache-building stage only. SentenceTransformer is loaded here,
    never during evaluation.
    """
    from sentence_transformers import SentenceTransformer

    text_inventory = collect_dense_text_inventory(
        evaluation_projects, history, uids
    )

    print(f"Unique text inventory: {len(text_inventory):,}")

    for model_name, label, model_key in MODELS:
        print(f"\nBuilding cache for {label}: {model_name}")

        encoder = SentenceTransformer(model_name)

        embeddings = encoder.encode(
            text_inventory,
            batch_size=256,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError(
                f"{label}: expected a 2D embedding matrix, "
                f"got shape {embeddings.shape}"
            )

        if embeddings.shape[0] != len(text_inventory):
            raise ValueError(
                f"{label}: embedding count does not match text inventory."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(f"{label}: cache contains non-finite values.")

        norms = np.linalg.norm(embeddings, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError(
                f"{label}: embeddings are not L2-normalized."
            )

        npz_path, json_path = cache_paths(model_key)

        np.savez_compressed(
            npz_path,
            embeddings=embeddings,
        )

        metadata = {
            "model_name": model_name,
            "model_label": label,
            "embedding_dimension": int(embeddings.shape[1]),
            "texts": text_inventory,
        }

        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, ensure_ascii=False)

        print(f"Saved: {npz_path}")
        print(f"Saved: {json_path}")
        print(f"Embedding shape: {embeddings.shape}")

        del encoder
        del embeddings


def load_dense_cache(model_key, expected_texts, expected_model):
    npz_path, json_path = cache_paths(model_key)

    if not npz_path.exists() or not json_path.exists():
        raise FileNotFoundError(
            f"Missing dense cache for {model_key}. "
            f"Run this script with --build-cache first."
        )

    with json_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)

    if metadata.get("model_name") != expected_model:
        raise ValueError(
            f"{model_key}: model mismatch. "
            f"Expected {expected_model!r}, "
            f"found {metadata.get('model_name')!r}."
        )

    cached_texts = metadata.get("texts")

    if not isinstance(cached_texts, list):
        raise ValueError(f"{model_key}: invalid text inventory in metadata.")

    if len(cached_texts) != len(set(cached_texts)):
        raise ValueError(f"{model_key}: duplicate texts in cache metadata.")

    if cached_texts != expected_texts:
        missing = set(expected_texts) - set(cached_texts)
        extra = set(cached_texts) - set(expected_texts)

        raise ValueError(
            f"{model_key}: exact text inventory mismatch. "
            f"Missing={len(missing)}, extra={len(extra)}."
        )

    with np.load(npz_path) as data:
        if "embeddings" not in data:
            raise ValueError(f"{model_key}: missing 'embeddings' array.")

        embeddings = np.asarray(data["embeddings"], dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError(
            f"{model_key}: expected 2D embeddings, got {embeddings.shape}."
        )

    if embeddings.shape[0] != len(cached_texts):
        raise ValueError(
            f"{model_key}: embedding count does not match text inventory."
        )

    if embeddings.shape[1] != metadata.get("embedding_dimension"):
        raise ValueError(f"{model_key}: embedding dimension mismatch.")

    if not np.isfinite(embeddings).all():
        raise ValueError(f"{model_key}: non-finite embedding values.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(
            f"{model_key}: cached vectors are not normalized."
        )

    text_to_index = {
        text: i for i, text in enumerate(cached_texts)
    }

    return embeddings, text_to_index


def dense_evaluation(
    model_label,
    model_key,
    model_name,
    evaluation_projects,
    history,
    uids,
    user_to_index,
):
    expected_texts = collect_dense_text_inventory(
        evaluation_projects, history, uids
    )

    embeddings, text_to_index = load_dense_cache(
        model_key,
        expected_texts,
        model_name,
    )

    original_mrr = []
    no_shared_mrr = []
    has_prior_tie = []

    for project in evaluation_projects:
        cutoff_fy = project["cutoff_fy"]
        core = project["core_project_num"]
        anchor_id = project["anchor_user_id"]

        anchor_index = user_to_index[anchor_id]

        candidate_idx = candidate_indices(
            history,
            uids,
            anchor_id,
            cutoff_fy,
            core,
        )

        target_idx = validate_targets_in_pool(
            project,
            candidate_idx,
            user_to_index,
        )

        target_ids = set(project["collaborator_user_ids"])
        own_ids = set(project["pi_ids"])

        pids = prior_ids(history, anchor_id, cutoff_fy, core)

        has_prior = any(target_id in pids for target_id in target_ids)
        has_prior_tie.append(has_prior)

        anchor_profile = profile_at(
            history, anchor_id, cutoff_fy, core
        )

        anchor_dom = build_dom_skills(anchor_profile)[0]

        _, shared_by_target, anchor_shared_union = get_project_shared_sets(
            project, history
        )

        anchor_ns_profile = profile_at(
            history,
            anchor_id,
            cutoff_fy,
            core,
            exclude=anchor_shared_union,
        )

        anchor_ns_dom = build_dom_skills(anchor_ns_profile)[0]

        anchor_vector = embeddings[text_to_index[anchor_dom]]
        anchor_ns_vector = embeddings[text_to_index[anchor_ns_dom]]

        original_domain_vectors = []
        original_skill_vectors = []

        no_shared_domain_vectors = []
        no_shared_skill_vectors = []

        for candidate_index in candidate_idx:
            candidate_id = uids[candidate_index]

            if candidate_id in own_ids:
                candidate_profile = profile_at(
                    history, candidate_id, cutoff_fy, core
                )

                domain_text, skill_text, _ = build_dom_skills(
                    candidate_profile
                )
            else:
                base_profile = [
                    grant
                    for grant in history.get(candidate_id, [])
                    if int(grant["fiscal_year"]) < cutoff_fy
                ]

                domain_text, skill_text, _ = build_dom_skills(base_profile)

            domain_vector = embeddings[text_to_index[domain_text]]
            skill_vector = embeddings[text_to_index[skill_text]]

            original_domain_vectors.append(domain_vector)
            original_skill_vectors.append(skill_vector)

            if candidate_id in target_ids:
                shared_cores = shared_by_target[candidate_id]

                if shared_cores:
                    no_shared_profile = profile_at(
                        history,
                        candidate_id,
                        cutoff_fy,
                        core,
                        exclude=shared_cores,
                    )

                    no_shared_domain, no_shared_skill, _ = (
                        build_dom_skills(no_shared_profile)
                    )

                    no_shared_domain_vector = embeddings[
                        text_to_index[no_shared_domain]
                    ]

                    no_shared_skill_vector = embeddings[
                        text_to_index[no_shared_skill]
                    ]
                else:
                    no_shared_domain_vector = domain_vector
                    no_shared_skill_vector = skill_vector

                no_shared_domain_vectors.append(no_shared_domain_vector)
                no_shared_skill_vectors.append(no_shared_skill_vector)
            else:
                no_shared_domain_vectors.append(domain_vector)
                no_shared_skill_vectors.append(skill_vector)

        original_domain_vectors = np.asarray(
            original_domain_vectors, dtype=np.float32
        )

        original_skill_vectors = np.asarray(
            original_skill_vectors, dtype=np.float32
        )

        no_shared_domain_vectors = np.asarray(
            no_shared_domain_vectors, dtype=np.float32
        )

        no_shared_skill_vectors = np.asarray(
            no_shared_skill_vectors, dtype=np.float32
        )

        query_text = (
            project.get("title", "")
            + " "
            + project.get("sanitized_desc", "")
        ).strip()

        query_vector = embeddings[text_to_index[query_text]]

        scores_original = (
            0.80 * np.sqrt(
                bcos(original_domain_vectors, anchor_vector)
            )
            + 0.20 * bcos(original_skill_vectors, query_vector)
        )

        scores_no_shared = (
            0.80 * np.sqrt(
                bcos(no_shared_domain_vectors, anchor_ns_vector)
            )
            + 0.20 * bcos(no_shared_skill_vectors, query_vector)
        )

        original_mrr.append(
            mrr(scores_original, candidate_idx, target_idx)
        )

        no_shared_mrr.append(
            mrr(scores_no_shared, candidate_idx, target_idx)
        )

    original_mrr = np.asarray(original_mrr, dtype=float)
    no_shared_mrr = np.asarray(no_shared_mrr, dtype=float)
    has_prior_tie = np.asarray(has_prior_tie, dtype=bool)

    if not has_prior_tie.any():
        raise ValueError(f"{model_label}: no prior-tie projects.")

    if has_prior_tie.all():
        raise ValueError(f"{model_label}: no no-prior projects.")

    print(f"\n=== 3. FACTORED BASELINE REMOVAL: {model_label} ===")

    print(
        f"Projects: {len(original_mrr)} | "
        f"Prior-tie: {has_prior_tie.sum()} | "
        f"No-prior: {(~has_prior_tie).sum()}"
    )

    for label, values in [
        ("orig", original_mrr),
        ("noshared", no_shared_mrr),
    ]:
        prior_mean = values[has_prior_tie].mean()
        no_prior_mean = values[~has_prior_tie].mean()

        print(
            f"{label:<9}: "
            f"Agg={values.mean():.4f} | "
            f"Prior={prior_mean:.4f} | "
            f"NoPrior={no_prior_mean:.4f} | "
            f"Gap={prior_mean - no_prior_mean:+.4f}"
        )

    return original_mrr, no_shared_mrr, has_prior_tie


def run_oracle_analysis(
    evaluation_projects,
    history,
    uids,
    user_to_index,
):
    id_sorted_mrr = []
    uniform_prior_mrr = []
    no_prior_mrr = []

    for project in evaluation_projects:
        cutoff_fy = project["cutoff_fy"]
        core = project["core_project_num"]
        anchor_id = project["anchor_user_id"]

        candidate_idx = candidate_indices(
            history, uids, anchor_id, cutoff_fy, core
        )

        target_idx = validate_targets_in_pool(
            project, candidate_idx, user_to_index
        )

        pids = prior_ids(history, anchor_id, cutoff_fy, core)

        candidate_prior = sorted(
            uids[index]
            for index in candidate_idx
            if uids[index] in pids
        )

        n_rel_prior = sum(
            user_to_index[user_id] in target_idx
            for user_id in candidate_prior
        )

        if n_rel_prior > 0:
            for rank, user_id in enumerate(candidate_prior, 1):
                if user_to_index[user_id] in target_idx:
                    id_sorted_mrr.append(1.0 / rank)
                    break

            uniform_prior_mrr.append(
                expected_rr_uniform(
                    len(candidate_prior),
                    n_rel_prior,
                )
            )

        else:
            remaining_pool = len(candidate_idx) - len(candidate_prior)
            n_rel_no_prior = len(target_idx)

            no_prior_mrr.append(
                expected_rr_shifted(
                    remaining_pool,
                    n_rel_no_prior,
                    len(candidate_prior),
                )
            )

    print("\n=== 1. ORACLE CEILING RECONCILIATION ===")

    if not id_sorted_mrr or not uniform_prior_mrr:
        raise ValueError("Prior-tie oracle sample is empty.")

    if not no_prior_mrr:
        raise ValueError("No-prior oracle sample is empty.")

    print(f"Prior-tie projects: {len(id_sorted_mrr)}")
    print(f"No-prior projects: {len(no_prior_mrr)}")

    print(
        f"ID-sorted tie-break MRR      : "
        f"{np.mean(id_sorted_mrr):.4f}"
    )

    print(
        f"Uniform-random tie-break MRR : "
        f"{np.mean(uniform_prior_mrr):.4f}"
    )

    print(
        f"No-prior expected random MRR: "
        f"{np.mean(no_prior_mrr):.4f}"
    )


def run_bm25_analysis(
    evaluation_projects,
    history,
    uids,
    user_to_index,
    rng,
):
    cutoff_years = sorted({
        project["cutoff_fy"] for project in evaluation_projects
    })

    base_tokens = {}

    for cutoff_fy in cutoff_years:
        for user_id in uids:
            profile = [
                grant
                for grant in history.get(user_id, [])
                if int(grant["fiscal_year"]) < cutoff_fy
            ]

            base_tokens[(user_id, cutoff_fy)] = tok(
                build_dom_skills(profile)[2]
            )

    original_values = []
    no_shared_values = []
    anchors = []

    subset_original = []
    subset_no_shared = []
    subset_anchors = []

    for project in evaluation_projects:
        cutoff_fy = project["cutoff_fy"]
        core = project["core_project_num"]
        anchor_id = project["anchor_user_id"]

        candidate_idx = candidate_indices(
            history, uids, anchor_id, cutoff_fy, core
        )

        target_idx = validate_targets_in_pool(
            project, candidate_idx, user_to_index
        )

        target_ids = set(project["collaborator_user_ids"])
        pids = prior_ids(history, anchor_id, cutoff_fy, core)

        has_prior_tie = any(target_id in pids for target_id in target_ids)

        if not has_prior_tie:
            continue

        _, shared_by_target, _ = get_project_shared_sets(
            project, history
        )

        anchor_profile = profile_at(
            history, anchor_id, cutoff_fy, core
        )

        own_ids = set(project["pi_ids"])

        docs = []

        for candidate_index in candidate_idx:
            candidate_id = uids[candidate_index]

            if candidate_id in own_ids:
                candidate_profile = profile_at(
                    history, candidate_id, cutoff_fy, core
                )

                document_tokens = tok(
                    build_dom_skills(candidate_profile)[2]
                )
            else:
                document_tokens = base_tokens[
                    (candidate_id, cutoff_fy)
                ]

            docs.append(document_tokens)

        if not docs:
            raise ValueError(
                f"Project {core!r}: empty BM25 candidate collection."
            )

        term_frequencies = [Counter(doc) for doc in docs]

        document_frequency = Counter(
            word
            for tf in term_frequencies
            for word in tf
        )

        average_doc_length = (
            float(np.mean([len(doc) for doc in docs])) or 1.0
        )

        query_tokens = tok(
            project.get("title", "")
            + " "
            + project.get("sanitized_desc", "")
        )

        scores_original = bm25_scores(
            query_tokens,
            docs,
            term_frequencies,
            document_frequency,
            average_doc_length,
        )

        original_score = mrr(
            scores_original,
            candidate_idx,
            target_idx,
        )

        docs_no_shared = list(docs)
        tfs_no_shared = list(term_frequencies)
        df_no_shared = Counter(document_frequency)

        affected_targets = {}

        for position, candidate_index in enumerate(candidate_idx):
            candidate_id = uids[candidate_index]

            if candidate_id not in target_ids:
                continue

            shared_cores = shared_by_target[candidate_id]

            if not shared_cores:
                continue

            original_tf = tfs_no_shared[position]

            for word in original_tf:
                df_no_shared[word] -= 1

                if df_no_shared[word] < 0:
                    raise ValueError(
                        "Negative document frequency after removal."
                    )

            no_shared_profile = profile_at(
                history,
                candidate_id,
                cutoff_fy,
                core,
                exclude=shared_cores,
            )

            new_document = tok(
                build_dom_skills(no_shared_profile)[2]
            )

            new_tf = Counter(new_document)

            docs_no_shared[position] = new_document
            tfs_no_shared[position] = new_tf

            for word in new_tf:
                df_no_shared[word] += 1

            non_shared_cores = {
                grant["core_project_num"]
                for grant in profile_at(
                    history, candidate_id, cutoff_fy, core
                )
                if grant["core_project_num"] not in shared_cores
            }

            affected_targets[candidate_id] = (
                shared_cores,
                non_shared_cores,
            )

        average_doc_length_no_shared = (
            float(np.mean([len(doc) for doc in docs_no_shared])) or 1.0
        )

        scores_no_shared = bm25_scores(
            query_tokens,
            docs_no_shared,
            tfs_no_shared,
            df_no_shared,
            average_doc_length_no_shared,
        )

        no_shared_score = mrr(
            scores_no_shared,
            candidate_idx,
            target_idx,
        )

        original_values.append(original_score)
        no_shared_values.append(no_shared_score)
        anchors.append(anchor_id)

        qualifies_for_subset = (
            bool(affected_targets)
            and all(
                len(non_shared) >= len(shared)
                for shared, non_shared in affected_targets.values()
            )
        )

        if qualifies_for_subset:
            subset_original.append(original_score)
            subset_no_shared.append(no_shared_score)
            subset_anchors.append(anchor_id)

    if len(original_values) < 2:
        raise ValueError(
            f"BM25 prior-tie sample too small: {len(original_values)}."
        )

    full_drops = (
        np.asarray(original_values)
        - np.asarray(no_shared_values)
    )

    full_mean, full_ci = cluster_ci(
        full_drops,
        anchors,
        rng,
    )

    print("\n=== 2. BM25 PRIOR-TIE DROP (original - no-shared) ===")
    print(f"Full prior-tie sample: n={len(original_values)}")
    print(
        f"Mean drop: {full_mean:+.4f} | "
        f"95% anchor-clustered CI {list(full_ci)}"
    )

    print(
        f"Secondary subset: n={len(subset_original)}"
    )

    if len(subset_original) >= 2 and len(set(subset_anchors)) >= 2:
        subset_drops = (
            np.asarray(subset_original)
            - np.asarray(subset_no_shared)
        )

        subset_mean, subset_ci = cluster_ci(
            subset_drops,
            subset_anchors,
            rng,
        )

        print(
            f"Mean drop: {subset_mean:+.4f} | "
            f"95% anchor-clustered CI {list(subset_ci)}"
        )
    else:
        print(
            "Subset CI not computed: fewer than two observations "
            "or fewer than two distinct anchor clusters."
        )


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--build-cache",
        action="store_true",
        help="Build supplemental dense embeddings for this ablation.",
    )
    mode.add_argument(
        "--evaluate",
        action="store_true",
        help="Run diagnostics using existing supplemental caches only.",
    )

    args = parser.parse_args()

    projects, history, uids, user_to_index = load_data()

    evaluation_projects = prepare_evaluation_projects(
        projects, history
    )

    print(f"Loaded projects: {len(projects)}")
    print(f"Eligible evaluation projects: {len(evaluation_projects)}")
    print(f"PI histories: {len(uids)}")

    if args.build_cache:
        build_dense_caches(
            evaluation_projects,
            history,
            uids,
        )

        print("\nCache build complete.")
        print("Run again with --evaluate to perform the diagnostics.")
        return

    rng = np.random.default_rng(BOOT_SEED)

    run_oracle_analysis(
        evaluation_projects,
        history,
        uids,
        user_to_index,
    )

    run_bm25_analysis(
        evaluation_projects,
        history,
        uids,
        user_to_index,
        rng,
    )

    for model_name, label, model_key in MODELS:
        dense_evaluation(
            label,
            model_key,
            model_name,
            evaluation_projects,
            history,
            uids,
            user_to_index,
        )

    print("\nAll diagnostics completed.")


if __name__ == "__main__":
    main()