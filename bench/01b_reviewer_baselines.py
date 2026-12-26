import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from bench.eval_utils import load_or_encode_hashed, tie_aware_mrr


DATA = Path("bench/data")

FULL_CACHE_PATH = DATA / "v3_emb_cache_fulltext.npz"
CACHE_KEY = "minilm_fulltext_all"
MODEL_NAME = "all-MiniLM-L6-v2"

NORM_ATOL = 2e-3


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def profile_at(
    hist_by_uid: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    query_core: str,
) -> list[dict]:
    return [
        h for h in hist_by_uid.get(uid, [])
        if int(h["fiscal_year"]) < cutoff_fy
        and h["core_project_num"] != query_core
    ]


def build_profile_texts(grants: list[dict]) -> tuple[str, str]:
    titles = " | ".join(
        dict.fromkeys(g["title"] for g in grants if g.get("title"))
    )
    terms = " ".join(
        dict.fromkeys(g["terms"] for g in grants if g.get("terms"))
    )
    return titles, terms[:4000]


def prior_co_pi_ids_at(
    hist_by_uid: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    query_core: str,
) -> set[str]:
    out = set()

    for grant in profile_at(hist_by_uid, uid, cutoff_fy, query_core):
        for pid in grant.get("pi_ids", []):
            if pid != uid:
                out.add(pid)

    return out


def expected_random_mrr(pool_size: int, n_rel: int) -> float:
    """
    Exact expected reciprocal rank of the first relevant item
    under a uniformly random ranking.
    """
    if pool_size <= 0 or n_rel <= 0:
        return 0.0

    if n_rel > pool_size:
        raise ValueError(
            f"Relevant count ({n_rel}) exceeds pool size ({pool_size})."
        )

    log_denom = (
        math.lgamma(pool_size + 1)
        - math.lgamma(n_rel + 1)
        - math.lgamma(pool_size - n_rel + 1)
    )

    total = 0.0

    for rank in range(1, pool_size - n_rel + 2):
        log_num = (
            math.lgamma(pool_size - rank + 1)
            - math.lgamma(n_rel)
            - math.lgamma(pool_size - rank - n_rel + 2)
        )

        total += (1.0 / rank) * math.exp(log_num - log_denom)

    return total


def expected_shifted_random_mrr(
    pool_size: int,
    n_rel: int,
    rank_offset: int,
) -> float:
    """
    Expected reciprocal rank when all candidates in a preceding
    block of size rank_offset are ranked before this random block.
    """
    if pool_size <= 0 or n_rel <= 0:
        return 0.0

    if n_rel > pool_size:
        raise ValueError(
            f"Relevant count ({n_rel}) exceeds remaining pool ({pool_size})."
        )

    log_denom = (
        math.lgamma(pool_size + 1)
        - math.lgamma(n_rel + 1)
        - math.lgamma(pool_size - n_rel + 1)
    )

    total = 0.0

    for rank in range(1, pool_size - n_rel + 2):
        log_num = (
            math.lgamma(pool_size - rank + 1)
            - math.lgamma(n_rel)
            - math.lgamma(pool_size - rank - n_rel + 2)
        )

        total += (
            1.0 / (rank_offset + rank)
        ) * math.exp(log_num - log_denom)

    return total


def load_jsonl(path: Path) -> list[dict]:
    records = []

    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

    return records


def load_histories(path: Path) -> dict[str, list[dict]]:
    hist_by_uid = {}

    for record in load_jsonl(path):
        uid = record["user_id"]

        if uid in hist_by_uid:
            raise ValueError(
                f"Duplicate history record for user_id={uid}"
            )

        hist_by_uid[uid] = record["history"]

    return hist_by_uid


def construct_evaluation_projects(
    raw_projects: list[dict],
    hist_by_uid: dict[str, list[dict]],
) -> list[dict]:
    eval_projects = []

    for project in raw_projects:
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
            for grant in hist_by_uid.get(uid, [])
            if grant["core_project_num"] == core
        ]

        if not project_fys:
            raise ValueError(
                f"No matching project history found for core={core}"
            )

        true_first_fy = min([representative_fy] + project_fys)

        anchor = project["anchor_user_id"]
        targets = project["collaborator_user_ids"]

        if not profile_at(hist_by_uid, anchor, true_first_fy, core):
            continue

        if not all(
            profile_at(hist_by_uid, target, true_first_fy, core)
            for target in targets
        ):
            continue

        for uid in project["pi_ids"]:
            profile = profile_at(
                hist_by_uid,
                uid,
                true_first_fy,
                core,
            )

            assert all(
                grant["core_project_num"] != core
                for grant in profile
            )

            assert all(
                int(grant["fiscal_year"]) < true_first_fy
                for grant in profile
            )

        eval_projects.append({
            **project,
            "cutoff_fy": true_first_fy,
        })

    return eval_projects


def construct_text_inventory(
    eval_projects: list[dict],
    all_uids: list[str],
    hist_by_uid: dict[str, list[dict]],
) -> tuple[list[str], dict, dict, list[str]]:
    """
    Build the exact full-text inventory:
    1. Base full-text profiles for every UID and cutoff.
    2. Query-specific, core-excluded profiles for every project PI.
    3. Query texts.
    """
    unique_cutoffs = sorted({
        project["cutoff_fy"]
        for project in eval_projects
    })

    base_full_text = {}
    pi_override_text = {}
    unique_texts = set()

    for cutoff in unique_cutoffs:
        for uid in all_uids:
            grants = [
                grant
                for grant in hist_by_uid[uid]
                if int(grant["fiscal_year"]) < cutoff
            ]

            domain_text, skill_text = build_profile_texts(grants)
            full_text = (domain_text + " " + skill_text).strip()

            base_full_text[(uid, cutoff)] = full_text
            unique_texts.add(full_text)

    for project_index, project in enumerate(eval_projects):
        cutoff = project["cutoff_fy"]
        core = project["core_project_num"]

        for uid in project["pi_ids"]:
            domain_text, skill_text = build_profile_texts(
                profile_at(hist_by_uid, uid, cutoff, core)
            )

            full_text = (domain_text + " " + skill_text).strip()

            pi_override_text[(project_index, uid)] = full_text
            unique_texts.add(full_text)

    query_texts = [
        (
            project.get("title", "")
            + " "
            + project.get("sanitized_desc", "")
        ).strip()
        for project in eval_projects
    ]

    unique_texts.update(query_texts)

    return (
        sorted(unique_texts),
        base_full_text,
        pi_override_text,
        query_texts,
    )


def load_or_build_validated_cache(
    expected_texts: list[str],
    query_texts: list[str],
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Load embeddings from FULL_CACHE_PATH if its SHA-256 hash matches
    (model_name, expected_texts); otherwise encode once and cache atomically.
    """
    print(f"\n[cache] Loading/encoding {MODEL_NAME} -> {FULL_CACHE_PATH} ...")

    encoder = SentenceTransformer(MODEL_NAME)
    matrix = load_or_encode_hashed(
        cache_path=FULL_CACHE_PATH,
        key=CACHE_KEY,
        texts=expected_texts,
        model_name=MODEL_NAME,
        encoder=encoder,
        batch_size=256,
    )

    matrix = np.asarray(matrix, dtype=np.float32)

    if matrix.ndim != 2:
        raise ValueError(
            f"Expected a 2D embedding matrix; got shape {matrix.shape}."
        )

    if matrix.shape[0] != len(expected_texts):
        raise ValueError(
            "Embedding row count does not match text inventory: "
            f"{matrix.shape[0]} vs {len(expected_texts)}."
        )

    if matrix.shape[1] == 0:
        raise ValueError("Embedding dimension is zero.")

    if not np.isfinite(matrix).all():
        raise ValueError("Embedding matrix contains NaN or infinite values.")

    norms = np.linalg.norm(matrix, axis=1)

    if not np.allclose(norms, 1.0, atol=NORM_ATOL, rtol=0.0):
        raise ValueError(
            "Cached embeddings are not normalized. "
            f"Norm range: [{norms.min():.6f}, {norms.max():.6f}]"
        )

    text_to_index = {
        text: index
        for index, text in enumerate(expected_texts)
    }

    missing_queries = [
        text for text in query_texts
        if text not in text_to_index
    ]

    if missing_queries:
        raise ValueError(
            f"{len(missing_queries)} query texts are missing from cache."
        )

    print(
        f"[cache] {MODEL_NAME}: "
        f"embeddings={matrix.shape}, "
        f"dimension={matrix.shape[1]}"
    )

    return matrix, text_to_index


def print_group_mrr(
    name: str,
    values: np.ndarray,
    prior_flag: np.ndarray,
) -> None:
    print(
        f"  {name:<20} | "
        f"Agg={values.mean():.4f} | "
        f"Prior={values[prior_flag].mean():.4f} | "
        f"NoPrior={values[~prior_flag].mean():.4f}"
    )


def main() -> None:
    # ---------------------------------------------------------
    # 1. Dataset metadata and sample construction
    # ---------------------------------------------------------

    meta_path = DATA / "nih_v3_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    print(
        "=== 1. SAMPLE CONSTRUCTION & EXCLUSION AUDIT "
        "(nih_v3_meta.json) ==="
    )

    for key in [
        "dataset_complete",
        "total_search_appearances",
        "unique_multi_pi_project_year_records",
        "unique_core_projects",
        "multi_year_core_project_groups",
        "unique_investigators_fetched",
        "pi_retrieval_status_counts",
        "pi_record_status_counts",
        "exclusions_by_reason",
        "projects_saved_with_complete_valid_history",
        "projects_anchor_has_prior",
        "projects_all_pis_have_prior",
    ]:
        print(f"  {key}: {meta.get(key)}")

    raw_projects = load_jsonl(DATA / "nih_v3_projects.jsonl")
    hist_by_uid = load_histories(DATA / "nih_v3_pi_history.jsonl")

    all_uids = sorted(hist_by_uid)
    u2i = {uid: index for index, uid in enumerate(all_uids)}

    eval_projects = construct_evaluation_projects(
        raw_projects,
        hist_by_uid,
    )

    n = len(eval_projects)
    if n == 0:
        raise ValueError("No eligible evaluation projects.")

    anchor_counts = Counter(
        project["anchor_user_id"]
        for project in eval_projects
    )

    all_targets = [
        target
        for project in eval_projects
        for target in project["collaborator_user_ids"]
    ]

    target_counts = Counter(all_targets)

    print(
        f"\n=== 2. CLUSTER & DEPENDENCE PROFILE "
        f"(n={n} @ true_first_fy) ==="
    )

    values = sorted(anchor_counts.values())

    print(f"  Unique anchor PIs (clusters): {len(anchor_counts)}")
    print(
        f"  Projects per anchor PI: "
        f"min={values[0]}, "
        f"median={values[len(values) // 2]}, "
        f"mean={np.mean(values):.2f}, "
        f"max={values[-1]}"
    )
    print(
        f"  Anchors with >=2 projects: "
        f"{sum(value >= 2 for value in values)}"
    )
    print(
        f"  Unique target co-PIs: {len(target_counts)} "
        f"(total target slots={len(all_targets)})"
    )

    # ---------------------------------------------------------
    # 2. Analytical random and prior-co-PI lookup baselines
    # ---------------------------------------------------------

    rand_mrrs = np.zeros(n, dtype=np.float64)
    lookup_mrrs = np.zeros(n, dtype=np.float64)
    prior_flag = np.zeros(n, dtype=bool)

    for project_index, project in enumerate(eval_projects):
        cutoff = project["cutoff_fy"]
        core = project["core_project_num"]
        anchor = project["anchor_user_id"]
        targets = set(project["collaborator_user_ids"])

        candidates = [
            uid
            for uid in all_uids
            if uid != anchor
            and profile_at(hist_by_uid, uid, cutoff, core)
        ]

        candidate_set = set(candidates)
        pool_size = len(candidates)

        if not targets.issubset(candidate_set):
            missing_targets = targets - candidate_set
            raise ValueError(
                f"Targets absent from candidate pool for core={core}: "
                f"{missing_targets}"
            )

        if pool_size == 0:
            raise ValueError(
                f"Empty candidate pool for core={core}."
            )

        rand_mrrs[project_index] = expected_random_mrr(
            pool_size,
            len(targets),
        )

        prior_ids = (
            prior_co_pi_ids_at(hist_by_uid, anchor, cutoff, core)
            & candidate_set
        )

        prior_hits = targets & prior_ids
        prior_flag[project_index] = bool(prior_hits)

        if prior_hits:
            lookup_mrrs[project_index] = expected_random_mrr(
                len(prior_ids),
                len(prior_hits),
            )
        else:
            remaining_pool = pool_size - len(prior_ids)
            relevant_count = len(targets)

            if remaining_pool < relevant_count:
                raise ValueError(
                    f"Invalid prior lookup baseline for core={core}: "
                    f"remaining pool={remaining_pool}, "
                    f"relevant targets={relevant_count}."
                )

            lookup_mrrs[project_index] = expected_shifted_random_mrr(
                remaining_pool,
                relevant_count,
                len(prior_ids),
            )

    if not prior_flag.any() or prior_flag.all():
        raise ValueError(
            "Expected both prior-tie and no-prior-tie projects."
        )

    print(
        "\n=== 3. ANALYTICAL RANDOM & "
        "PRIOR-CO-PI LOOKUP BASELINES ==="
    )
    print_group_mrr("random_uniform", rand_mrrs, prior_flag)
    print_group_mrr("prior_copi_lookup", lookup_mrrs, prior_flag)

    # ---------------------------------------------------------
    # 3. Reconstruct exact full-text inventory & load/build cache
    # ---------------------------------------------------------

    print(
        "\n=== 4. SAME-FIELDS DENSE QUERY-TO-PROFILE "
        "BASELINE (MiniLM-L6) ==="
    )

    (
        expected_texts,
        base_full_text,
        pi_override_text,
        query_texts,
    ) = construct_text_inventory(
        eval_projects,
        all_uids,
        hist_by_uid,
    )

    print(f"[cache] Expected unique texts: {len(expected_texts)}")
    print(f"[cache] Expected query texts: {len(query_texts)}")

    matrix, text_to_index = load_or_build_validated_cache(
        expected_texts,
        query_texts,
    )

    # ---------------------------------------------------------
    # 4. Dense query-to-profile evaluation
    # ---------------------------------------------------------

    qd_mrr = np.zeros(n, dtype=np.float64)

    for project_index, project in enumerate(eval_projects):
        cutoff = project["cutoff_fy"]
        core = project["core_project_num"]
        anchor = project["anchor_user_id"]

        anchor_index = u2i[anchor]
        targets = {
            u2i[target]
            for target in project["collaborator_user_ids"]
        }

        candidates = [
            index
            for index, uid in enumerate(all_uids)
            if index != anchor_index
            and profile_at(hist_by_uid, uid, cutoff, core)
        ]

        if not targets.issubset(set(candidates)):
            raise ValueError(
                f"Target missing from candidate pool for core={core}."
            )

        own_set = set(project["pi_ids"])
        candidate_rows = []

        for candidate_index in candidates:
            uid = all_uids[candidate_index]

            if uid in own_set:
                profile_text = pi_override_text[(project_index, uid)]
            else:
                profile_text = base_full_text[(uid, cutoff)]

            try:
                candidate_rows.append(text_to_index[profile_text])
            except KeyError as exc:
                raise ValueError(
                    f"Profile text missing from cache for "
                    f"core={core}, uid={uid}."
                ) from exc

        query_row = text_to_index[query_texts[project_index]]
        scores = bcos(matrix[candidate_rows], matrix[query_row])

        target_positions = [
            position
            for position, candidate_index in enumerate(candidates)
            if candidate_index in targets
        ]

        if not target_positions:
            raise ValueError(
                f"No relevant candidate positions for core={core}."
            )

        qd_mrr[project_index] = tie_aware_mrr(
            scores,
            target_positions,
        )[0]

        if (project_index + 1) % 25 == 0:
            print(f"[eval] Completed {project_index + 1}/{n} projects")

    # ---------------------------------------------------------
    # 5. Results
    # ---------------------------------------------------------

    print("\n=== 5. SAME-FIELDS DENSE BASELINE RESULTS ===")
    print_group_mrr("query_dense_full", qd_mrr, prior_flag)

    print("\n[done] Same-fields evaluation completed.")


if __name__ == "__main__":
    main()