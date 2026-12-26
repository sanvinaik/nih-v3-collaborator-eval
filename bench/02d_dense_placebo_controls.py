
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from bench.eval_utils import tie_aware_mrr


DATA = Path("bench/data")
CACHE_PATH = DATA / "v3_emb_cache.npz"

N_PLACEBO_TRIALS = 1000
N_CLUSTER_BOOT = 10_000

RANDOM_SEED = 42

DOM_WEIGHT = 0.80
TASK_WEIGHT = 0.20


# ---------------------------------------------------------------------
# Data loading and scoring utilities
# ---------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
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


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def profile_at(
    hist: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    core_num: str,
    exclude_cores: set[str] | None = None,
) -> list[dict]:

    excluded = exclude_cores or set()

    return [
        g
        for g in hist.get(uid, [])
        if int(g["fiscal_year"]) < cutoff_fy
        and g["core_project_num"] != core_num
        and g["core_project_num"] not in excluded
    ]


def build_dom_skills(
    grants: list[dict],
) -> tuple[str, str]:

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

    return dom.strip(), skills.strip()


def prior_ids_at(
    hist: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    core_num: str,
) -> set[str]:

    return {
        pid
        for g in profile_at(hist, uid, cutoff_fy, core_num)
        for pid in g.get("pi_ids", [])
        if pid != uid
    }


def mrr_from_scores(
    scores: np.ndarray,
    cand_indices: list[int],
    target_set: set[int],
) -> float:

    target_positions = [
        pos
        for pos, ci in enumerate(cand_indices)
        if ci in target_set
    ]

    if not target_positions:
        return 0.0

    return float(
        tie_aware_mrr(scores, target_positions)[0]
    )


# ---------------------------------------------------------------------
# Embedding cache
# ---------------------------------------------------------------------

def load_cache_map(
    cache_key: str,
) -> dict[str, np.ndarray]:

    if not CACHE_PATH.exists():
        raise FileNotFoundError(
            f"Missing cache file: {CACHE_PATH}"
        )

    mat_key = f"{cache_key}_mat"
    text_key = f"{cache_key}_texts"

    with np.load(CACHE_PATH, allow_pickle=False) as z:

        if mat_key not in z.files or text_key not in z.files:
            raise KeyError(
                f"Cache {CACHE_PATH} missing {mat_key} or {text_key}. "
                "Run 03_robustness_and_sensitivity.py first."
            )

        texts = z[text_key].tolist()
        mat = np.asarray(z[mat_key], dtype=np.float32)

    if mat.ndim != 2:
        raise ValueError(
            f"{cache_key}: expected a 2D matrix, got {mat.shape}"
        )

    if len(texts) != mat.shape[0]:
        raise ValueError(
            f"{cache_key}: text/vector count mismatch: "
            f"{len(texts)} texts vs {mat.shape[0]} vectors"
        )

    if len(set(texts)) != len(texts):
        raise ValueError(
            f"{cache_key}: duplicate text entries in cache"
        )

    if not np.isfinite(mat).all():
        raise ValueError(
            f"{cache_key}: non-finite embedding values"
        )

    norms = np.linalg.norm(mat, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(
            f"{cache_key}: embeddings are not normalized"
        )

    print(
        f"[cache] Loaded {len(texts):,} validated "
        f"{cache_key} vectors from {CACHE_PATH.name}",
        flush=True,
    )

    return {
        text: mat[i]
        for i, text in enumerate(texts)
    }


def encode_missing(
    emb_map: dict[str, np.ndarray],
    needed_texts: set[str],
    model_name: str,
    label: str,
    batch_size: int,
) -> None:

    missing = sorted(
        t for t in needed_texts
        if t not in emb_map
    )

    if not missing:
        print(
            f"[cache] All {label} texts already cached.",
            flush=True,
        )
        return

    print(
        f"[encode] Encoding {len(missing):,} missing "
        f"{label} texts ({model_name})...",
        flush=True,
    )

    enc = SentenceTransformer(model_name)

    embs = enc.encode(
        missing,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    embs = np.asarray(embs, dtype=np.float32)

    if embs.ndim != 2 or embs.shape[0] != len(missing):
        raise ValueError(
            f"{label}: unexpected embedding shape {embs.shape}"
        )

    if not np.isfinite(embs).all():
        raise ValueError(
            f"{label}: encoder returned non-finite embeddings"
        )

    norms = np.linalg.norm(embs, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(
            f"{label}: encoder returned non-normalized embeddings"
        )

    for text, vector in zip(missing, embs):
        emb_map[text] = vector

    del enc

    print(
        f"[encode] Added {len(missing):,} {label} embeddings.",
        flush=True,
    )


def validate_required_texts(
    emb_map: dict[str, np.ndarray],
    needed_texts: set[str],
    label: str,
) -> None:

    missing = needed_texts - emb_map.keys()

    if missing:
        examples = list(missing)[:5]

        raise KeyError(
            f"{label}: {len(missing)} required texts are missing "
            f"from the embedding map. Examples: {examples}"
        )


# ---------------------------------------------------------------------
# Cluster bootstrap and reporting
# ---------------------------------------------------------------------

def cluster_bootstrap_mean(
    values: np.ndarray,
    anchors: list[str],
    n_boot: int = N_CLUSTER_BOOT,
) -> tuple[float, float]:

    values = np.asarray(values, dtype=float)

    if values.ndim != 1:
        raise ValueError("Bootstrap values must be one-dimensional.")

    if len(values) != len(anchors):
        raise ValueError(
            "Bootstrap values and anchors have different lengths."
        )

    if len(values) == 0:
        raise ValueError("Cannot bootstrap an empty dataset.")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite values in bootstrap input.")

    by_anchor: dict[str, list[float]] = {}

    for value, anchor in zip(values, anchors):
        by_anchor.setdefault(anchor, []).append(float(value))

    clusters = [
        np.asarray(vs, dtype=float)
        for vs in by_anchor.values()
    ]

    n_clusters = len(clusters)

    if n_clusters < 2:
        raise ValueError(
            "At least two anchor clusters are required."
        )

    rng = np.random.default_rng(RANDOM_SEED + 1)

    boot = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):

        draw = rng.integers(
            0,
            n_clusters,
            size=n_clusters,
        )

        sampled_values = np.concatenate(
            [clusters[i] for i in draw]
        )

        boot[b] = sampled_values.mean()

    lo, hi = np.percentile(
        boot,
        [2.5, 97.5],
    )

    return float(lo), float(hi)


def report_model_placebo(
    name: str,
    records: list[dict],
    n_boot: int = N_CLUSTER_BOOT,
) -> None:

    if not records:
        print(f"\n{name}: no eligible records.")
        return

    orig = np.asarray(
        [r["original"] for r in records],
        dtype=float,
    )

    removed = np.asarray(
        [r["removed"] for r in records],
        dtype=float,
    )

    placebo = np.asarray(
        [r["placebo"] for r in records],
        dtype=float,
    )

    placebo_sd = np.asarray(
        [r["placebo_sd"] for r in records],
        dtype=float,
    )

    placebo_se = np.asarray(
        [r["placebo_se"] for r in records],
        dtype=float,
    )

    anchors = [
        r["anchor"]
        for r in records
    ]

    diffs = removed - placebo

    lo, hi = cluster_bootstrap_mean(
        diffs,
        anchors,
        n_boot=n_boot,
    )

    n_clusters = len(set(anchors))

    print(
        f"\n=== {name} "
        f"(PRIOR-TIE MATCHED PLACEBO) ==="
    )

    print(f"  Projects:                       {len(records)}")
    print(f"  Unique anchors:                  {n_clusters}")

    print(f"  Original MRR:                   {orig.mean():.4f}")

    print(
        f"  Shared-core removed MRR:        "
        f"{removed.mean():.4f} "
        f"(change {(removed - orig).mean():+.4f})"
    )

    print(
        f"  Placebo MRR ({N_PLACEBO_TRIALS} trials): "
        f"{placebo.mean():.4f} "
        f"(change {(placebo - orig).mean():+.4f})"
    )

    print(
        f"  Mean placebo SD / MC SE:        "
        f"{placebo_sd.mean():.5f} / "
        f"{placebo_se.mean():.5f}"
    )

    print(
        f"  Actual - Placebo contrast:      "
        f"{diffs.mean():+.5f}"
    )

    print(
        f"  95% anchor-clustered CI:        "
        f"[{lo:+.5f}, {hi:+.5f}]"
    )


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def main() -> None:

    print("=" * 72)
    print("DENSE MODEL MATCHED-COUNT PLACEBO EXPERIMENT")
    print("=" * 72)

    raw_projects = load_jsonl(
        DATA / "nih_v3_projects.jsonl"
    )

    raw_histories = load_jsonl(
        DATA / "nih_v3_pi_history.jsonl"
    )

    hist = {}

    for record in raw_histories:

        uid = record["user_id"]

        if uid in hist:
            raise ValueError(
                f"Duplicate investigator history: {uid}"
            )

        hist[uid] = record["history"]

    uids = sorted(hist)

    u2i = {
        uid: i
        for i, uid in enumerate(uids)
    }

    print(f"\nLoaded projects:      {len(raw_projects)}")
    print(f"Loaded investigators: {len(hist)}")

    # -----------------------------------------------------------------
    # 1. Construct temporally valid evaluation set
    # -----------------------------------------------------------------

    eval_projects = []

    exclusion_counts = Counter()

    for p in raw_projects:

        core = p["core_project_num"]
        anchor = p["anchor_user_id"]
        targets = p["collaborator_user_ids"]
        pi_ids = p["pi_ids"]

        if anchor not in hist:
            exclusion_counts["missing_anchor_history"] += 1
            continue

        if not targets:
            exclusion_counts["no_targets"] += 1
            continue

        if any(t not in hist for t in targets):
            exclusion_counts["missing_target_history"] += 1
            continue

        if not set(targets).issubset(set(pi_ids)):
            raise ValueError(
                f"Target IDs are not a subset of pi_ids "
                f"for core {core}, anchor {anchor}."
            )

        rep_fy = int(
            p.get(
                "representative_fiscal_year",
                p["fiscal_year"],
            )
        )

        project_fys = [
            int(g["fiscal_year"])
            for uid in pi_ids
            for g in hist.get(uid, [])
            if g["core_project_num"] == core
        ]

        cutoff_fy = (
            min([rep_fy] + project_fys)
            if project_fys
            else rep_fy
        )

        if not profile_at(
            hist,
            anchor,
            cutoff_fy,
            core,
        ):
            exclusion_counts["empty_anchor_profile"] += 1
            continue

        if not all(
            profile_at(hist, t, cutoff_fy, core)
            for t in targets
        ):
            exclusion_counts["empty_target_profile"] += 1
            continue

        eval_projects.append({
            **p,
            "cutoff_fy": cutoff_fy,
        })

    print(
        f"\nTemporally valid evaluation projects: "
        f"{len(eval_projects)}"
    )

    print("\nEvaluation exclusions:")

    for reason, count in sorted(exclusion_counts.items()):
        print(f"  {reason}: {count}")

    # -----------------------------------------------------------------
    # 2. Identify placebo-eligible prior-tie projects
    # -----------------------------------------------------------------

    rng = np.random.default_rng(RANDOM_SEED)

    eligible = []

    needed_texts: set[str] = set()

    eligibility_counts = Counter()

    consistency_mismatches = []

    for p in eval_projects:

        core = p["core_project_num"]
        cutoff_fy = p["cutoff_fy"]
        anchor = p["anchor_user_id"]
        targets = p["collaborator_user_ids"]

        pids = prior_ids_at(
            hist,
            anchor,
            cutoff_fy,
            core,
        )

        if not any(t in pids for t in targets):
            eligibility_counts["not_prior_tie"] += 1
            continue

        eligibility_counts["prior_tie"] += 1

        anchor_prof = profile_at(
            hist,
            anchor,
            cutoff_fy,
            core,
        )

        anchor_cores = {
            g["core_project_num"]
            for g in anchor_prof
        }

        shared_by_target = {}
        nonshared_by_target = {}

        for t in targets:

            target_prof = profile_at(
                hist,
                t,
                cutoff_fy,
                core,
            )

            target_cores = {
                g["core_project_num"]
                for g in target_prof
            }

            shared_cores = anchor_cores & target_cores

            if shared_cores:

                shared_by_target[t] = shared_cores

                nonshared_by_target[t] = sorted(
                    target_cores - anchor_cores
                )

                if t not in pids:

                    consistency_mismatches.append({
                        "core": core,
                        "anchor": anchor,
                        "target": t,
                        "shared_cores": sorted(shared_cores),
                    })

        if not shared_by_target:
            eligibility_counts["no_shared_core"] += 1
            continue

        eligibility_counts["has_shared_core"] += 1

        # Every affected target must have enough non-shared
        # historical cores for its matched placebo removal.
        if not all(
            len(nonshared_by_target[t])
            >= len(shared_by_target[t])
            for t in shared_by_target
        ):
            eligibility_counts["insufficient_target_nonshared"] += 1
            continue

        shared_union = set().union(
            *shared_by_target.values()
        )

        anchor_nonshared = sorted(
            anchor_cores - shared_union
        )

        if len(anchor_nonshared) < len(shared_union):
            eligibility_counts["insufficient_anchor_nonshared"] += 1
            continue

        eligibility_counts["placebo_eligible"] += 1

        # -------------------------------------------------------------
        # Query text
        # -------------------------------------------------------------

        q_text = (
            p.get("title", "")
            + " "
            + p.get("sanitized_desc", "")
        ).strip()

        needed_texts.add(q_text)

        # -------------------------------------------------------------
        # Original and actual-removal anchor texts
        # -------------------------------------------------------------

        needed_texts.update(
            build_dom_skills(anchor_prof)
        )

        anchor_removed_profile = profile_at(
            hist,
            anchor,
            cutoff_fy,
            core,
            exclude_cores=shared_union,
        )

        needed_texts.update(
            build_dom_skills(anchor_removed_profile)
        )

        # -------------------------------------------------------------
        # Original and actual-removal target texts
        # -------------------------------------------------------------

        for t in targets:

            target_original_profile = profile_at(
                hist,
                t,
                cutoff_fy,
                core,
            )

            needed_texts.update(
                build_dom_skills(target_original_profile)
            )

            if t in shared_by_target:

                target_removed_profile = profile_at(
                    hist,
                    t,
                    cutoff_fy,
                    core,
                    exclude_cores=shared_by_target[t],
                )

                needed_texts.update(
                    build_dom_skills(target_removed_profile)
                )

        # -------------------------------------------------------------
        # Collect every original candidate profile text.
        #
        # This prevents scoring from relying on the assumption
        # that every original candidate text already exists in cache.
        # -------------------------------------------------------------

        own_ids = set(p["pi_ids"])

        for uid in uids:

            if uid == anchor:
                continue

            if uid in own_ids:

                candidate_profile = profile_at(
                    hist,
                    uid,
                    cutoff_fy,
                    core,
                )

            else:

                candidate_profile = [
                    g
                    for g in hist[uid]
                    if int(g["fiscal_year"]) < cutoff_fy
                ]

            if not candidate_profile:
                continue

            needed_texts.update(
                build_dom_skills(candidate_profile)
            )

        # -------------------------------------------------------------
        # Pre-sample placebo trials.
        #
        # Anchor: remove |shared_union| non-shared cores.
        # Target: remove the same number of non-shared cores
        # as its own number of shared cores.
        # -------------------------------------------------------------

        trial_specs = []

        for _ in range(N_PLACEBO_TRIALS):

            target_drops = {
                t: set(
                    rng.choice(
                        nonshared_by_target[t],
                        size=len(shared_by_target[t]),
                        replace=False,
                    ).tolist()
                )
                for t in shared_by_target
            }

            anchor_drops = set(
                rng.choice(
                    anchor_nonshared,
                    size=len(shared_union),
                    replace=False,
                ).tolist()
            )

            anchor_placebo_profile = profile_at(
                hist,
                anchor,
                cutoff_fy,
                core,
                exclude_cores=anchor_drops,
            )

            a_dom_p, _ = build_dom_skills(
                anchor_placebo_profile
            )

            needed_texts.add(a_dom_p)

            target_texts_p = {}

            for t, drop_set in target_drops.items():

                target_placebo_profile = profile_at(
                    hist,
                    t,
                    cutoff_fy,
                    core,
                    exclude_cores=drop_set,
                )

                td, ts = build_dom_skills(
                    target_placebo_profile
                )

                needed_texts.add(td)
                needed_texts.add(ts)

                target_texts_p[t] = (td, ts)

            trial_specs.append((
                a_dom_p,
                target_texts_p,
            ))

        eligible.append({
            "project": p,
            "q_text": q_text,
            "shared_by_target": shared_by_target,
            "shared_union": shared_union,
            "trial_specs": trial_specs,
        })

    # -----------------------------------------------------------------
    # 3. Report eligibility and consistency diagnostics
    # -----------------------------------------------------------------

    print("\nPlacebo eligibility funnel:")

    for reason, count in sorted(eligibility_counts.items()):
        print(f"  {reason}: {count}")

    print(
        f"\nMatched placebo-eligible prior-tie projects: "
        f"{len(eligible)}"
    )

    print(
        f"Unique query/anchor/target texts needed: "
        f"{len(needed_texts):,}"
    )

    print(
        f"\nShared-core/prior-ID mismatches: "
        f"{len(consistency_mismatches)}"
    )

    if consistency_mismatches:

        print(
            "\nWARNING: These targets share historical cores "
            "with their anchor but are absent from prior_ids_at()."
        )

        for mismatch in consistency_mismatches[:20]:
            print(f"  {mismatch}")

        if len(consistency_mismatches) > 20:
            print(
                f"  ... and "
                f"{len(consistency_mismatches) - 20} more."
            )

    # -----------------------------------------------------------------
    # 4. Load caches and encode missing perturbed texts
    # -----------------------------------------------------------------

    emb_m = load_cache_map("minilm")

    encode_missing(
        emb_m,
        needed_texts,
        "all-MiniLM-L6-v2",
        "MiniLM",
        batch_size=256,
    )

    validate_required_texts(
        emb_m,
        needed_texts,
        "MiniLM",
    )

    emb_b = load_cache_map("bge")

    encode_missing(
        emb_b,
        needed_texts,
        "BAAI/bge-small-en-v1.5",
        "BGE",
        batch_size=128,
    )

    validate_required_texts(
        emb_b,
        needed_texts,
        "BGE",
    )

    # -----------------------------------------------------------------
    # 5. Score original, shared-removed and placebo trials
    # -----------------------------------------------------------------

    records_m = []
    records_b = []

    for idx, item in enumerate(eligible):

        p = item["project"]

        core = p["core_project_num"]
        cutoff_fy = p["cutoff_fy"]
        anchor = p["anchor_user_id"]

        anchor_idx = u2i[anchor]

        targets = p["collaborator_user_ids"]

        target_set = {
            u2i[t]
            for t in targets
        }

        own_ids = set(p["pi_ids"])

        q_text = item["q_text"]

        shared_by_target = item["shared_by_target"]
        shared_union = item["shared_union"]

        # -------------------------------------------------------------
        # Candidate pool: preserved from the original evaluation
        # -------------------------------------------------------------

        cand_indices = [
            i
            for i, uid in enumerate(uids)
            if i != anchor_idx
            and profile_at(
                hist,
                uid,
                cutoff_fy,
                core,
            )
        ]

        cand_pos = {
            ci: pos
            for pos, ci in enumerate(cand_indices)
        }

        # Every target must be in the candidate pool.
        missing_targets = [
            t for t in targets
            if u2i[t] not in cand_pos
        ]

        if missing_targets:
            raise ValueError(
                f"Targets missing from candidate pool for "
                f"core {core}: {missing_targets}"
            )

        # -------------------------------------------------------------
        # Original candidate representations
        # -------------------------------------------------------------

        d_orig = []
        s_orig = []

        for ci in cand_indices:

            uid = uids[ci]

            if uid in own_ids:

                grant_list = profile_at(
                    hist,
                    uid,
                    cutoff_fy,
                    core,
                )

            else:

                grant_list = [
                    g
                    for g in hist[uid]
                    if int(g["fiscal_year"]) < cutoff_fy
                ]

            d_text, s_text = build_dom_skills(
                grant_list
            )

            d_orig.append(d_text)
            s_orig.append(s_text)

        a_dom_orig, _ = build_dom_skills(
            profile_at(
                hist,
                anchor,
                cutoff_fy,
                core,
            )
        )

        a_dom_removed, _ = build_dom_skills(
            profile_at(
                hist,
                anchor,
                cutoff_fy,
                core,
                exclude_cores=shared_union,
            )
        )

        # -------------------------------------------------------------
        # Model-specific scoring
        # -------------------------------------------------------------

        def eval_model(
            emb_map: dict[str, np.ndarray],
        ) -> dict:

            qv = emb_map[q_text]

            av_orig = emb_map[a_dom_orig]
            av_removed = emb_map[a_dom_removed]

            ed_orig = np.asarray(
                [
                    emb_map[t]
                    for t in d_orig
                ],
                dtype=np.float32,
            )

            es_orig = np.asarray(
                [
                    emb_map[t]
                    for t in s_orig
                ],
                dtype=np.float32,
            )

            # ---------------------------------------------------------
            # Original scores
            # ---------------------------------------------------------

            domain_orig = np.sqrt(
                bcos(ed_orig, av_orig)
            )

            skill_scores = bcos(
                es_orig,
                qv,
            )

            scores_orig = (
                DOM_WEIGHT * domain_orig
                + TASK_WEIGHT * skill_scores
            )

            mrr_orig = mrr_from_scores(
                scores_orig,
                cand_indices,
                target_set,
            )

            # ---------------------------------------------------------
            # Actual shared-core removal
            #
            # Anchor loses the union of shared cores.
            # Each affected target loses only its own shared cores.
            # Other candidates remain unchanged.
            # ---------------------------------------------------------

            domain_removed = np.sqrt(
                bcos(ed_orig, av_removed)
            )

            scores_removed = (
                DOM_WEIGHT * domain_removed
                + TASK_WEIGHT * skill_scores
            )

            for t, shared_cores in shared_by_target.items():

                pos = cand_pos[u2i[t]]

                target_removed_profile = profile_at(
                    hist,
                    t,
                    cutoff_fy,
                    core,
                    exclude_cores=shared_cores,
                )

                td, ts = build_dom_skills(
                    target_removed_profile
                )

                target_domain_score = math.sqrt(
                    float(
                        bcos(
                            emb_map[td][None, :],
                            av_removed,
                        )[0]
                    )
                )

                target_skill_score = float(
                    bcos(
                        emb_map[ts][None, :],
                        qv,
                    )[0]
                )

                scores_removed[pos] = (
                    DOM_WEIGHT * target_domain_score
                    + TASK_WEIGHT * target_skill_score
                )

            mrr_removed = mrr_from_scores(
                scores_removed,
                cand_indices,
                target_set,
            )

            # ---------------------------------------------------------
            # Matched-count placebo trials
            #
            # Both anchor and affected targets are perturbed.
            # Number of removed cores matches actual removal.
            # ---------------------------------------------------------

            placebo_mrrs = np.empty(
                N_PLACEBO_TRIALS,
                dtype=np.float64,
            )

            for ti, (
                anchor_dom_placebo,
                target_texts_placebo,
            ) in enumerate(item["trial_specs"]):

                av_placebo = emb_map[
                    anchor_dom_placebo
                ]

                domain_placebo = np.sqrt(
                    bcos(
                        ed_orig,
                        av_placebo,
                    )
                )

                scores_placebo = (
                    DOM_WEIGHT * domain_placebo
                    + TASK_WEIGHT * skill_scores
                )

                for t, (td_p, ts_p) in target_texts_placebo.items():

                    pos = cand_pos[u2i[t]]

                    target_domain_score = math.sqrt(
                        float(
                            bcos(
                                emb_map[td_p][None, :],
                                av_placebo,
                            )[0]
                        )
                    )

                    target_skill_score = float(
                        bcos(
                            emb_map[ts_p][None, :],
                            qv,
                        )[0]
                    )

                    scores_placebo[pos] = (
                        DOM_WEIGHT * target_domain_score
                        + TASK_WEIGHT * target_skill_score
                    )

                placebo_mrrs[ti] = mrr_from_scores(
                    scores_placebo,
                    cand_indices,
                    target_set,
                )

            placebo_mean = float(
                placebo_mrrs.mean()
            )

            placebo_sd = float(
                placebo_mrrs.std(ddof=1)
            )

            placebo_se = (
                placebo_sd
                / math.sqrt(N_PLACEBO_TRIALS)
            )

            return {
                "core": core,
                "anchor": anchor,
                "original": mrr_orig,
                "removed": mrr_removed,
                "placebo": placebo_mean,
                "placebo_sd": placebo_sd,
                "placebo_se": placebo_se,
            }

        records_m.append(
            eval_model(emb_m)
        )

        records_b.append(
            eval_model(emb_b)
        )

        if (
            (idx + 1) % 25 == 0
            or (idx + 1) == len(eligible)
        ):

            print(
                f"  Scored {idx + 1}/{len(eligible)} "
                f"matched projects",
                flush=True,
            )

    # -----------------------------------------------------------------
    # 6. Final reports
    # -----------------------------------------------------------------

    print("\n" + "=" * 72)
    print("FINAL RESULTS")
    print("=" * 72)

    report_model_placebo(
        "const_MiniLM",
        records_m,
    )

    report_model_placebo(
        "const_BGE",
        records_b,
    )


if __name__ == "__main__":
    main()
