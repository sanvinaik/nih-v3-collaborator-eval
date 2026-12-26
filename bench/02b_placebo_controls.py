
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from bench.eval_utils import tie_aware_mrr


DATA = Path("bench/data")

N_PLACEBO_TRIALS = 1000
N_CLUSTER_BOOT = 10000
RANDOM_SEED = 42

BM25_K1 = 1.5
BM25_B = 0.75

VERIFY_OPTIMIZED_BM25 = True
BM25_VERIFY_ATOL = 1e-10

STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was",
    "were", "into", "over", "under", "using", "based", "study",
    "project", "summary", "grant", "nih", "research", "aim", "aims",
    "specific", "data", "analysis", "of", "in", "to", "a", "an",
    "on", "by", "as", "at", "is", "be", "or",
}


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file and reject malformed records."""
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
    """Tokenize text using the study's fixed preprocessing rules."""
    return [
        w
        for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    ]


def profile_at(
    hist_by_uid: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    query_core: str,
    exclude_cores: set[str] | None = None,
) -> list[dict]:
    """
    Construct a temporally valid investigator profile.

    Excludes:
      - Grants in the query fiscal year or later.
      - The query core project.
      - Any explicitly supplied grant cores.
    """
    excluded = exclude_cores or set()
    out = []

    for h in hist_by_uid.get(uid, []):
        core = h["core_project_num"]
        fy = int(h["fiscal_year"])

        if fy >= cutoff_fy or core == query_core:
            continue

        if core in excluded:
            continue

        out.append(h)

    return out


def build_profile_text(grants: list[dict]) -> str:
    """Build a deterministic profile from historical grant records."""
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
    )[:4000]

    return f"{titles} {terms}".strip()


def prior_co_pi_ids_at(
    hist_by_uid: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    query_core: str,
) -> set[str]:
    """Return historical co-PIs using only grants before the cutoff."""
    out = set()

    for grant in profile_at(
        hist_by_uid, uid, cutoff_fy, query_core
    ):
        for pid in grant.get("pi_ids", []):
            if pid != uid:
                out.add(pid)

    return out


def bm25_scores(
    query_text: str,
    docs: list[list[str]],
) -> np.ndarray:
    """Reference BM25 implementation."""
    q = tok(query_text)
    n = len(docs)

    if not q or n == 0:
        return np.zeros(n, dtype=np.float64)

    q_counts = Counter(q)
    q_terms = list(q_counts.keys())

    dl = np.fromiter(
        (len(d) for d in docs),
        dtype=np.float64,
        count=n,
    )

    avgdl = float(dl.mean()) or 1.0

    tf_mat = np.zeros(
        (n, len(q_terms)),
        dtype=np.float64,
    )

    for pos, doc in enumerate(docs):
        if not doc:
            continue

        counts = Counter(w for w in doc if w in q_counts)

        for j, word in enumerate(q_terms):
            tf_mat[pos, j] = counts.get(word, 0)

    df = np.sum(tf_mat > 0, axis=0)

    idf = np.log(
        1.0 + (n - df + 0.5) / (df + 0.5)
    )

    q_mult = np.array(
        [q_counts[w] for w in q_terms],
        dtype=np.float64,
    ) * idf

    norm = BM25_K1 * (
        1.0 - BM25_B + BM25_B * dl / avgdl
    )[:, None]

    scores = (
        (tf_mat * (BM25_K1 + 1.0))
        / (tf_mat + norm)
    ) @ q_mult

    return scores


def build_bm25_state(
    query_text: str,
    docs: list[list[str]],
) -> dict:
    """
    Precompute query-filtered BM25 statistics.

    Only query terms are retained in the TF matrix. This allows
    efficient recomputation when individual candidate profiles change.
    """
    q = tok(query_text)
    q_counts = Counter(q)
    q_terms = list(q_counts.keys())

    n_docs = len(docs)
    q_len = len(q_terms)

    dl = np.fromiter(
        (len(d) for d in docs),
        dtype=np.float64,
        count=n_docs,
    )

    tf = np.zeros(
        (n_docs, q_len),
        dtype=np.float64,
    )

    q_idx = {
        word: j
        for j, word in enumerate(q_terms)
    }

    for pos, doc in enumerate(docs):
        for word in doc:
            j = q_idx.get(word)

            if j is not None:
                tf[pos, j] += 1.0

    df = np.sum(tf > 0, axis=0)

    q_counts_vec = np.array(
        [q_counts[w] for w in q_terms],
        dtype=np.float64,
    )

    return {
        "n_docs": n_docs,
        "q_len": q_len,
        "tf": tf,
        "dl": dl,
        "df": df,
        "q_counts": q_counts_vec,
    }


def bm25_scores_from_state(
    state: dict,
    replacements: dict[int, tuple[float, np.ndarray]] | None = None,
) -> np.ndarray:
    """
    Recompute BM25 after replacing selected document profiles.

    replacements:
        {
            document_position: (new_document_length, new_query_tf_row)
        }
    """
    n_docs = state["n_docs"]
    q_len = state["q_len"]

    if n_docs == 0 or q_len == 0:
        return np.zeros(n_docs, dtype=np.float64)

    tf = state["tf"].copy()
    dl = state["dl"].copy()
    df = state["df"].copy()

    if replacements:
        for pos, (new_dl, new_row) in replacements.items():
            if pos < 0 or pos >= n_docs:
                raise IndexError(
                    "Replacement position outside document array"
                )

            if new_row.shape != (q_len,):
                raise ValueError(
                    "Replacement TF row has incorrect shape"
                )

            old_present = tf[pos] > 0
            new_present = new_row > 0

            df = (
                df
                - old_present.astype(np.float64)
                + new_present.astype(np.float64)
            )

            tf[pos] = new_row
            dl[pos] = new_dl

    avgdl = float(dl.mean()) or 1.0

    idf = np.log(
        1.0 + (n_docs - df + 0.5) / (df + 0.5)
    )

    norm = BM25_K1 * (
        1.0 - BM25_B + BM25_B * dl / avgdl
    )[:, None]

    scores = (
        (tf * (BM25_K1 + 1.0))
        / (tf + norm)
    ) @ (state["q_counts"] * idf)

    return scores


def mrr_from_scores(
    scores: np.ndarray,
    cand_indices: list[int],
    target_set: set[int],
) -> float:
    """Calculate tie-aware MRR over the candidate ranking."""
    target_positions = [
        pos
        for pos, candidate_idx in enumerate(cand_indices)
        if candidate_idx in target_set
    ]

    if not target_positions:
        return 0.0

    return tie_aware_mrr(scores, target_positions)[0]


def make_replacement(
    doc: list[str],
    query_index: dict[str, int],
    query_length: int,
) -> tuple[float, np.ndarray]:
    """Convert a modified document into a query-filtered TF row."""
    row = np.zeros(query_length, dtype=np.float64)

    for word in doc:
        j = query_index.get(word)

        if j is not None:
            row[j] += 1.0

    return float(len(doc)), row


def summarize_results(
    name: str,
    records: list[dict],
    prior_tie: bool | None = True,
) -> None:
    """
    Print removal and placebo summaries.

    prior_tie:
        True  -> prior-tie projects only
        False -> no-prior-tie projects only
        None  -> all projects
    """
    if prior_tie is None:
        selected = records
    else:
        selected = [
            r for r in records
            if r["prior_tie"] == prior_tie
        ]

    print(f"\n{name}: n = {len(selected)}")

    if not selected:
        print("  No observations available.")
        return

    original = np.array(
        [r["original"] for r in selected],
        dtype=float,
    )

    removed = np.array(
        [r["removed"] for r in selected],
        dtype=float,
    )

    print(f"  Original MRR:        {original.mean():.4f}")
    print(f"  Shared-core removed: {removed.mean():.4f}")
    print(f"  Mean change:         {(removed - original).mean():+.4f}")

    placebo_records = [
        r for r in selected
        if r.get("placebo") is not None
    ]

    if placebo_records:
        placebo = np.array(
            [r["placebo"] for r in placebo_records],
            dtype=float,
        )

        placebo_sd = np.array(
            [r["placebo_sd"] for r in placebo_records],
            dtype=float,
        )

        placebo_se = np.array(
            [r["placebo_se"] for r in placebo_records],
            dtype=float,
        )

        placebo_original = np.array(
            [r["original"] for r in placebo_records],
            dtype=float,
        )

        print(
            f"  Placebo MRR:         {placebo.mean():.4f}"
        )
        print(
            "  Placebo change:      "
            f"{(placebo - placebo_original).mean():+.4f}"
        )
        print(
            f"  Mean placebo SD:     {placebo_sd.mean():.5f}"
        )
        print(
            f"  Mean placebo MC SE:  {placebo_se.mean():.5f}"
        )
        print(
            f"  Placebo subset n:    {len(placebo_records)}"
        )


def report_actual_vs_placebo(
    records: list[dict],
    n_boot: int = N_CLUSTER_BOOT,
) -> None:
    """
    Compare actual shared-core removal with matched-count placebo removal.

    Per project:
        D = MRR_after_actual_removal - MRR_after_placebo_removal

    Negative D means actual shared-core removal produces a lower MRR
    than removing the same number of non-shared historical cores.

    Confidence intervals resample anchors as clusters.
    """
    selected = [
        r for r in records
        if r["prior_tie"] and r.get("placebo") is not None
    ]

    print("\nACTUAL REMOVAL VS MATCHED PLACEBO — PRIOR-TIE PROJECTS")
    print("-" * 65)

    if not selected:
        print("  No matched prior-tie observations available.")
        return

    differences = np.array(
        [
            r["removed"] - r["placebo"]
            for r in selected
        ],
        dtype=float,
    )

    anchors = [
        r["anchor"]
        for r in selected
    ]

    print("  Matched projects:", len(selected))
    print("  Unique anchors:", len(set(anchors)))
    print(
        "  Mean actual-minus-placebo MRR:",
        f"{differences.mean():+.5f}",
    )

    by_anchor = {}

    for difference, anchor in zip(differences, anchors):
        by_anchor.setdefault(anchor, []).append(difference)

    clusters = [
        np.asarray(values, dtype=float)
        for values in by_anchor.values()
    ]

    if len(clusters) < 2:
        print(
            "  Clustered CI unavailable: fewer than two independent anchors."
        )
        return

    rng_boot = np.random.default_rng(RANDOM_SEED + 1)

    boot = np.empty(n_boot, dtype=np.float64)
    n_clusters = len(clusters)

    for b in range(n_boot):
        sampled = rng_boot.integers(
            0,
            n_clusters,
            size=n_clusters,
        )

        sampled_differences = np.concatenate(
            [clusters[i] for i in sampled]
        )

        boot[b] = sampled_differences.mean()

    ci_low, ci_high = np.percentile(
        boot,
        [2.5, 97.5],
    )

    print(
        f"  95% anchor-clustered bootstrap CI: "
        f"[{ci_low:+.5f}, {ci_high:+.5f}]"
    )

    print(
        "  Interpretation: negative values indicate a larger MRR "
        "reduction under actual shared-core removal than under "
        "matched-count placebo removal."
    )


def main():
    projects_path = DATA / "nih_v3_projects.jsonl"
    history_path = DATA / "nih_v3_pi_history.jsonl"

    raw_projects = load_jsonl(projects_path)
    raw_histories = load_jsonl(history_path)

    hist_by_uid = {}

    for record in raw_histories:
        uid = record["user_id"]

        if uid in hist_by_uid:
            raise ValueError(
                f"Duplicate investigator history record: {uid}"
            )

        hist_by_uid[uid] = record["history"]

    all_uids = sorted(hist_by_uid)
    u2i = {
        uid: i
        for i, uid in enumerate(all_uids)
    }

    # ---------------------------------------------------------
    # 1. Construct the evaluation set using true first FY.
    # ---------------------------------------------------------

    eval_projects = []

    for project in raw_projects:
        core = project["core_project_num"]

        pi_ids = project["pi_ids"]
        anchor = project["anchor_user_id"]
        targets = project["collaborator_user_ids"]

        if anchor not in hist_by_uid:
            continue

        if not targets or any(t not in hist_by_uid for t in targets):
            continue

        representative_fy = int(
            project.get(
                "representative_fiscal_year",
                project["fiscal_year"],
            )
        )

        project_fys = [
            int(h["fiscal_year"])
            for uid in pi_ids
            for h in hist_by_uid.get(uid, [])
            if h["core_project_num"] == core
        ]

        if not project_fys:
            raise ValueError(
                f"Project {core!r} has no matching grant history "
                "for any listed PI."
            )

        true_first_fy = min(
            [representative_fy] + project_fys
        )

        anchor_history = profile_at(
            hist_by_uid,
            anchor,
            true_first_fy,
            core,
        )

        if not anchor_history:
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

    n_projects = len(eval_projects)

    print("Evaluation projects:", n_projects)
    print("Investigators in history:", len(all_uids))

    if n_projects == 0:
        raise RuntimeError("No eligible evaluation projects found")

    # ---------------------------------------------------------
    # 2. Prepare queries and deterministic random generator.
    # ---------------------------------------------------------

    queries = [
        (
            project.get("title", "")
            + " "
            + project.get("sanitized_desc", "")
        ).strip()
        for project in eval_projects
    ]

    rng = np.random.default_rng(RANDOM_SEED)

    removal_records = []
    matched_records = []

    n_projects_with_shared = 0
    n_prior_projects_with_shared = 0
    n_no_prior_projects_with_shared = 0

    n_affected_targets = 0
    n_targets_emptied = 0
    n_placebo_ineligible_projects = 0

    # ---------------------------------------------------------
    # 3. Evaluate each project.
    # ---------------------------------------------------------

    for project_idx, project in enumerate(eval_projects):
        cutoff_fy = project["cutoff_fy"]
        query_core = project["core_project_num"]

        anchor = project["anchor_user_id"]
        anchor_idx = u2i[anchor]

        targets = {
            u2i[t]
            for t in project["collaborator_user_ids"]
        }

        # Candidate pool: investigators with at least one valid
        # historical grant before the cutoff, excluding the anchor.
        candidate_indices = [
            i
            for i, uid in enumerate(all_uids)
            if i != anchor_idx
            and profile_at(
                hist_by_uid,
                uid,
                cutoff_fy,
                query_core,
            )
        ]

        candidate_positions = {
            candidate_idx: pos
            for pos, candidate_idx in enumerate(candidate_indices)
        }

        missing_targets = targets - set(candidate_indices)

        if missing_targets:
            raise AssertionError(
                f"Project {query_core}: target(s) missing from candidate pool: "
                f"{missing_targets}"
            )

        prior_ids = prior_co_pi_ids_at(
            hist_by_uid,
            anchor,
            cutoff_fy,
            query_core,
        )

        prior_tie = any(
            all_uids[t] in prior_ids
            for t in targets
        )

        anchor_cores = {
            g["core_project_num"]
            for g in profile_at(
                hist_by_uid,
                anchor,
                cutoff_fy,
                query_core,
            )
        }

        # Build candidate profiles consistently using profile_at.
        original_docs = [
            tok(
                build_profile_text(
                    profile_at(
                        hist_by_uid,
                        all_uids[candidate_idx],
                        cutoff_fy,
                        query_core,
                    )
                )
            )
            for candidate_idx in candidate_indices
        ]

        if len(candidate_indices) != len(original_docs):
            raise AssertionError("Candidate/profile count mismatch")

        query_text = queries[project_idx]

        original_scores = bm25_scores(
            query_text,
            original_docs,
        )

        original_mrr = mrr_from_scores(
            original_scores,
            candidate_indices,
            targets,
        )

        # -----------------------------------------------------
        # Identify target-specific shared historical grant cores.
        # -----------------------------------------------------

        shared = {}

        for candidate_idx in targets:
            pos = candidate_positions[candidate_idx]
            uid = all_uids[candidate_idx]

            target_cores = {
                g["core_project_num"]
                for g in profile_at(
                    hist_by_uid,
                    uid,
                    cutoff_fy,
                    query_core,
                )
            }

            shared_cores = target_cores & anchor_cores

            if shared_cores:
                nonshared_cores = target_cores - anchor_cores

                shared[pos] = (
                    shared_cores,
                    sorted(nonshared_cores),
                )

        if not shared:
            continue

        n_projects_with_shared += 1

        if prior_tie:
            n_prior_projects_with_shared += 1
        else:
            n_no_prior_projects_with_shared += 1

        # A target is emptied if all of its historical grant cores
        # are shared with the anchor and therefore removed.
        for shared_cores, nonshared_cores in shared.values():
            n_affected_targets += 1

            if not nonshared_cores:
                n_targets_emptied += 1

        # -----------------------------------------------------
        # Build optimized BM25 state for this project.
        # -----------------------------------------------------

        state = build_bm25_state(
            query_text,
            original_docs,
        )

        q_toks = tok(query_text)
        q_counts = Counter(q_toks)
        q_terms = list(q_counts.keys())

        query_index = {
            word: j
            for j, word in enumerate(q_terms)
        }

        # Cache modified profile representations.
        modified_profile_cache = {}

        def get_modified_profile(
            pos: int,
            excluded_cores: set[str],
        ):
            cache_key = (
                pos,
                tuple(sorted(excluded_cores)),
            )

            if cache_key not in modified_profile_cache:
                uid = all_uids[candidate_indices[pos]]

                modified_grants = profile_at(
                    hist_by_uid,
                    uid,
                    cutoff_fy,
                    query_core,
                    exclude_cores=excluded_cores,
                )

                modified_doc = tok(
                    build_profile_text(modified_grants)
                )

                modified_profile_cache[cache_key] = make_replacement(
                    modified_doc,
                    query_index,
                    len(q_terms),
                )

            return modified_profile_cache[cache_key]

        def calculate_modified_mrr(
            drop_cores: dict[int, set[str]],
        ) -> float:
            replacements = {
                pos: get_modified_profile(pos, cores)
                for pos, cores in drop_cores.items()
            }

            modified_scores = bm25_scores_from_state(
                state,
                replacements,
            )

            return mrr_from_scores(
                modified_scores,
                candidate_indices,
                targets,
            )

        # -----------------------------------------------------
        # 4. Actual shared-core removal.
        # -----------------------------------------------------

        actual_removal = {
            pos: shared_cores
            for pos, (shared_cores, _) in shared.items()
        }

        removed_mrr = calculate_modified_mrr(actual_removal)

        # Verify the optimized BM25 computation against a fresh
        # recomputation using the reference implementation.
        if VERIFY_OPTIMIZED_BM25:
            fresh_docs = list(original_docs)

            for pos, excluded_cores in actual_removal.items():
                uid = all_uids[candidate_indices[pos]]

                modified_grants = profile_at(
                    hist_by_uid,
                    uid,
                    cutoff_fy,
                    query_core,
                    exclude_cores=excluded_cores,
                )

                fresh_docs[pos] = tok(
                    build_profile_text(modified_grants)
                )

            fresh_scores = bm25_scores(
                query_text,
                fresh_docs,
            )

            optimized_scores = bm25_scores_from_state(
                state,
                {
                    pos: get_modified_profile(pos, cores)
                    for pos, cores in actual_removal.items()
                },
            )

            if not np.allclose(
                fresh_scores,
                optimized_scores,
                rtol=0.0,
                atol=BM25_VERIFY_ATOL,
            ):
                max_error = float(
                    np.max(np.abs(fresh_scores - optimized_scores))
                )

                raise AssertionError(
                    f"Optimized BM25 mismatch for project {query_core}; "
                    f"maximum absolute error = {max_error}"
                )

        removal_record = {
            "core": query_core,
            "anchor": anchor,
            "prior_tie": prior_tie,
            "original": original_mrr,
            "removed": removed_mrr,
        }

        removal_records.append(removal_record)

        # -----------------------------------------------------
        # 5. Matched placebo eligibility.
        # -----------------------------------------------------

        placebo_eligible = all(
            len(nonshared_cores) >= len(shared_cores)
            for shared_cores, nonshared_cores in shared.values()
        )

        if not placebo_eligible:
            n_placebo_ineligible_projects += 1

            if (project_idx + 1) % 25 == 0:
                print(
                    f"Processed {project_idx + 1}/{n_projects} projects",
                    flush=True,
                )

            continue

        # -----------------------------------------------------
        # 6. Matched placebo trials.
        #
        # For each affected target, remove the same number of
        # non-shared cores as the number of shared cores removed
        # in the actual intervention.
        #
        # Sampling is without replacement within a target and
        # independently across targets and trials.
        # -----------------------------------------------------

        placebo_trials = np.empty(
            N_PLACEBO_TRIALS,
            dtype=np.float64,
        )

        for trial in range(N_PLACEBO_TRIALS):
            placebo_drop = {}

            for pos, (shared_cores, nonshared_cores) in shared.items():
                sampled_cores = rng.choice(
                    nonshared_cores,
                    size=len(shared_cores),
                    replace=False,
                )

                placebo_drop[pos] = set(sampled_cores.tolist())

            placebo_trials[trial] = calculate_modified_mrr(
                placebo_drop
            )

        placebo_mean = float(np.mean(placebo_trials))
        placebo_sd = float(np.std(placebo_trials, ddof=1))
        placebo_se = placebo_sd / math.sqrt(N_PLACEBO_TRIALS)

        matched_records.append({
            **removal_record,
            "placebo": placebo_mean,
            "placebo_sd": placebo_sd,
            "placebo_se": placebo_se,
            "n_trials": N_PLACEBO_TRIALS,
        })

        if (project_idx + 1) % 25 == 0:
            print(
                f"Processed {project_idx + 1}/{n_projects} projects "
                f"({len(removal_records)} with shared cores; "
                f"{len(matched_records)} placebo matched)",
                flush=True,
            )

    # ---------------------------------------------------------
    # 7. Report results.
    # ---------------------------------------------------------

    print("\n" + "=" * 65)
    print("SHARED-GRANT REMOVAL AND PLACEBO ANALYSIS")
    print("=" * 65)

    print("Evaluation projects:", n_projects)
    print("Investigators in history:", len(all_uids))

    print(
        "Projects with at least one shared core:",
        n_projects_with_shared,
    )
    print("  Prior-tie projects:", n_prior_projects_with_shared)
    print("  No-prior-tie projects:", n_no_prior_projects_with_shared)

    print("\nAffected target profiles:", n_affected_targets)
    print("Targets emptied by shared-core removal:", n_targets_emptied)

    if n_affected_targets:
        print(
            "  Empty-target proportion:",
            f"{n_targets_emptied / n_affected_targets:.2%}",
        )

    print("\nMatched placebo eligibility:")
    print("  Removal projects:", len(removal_records))
    print("  Placebo-matched projects:", len(matched_records))
    print("  Placebo-ineligible projects:", n_placebo_ineligible_projects)

    print("\nPlacebo trials per eligible project:", N_PLACEBO_TRIALS)

    summarize_results(
        "ALL PRIOR-TIE PROJECTS WITH SHARED CORES — REMOVAL ONLY",
        removal_records,
        prior_tie=True,
    )

    summarize_results(
        "PRIOR-TIE PROJECTS WITH MATCHED PLACEBO CONTROLS",
        matched_records,
        prior_tie=True,
    )

    summarize_results(
        "NO-PRIOR-TIE PROJECTS WITH SHARED CORES — DESCRIPTIVE",
        removal_records,
        prior_tie=False,
    )

    # Compare actual shared-core removal against matched-count placebo.
    report_actual_vs_placebo(matched_records)

    # Explicitly report the number of no-prior projects in the
    # matched subset. These are not part of the primary prior-tie
    # removal analysis.
    matched_no_prior = [
        r for r in matched_records
        if not r["prior_tie"]
    ]

    print(
        "\nNo-prior-tie projects in matched placebo subset:",
        len(matched_no_prior),
    )

    print("\nBM25 optimized-vs-reference verification:")
    print("  Enabled:", VERIFY_OPTIMIZED_BM25)
    print("  Absolute tolerance:", BM25_VERIFY_ATOL)

    print("\nBootstrap configuration:")
    print("  Anchor-clustered bootstrap replicates:", N_CLUSTER_BOOT)
    print("  Bootstrap seed:", RANDOM_SEED + 1)

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
