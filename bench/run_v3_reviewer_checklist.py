import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

DATA = Path("bench/data")
STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "over", "under", "using", "based", "study", "project", "summary",
    "grant", "nih", "research", "aim", "aims", "specific", "data", "analysis",
    "of", "in", "to", "a", "an", "on", "by", "as", "at", "is", "be", "or",
}


def tok(s: str) -> list[str]:
    return [
        w for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    ]


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def profile_at(hist_by_uid: dict[str, list[dict]], uid: str, cutoff_fy: int, query_core: str) -> list[dict]:
    return [
        h for h in hist_by_uid.get(uid, [])
        if int(h["fiscal_year"]) < cutoff_fy and h["core_project_num"] != query_core
    ]


def build_profile_texts(grants: list[dict]) -> tuple[str, str]:
    titles = " | ".join(dict.fromkeys(g["title"] for g in grants if g.get("title")))
    terms = " ".join(dict.fromkeys(g["terms"] for g in grants if g.get("terms")))
    return titles, terms[:4000]


def prior_co_pi_ids_at(hist_by_uid: dict[str, list[dict]], uid: str, cutoff_fy: int, query_core: str) -> set[str]:
    out = set()
    for g in profile_at(hist_by_uid, uid, cutoff_fy, query_core):
        for pid in g.get("pi_ids", []):
            if pid != uid:
                out.add(pid)
    return out


def expected_random_mrr(pool_size: int, n_rel: int) -> float:
    """Exact expected reciprocal rank of the first relevant item under uniform random ranking."""
    if pool_size <= 0 or n_rel <= 0:
        return 0.0
    n_rel = min(n_rel, pool_size)
    # P(first rel at rank r) = C(N-r, R-1) / C(N, R)
    # Computed via stable log-ratio
    total = 0.0
    log_denom = math.lgamma(pool_size + 1) - math.lgamma(n_rel + 1) - math.lgamma(pool_size - n_rel + 1)
    for r in range(1, pool_size - n_rel + 2):
        log_num = math.lgamma(pool_size - r + 1) - math.lgamma(n_rel) - math.lgamma(pool_size - r - n_rel + 2)
        total += (1.0 / r) * math.exp(log_num - log_denom)
    return total


def main() -> None:
    meta = json.loads((DATA / "nih_v3_meta.json").read_text(encoding="utf-8"))
    print("=== 1. SAMPLE CONSTRUCTION & EXCLUSION AUDIT (nih_v3_meta.json) ===")
    for k in [
        "dataset_complete", "total_search_appearances",
        "unique_multi_pi_project_year_records", "unique_core_projects",
        "multi_year_core_project_groups", "unique_investigators_fetched",
        "pi_retrieval_status_counts", "pi_record_status_counts",
        "exclusions_by_reason", "projects_saved_with_complete_valid_history",
        "projects_anchor_has_prior", "projects_all_pis_have_prior",
    ]:
        print(f"  {k}: {meta.get(k)}")

    raw_projects = [json.loads(l) for l in (DATA / "nih_v3_projects.jsonl").open(encoding="utf-8") if l.strip()]
    hist_by_uid = {
        json.loads(l)["user_id"]: json.loads(l)["history"]
        for l in (DATA / "nih_v3_pi_history.jsonl").open(encoding="utf-8")
        if l.strip()
    }
    all_uids = sorted(hist_by_uid.keys())
    u2i = {u: i for i, u in enumerate(all_uids)}

    eval_projects = []
    for p in raw_projects:
        cnum = p["core_project_num"]
        rep_fy = int(p.get("representative_fiscal_year", p["fiscal_year"]))
        fys = [int(h["fiscal_year"]) for u in p["pi_ids"] for h in hist_by_uid.get(u, []) if h["core_project_num"] == cnum]
        true_fy = min([rep_fy] + fys)
        if not profile_at(hist_by_uid, p["anchor_user_id"], true_fy, cnum):
            continue
        if not all(profile_at(hist_by_uid, t, true_fy, cnum) for t in p["collaborator_user_ids"]):
            continue
        # Validator assertions on the exact primary set
        for u in p["pi_ids"]:
            prof = profile_at(hist_by_uid, u, true_fy, cnum)
            assert all(h["core_project_num"] != cnum for h in prof)
            assert all(int(h["fiscal_year"]) < true_fy for h in prof)
        eval_projects.append({**p, "cutoff_fy": true_fy})

    n = len(eval_projects)
    anchor_counts = Counter(p["anchor_user_id"] for p in eval_projects)
    all_targets = [t for p in eval_projects for t in p["collaborator_user_ids"]]
    target_counts = Counter(all_targets)

    print(f"\n=== 2. CLUSTER & DEPENDENCE PROFILE (n={n} @ true_first_fy) ===")
    print(f"  Unique anchor PIs (clusters): {len(anchor_counts)}")
    vals = sorted(anchor_counts.values())
    print(f"  Projects per anchor PI: min={vals[0]}, median={vals[len(vals)//2]}, mean={np.mean(vals):.2f}, max={vals[-1]}")
    print(f"  Anchors with >=2 projects: {sum(1 for v in vals if v >= 2)}")
    print(f"  Unique target co-PIs: {len(target_counts)} (total target slots={len(all_targets)})")

    # Random baseline + prior_copi_lookup (exact expected MRR)
    rand_mrrs = []
    lookup_mrrs = []
    prior_flag = np.zeros(n, dtype=bool)
    for pi, p in enumerate(eval_projects):
        cy = p["cutoff_fy"]
        cnum = p["core_project_num"]
        a = p["anchor_user_id"]
        targets = set(p["collaborator_user_ids"])
        cands = [
            u for u in all_uids
            if u != a and any(int(h["fiscal_year"]) < cy and h["core_project_num"] != cnum for h in hist_by_uid[u])
        ]
        pool_n = len(cands)
        rand_mrrs.append(expected_random_mrr(pool_n, len(targets)))

        prior_ids = prior_co_pi_ids_at(hist_by_uid, a, cy, cnum) & set(cands)
        prior_hits = targets & prior_ids
        prior_flag[pi] = len(prior_hits) > 0
        if prior_hits:
            # Targets ranked uniformly inside the prior_co_pi_ids block
            lookup_mrrs.append(expected_random_mrr(len(prior_ids), len(prior_hits)))
        else:
            # Targets ranked uniformly after the prior_co_pi_ids block
            rem_pool = pool_n - len(prior_ids)
            rem_mrr = expected_random_mrr(rem_pool, len(targets))
            # Shift rank by len(prior_ids): approximate cleanly via exact sum
            total = 0.0
            k_rel = len(targets)
            log_d = math.lgamma(rem_pool + 1) - math.lgamma(k_rel + 1) - math.lgamma(rem_pool - k_rel + 1)
            for r in range(1, rem_pool - k_rel + 2):
                log_num = math.lgamma(rem_pool - r + 1) - math.lgamma(k_rel) - math.lgamma(rem_pool - r - k_rel + 2)
                total += (1.0 / (len(prior_ids) + r)) * math.exp(log_num - log_d)
            lookup_mrrs.append(total)

    rand_mrrs = np.array(rand_mrrs)
    lookup_mrrs = np.array(lookup_mrrs)
    print("\n=== 3. ANALYTICAL RANDOM & PRIOR-CO-PI LOOKUP BASELINES ===")
    print(f"  random_uniform    | Agg={rand_mrrs.mean():.4f} | Prior={rand_mrrs[prior_flag].mean():.4f} | NoPrior={rand_mrrs[~prior_flag].mean():.4f}")
    print(f"  prior_copi_lookup | Agg={lookup_mrrs.mean():.4f} | Prior={lookup_mrrs[prior_flag].mean():.4f} | NoPrior={lookup_mrrs[~prior_flag].mean():.4f}")

    # Same-fields dense query-to-profile baseline (text-deduplicated for speed)
    print("\n=== 4. SAME-FIELDS DENSE QUERY-TO-PROFILE BASELINE (MiniLM-L6) ===")
    unique_cutoffs = sorted({p["cutoff_fy"] for p in eval_projects})
    base_full_text = {}
    unique_texts = set()
    for cy in unique_cutoffs:
        for u in all_uids:
            grants = [h for h in hist_by_uid[u] if int(h["fiscal_year"]) < cy]
            dt, st = build_profile_texts(grants)
            ft = (dt + " " + st).strip()
            base_full_text[(u, cy)] = ft
            unique_texts.add(ft)
    q_texts = [(p.get("title", "") + " " + p.get("sanitized_desc", "")).strip() for p in eval_projects]
    unique_texts.update(q_texts)

    ut_list = sorted(unique_texts)
    t2i = {t: i for i, t in enumerate(ut_list)}
    enc = SentenceTransformer("all-MiniLM-L6-v2")
    print(f"  Encoding {len(ut_list)} unique texts with all-MiniLM-L6-v2...")
    mat = enc.encode(ut_list, batch_size=256, normalize_embeddings=True, show_progress_bar=True)

    qd_mrr = np.zeros(n)
    for pi, p in enumerate(eval_projects):
        cy = p["cutoff_fy"]
        cnum = p["core_project_num"]
        a = p["anchor_user_id"]
        ai = u2i[a]
        targets = {u2i[t] for t in p["collaborator_user_ids"]}
        cand_idx = [
            i for i, u in enumerate(all_uids)
            if i != ai and any(int(h["fiscal_year"]) < cy and h["core_project_num"] != cnum for h in hist_by_uid[u])
        ]
        # Build candidate matrix (override only the project's own PIs to exclude cnum)
        c_vecs = np.array([mat[t2i[base_full_text[(all_uids[i], cy)]]] for i in cand_idx])
        own_set = set(p["pi_ids"])
        for pos, ci in enumerate(cand_idx):
            u = all_uids[ci]
            if u in own_set:
                dt, st = build_profile_texts(profile_at(hist_by_uid, u, cy, cnum))
                ft = (dt + " " + st).strip()
                c_vecs[pos] = enc.encode([ft], normalize_embeddings=True, show_progress_bar=False)[0]
        qv = mat[t2i[q_texts[pi]]]
        sc = bcos(c_vecs, qv)
        order = np.argsort(-sc)
        rank = next((r for r, pos in enumerate(order, 1) if cand_idx[int(pos)] in targets), None)
        qd_mrr[pi] = 1.0 / rank if rank else 0.0

    print(f"  query_dense_full (MiniLM) | Agg={qd_mrr.mean():.4f} | Prior={qd_mrr[prior_flag].mean():.4f} | NoPrior={qd_mrr[~prior_flag].mean():.4f}")


if __name__ == "__main__":
    main()
