import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from bench.eval_utils import tie_aware_mrr


DATA = Path("bench/data")

N_PLACEBO_TRIALS = 1_000
N_CLUSTER_BOOT = 10_000
RANDOM_SEED = 42

BM25_K1 = 1.5
BM25_B = 0.75

STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "over", "under", "using", "based", "study", "project", "summary",
    "grant", "nih", "research", "aim", "aims", "specific", "data", "analysis",
    "of", "in", "to", "a", "an", "on", "by", "as", "at", "is", "be", "or",
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tok(s: str) -> list[str]:
    return [
        w for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    ]


def profile_at(
    hist: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    core_num: str,
    exclude_cores: set[str] | None = None,
) -> list[dict]:
    excluded = exclude_cores or set()
    return [
        g for g in hist.get(uid, [])
        if int(g["fiscal_year"]) < cutoff_fy
        and g["core_project_num"] != core_num
        and g["core_project_num"] not in excluded
    ]


def build_full_text(grants: list[dict]) -> str:
    dom = " | ".join(dict.fromkeys(g["title"] for g in grants if g.get("title")))
    skills = " ".join(dict.fromkeys(g["terms"] for g in grants if g.get("terms")))[:4000]
    return f"{dom} {skills}".strip()


def prior_ids_at(hist: dict[str, list[dict]], uid: str, cutoff_fy: int, core_num: str) -> set[str]:
    return {
        pid
        for g in profile_at(hist, uid, cutoff_fy, core_num)
        for pid in g.get("pi_ids", [])
        if pid != uid
    }


def bm25_scores(q_toks: list[str], docs: list[list[str]]) -> np.ndarray:
    n = len(docs)
    if not q_toks or n == 0:
        return np.zeros(n, dtype=np.float64)
    tfs = [Counter(d) for d in docs]
    df = Counter(w for tf in tfs for w in tf)
    avgdl = float(np.mean([len(d) for d in docs])) or 1.0
    sc = np.zeros(n, dtype=np.float64)
    for pos, tf in enumerate(tfs):
        dl = len(docs[pos])
        score = 0.0
        for w in q_toks:
            if w not in tf:
                continue
            idf = math.log(1.0 + (n - df[w] + 0.5) / (df[w] + 0.5))
            score += idf * (tf[w] * (BM25_K1 + 1.0)) / (
                tf[w] + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / avgdl)
            )
        sc[pos] = score
    return sc


def mrr_from_scores(scores: np.ndarray, cand_indices: list[int], target_set: set[int]) -> float:
    tpos = [pos for pos, ci in enumerate(cand_indices) if ci in target_set]
    return float(tie_aware_mrr(scores, tpos)[0]) if tpos else 0.0


def main() -> None:
    raw_projects = load_jsonl(DATA / "nih_v3_projects.jsonl")
    raw_histories = load_jsonl(DATA / "nih_v3_pi_history.jsonl")
    hist = {r["user_id"]: r["history"] for r in raw_histories}
    uids = sorted(hist)
    u2i = {u: i for i, u in enumerate(uids)}

    rng = np.random.default_rng(RANDOM_SEED)
    records = []

    for p in raw_projects:
        core = p["core_project_num"]
        anchor = p["anchor_user_id"]
        targets = p["collaborator_user_ids"]
        pi_ids = p["pi_ids"]
        if anchor not in hist or not targets or any(t not in hist for t in targets):
            continue

        rep_fy = int(p.get("representative_fiscal_year", p["fiscal_year"]))
        project_fys = [
            int(g["fiscal_year"])
            for u in pi_ids
            for g in hist.get(u, [])
            if g["core_project_num"] == core
        ]
        cutoff_fy = min([rep_fy] + project_fys) if project_fys else rep_fy

        a_prof = profile_at(hist, anchor, cutoff_fy, core)
        if not a_prof or not all(profile_at(hist, t, cutoff_fy, core) for t in targets):
            continue
        if not any(t in prior_ids_at(hist, anchor, cutoff_fy, core) for t in targets):
            continue

        a_cores = {g["core_project_num"] for g in a_prof}
        shared_by_t, nonshared_by_t = {}, {}
        for t in targets:
            t_cores = {g["core_project_num"] for g in profile_at(hist, t, cutoff_fy, core)}
            sc = a_cores & t_cores
            if sc:
                shared_by_t[t] = sc
                nonshared_by_t[t] = sorted(t_cores - a_cores)

        if not shared_by_t:
            continue
        if not all(len(nonshared_by_t[t]) >= len(shared_by_t[t]) for t in shared_by_t):
            continue

        # Joint anchor-and-target eligibility constraint (matches n=95 in 02d)
        shared_union = set().union(*shared_by_t.values())
        anchor_nonshared = sorted(a_cores - shared_union)
        if len(anchor_nonshared) < len(shared_union):
            continue

        ai = u2i[anchor]
        tgt = {u2i[t] for t in targets}
        own = set(pi_ids)
        cidx = [i for i, u in enumerate(uids) if i != ai and profile_at(hist, u, cutoff_fy, core)]
        cand_pos = {ci: pos for pos, ci in enumerate(cidx)}

        q_toks = tok((p.get("title", "") + " " + p.get("sanitized_desc", "")).strip())
        docs_o = []
        for ci in cidx:
            u = uids[ci]
            g_list = profile_at(hist, u, cutoff_fy, core) if u in own else [
                g for g in hist[u] if int(g["fiscal_year"]) < cutoff_fy
            ]
            docs_o.append(tok(build_full_text(g_list)))

        mrr_o = mrr_from_scores(bm25_scores(q_toks, docs_o), cidx, tgt)

        # Shared-core removed
        docs_r = list(docs_o)
        for t, sc_set in shared_by_t.items():
            pos = cand_pos[u2i[t]]
            docs_r[pos] = tok(build_full_text(profile_at(hist, t, cutoff_fy, core, exclude_cores=sc_set)))
        mrr_r = mrr_from_scores(bm25_scores(q_toks, docs_r), cidx, tgt)

        # Placebo trials
        p_trials = np.empty(N_PLACEBO_TRIALS, dtype=np.float64)
        for ti in range(N_PLACEBO_TRIALS):
            docs_p = list(docs_o)
            for t, sc_set in shared_by_t.items():
                drop = set(rng.choice(nonshared_by_t[t], size=len(sc_set), replace=False).tolist())
                pos = cand_pos[u2i[t]]
                docs_p[pos] = tok(build_full_text(profile_at(hist, t, cutoff_fy, core, exclude_cores=drop)))
            p_trials[ti] = mrr_from_scores(bm25_scores(q_toks, docs_p), cidx, tgt)

        p_mean = float(p_trials.mean())
        p_sd = float(p_trials.std(ddof=1))
        p_se = p_sd / math.sqrt(N_PLACEBO_TRIALS)
        records.append({
            "anchor": anchor,
            "original": mrr_o,
            "removed": mrr_r,
            "placebo": p_mean,
            "placebo_sd": p_sd,
            "placebo_se": p_se,
        })

    orig = np.array([r["original"] for r in records], dtype=float)
    removed = np.array([r["removed"] for r in records], dtype=float)
    placebo = np.array([r["placebo"] for r in records], dtype=float)
    placebo_sd = np.array([r["placebo_sd"] for r in records], dtype=float)
    placebo_se = np.array([r["placebo_se"] for r in records], dtype=float)
    diffs = removed - placebo

    by_anchor: dict[str, list[float]] = {}
    for d, r in zip(diffs, records):
        by_anchor.setdefault(r["anchor"], []).append(float(d))
    clusters = [np.asarray(vs, dtype=float) for vs in by_anchor.values()]

    rng_boot = np.random.default_rng(RANDOM_SEED + 1)
    boot = np.empty(N_CLUSTER_BOOT, dtype=np.float64)
    n_c = len(clusters)
    for b in range(N_CLUSTER_BOOT):
        draw = rng_boot.integers(0, n_c, size=n_c)
        boot[b] = np.concatenate([clusters[i] for i in draw]).mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])

    print(f"\n=== bm25 (MATCHED n={len(records)}, {len(clusters)} anchors — JOINT SUBSET) ===")
    print(f"  Original MRR:                  {orig.mean():.4f}")
    print(f"  Shared-core removed MRR:       {removed.mean():.4f} (change {(removed - orig).mean():+.4f})")
    print(f"  Placebo MRR ({N_PLACEBO_TRIALS} trials):     {placebo.mean():.4f} (change {(placebo - orig).mean():+.4f})")
    print(f"  Mean placebo SD / MC SE:       {placebo_sd.mean():.5f} / {placebo_se.mean():.5f}")
    print(f"  Actual - Placebo contrast:     {diffs.mean():+.5f}")
    print(f"  95% anchor-clustered CI:       [{lo:+.5f}, {hi:+.5f}]")


if __name__ == "__main__":
    main()