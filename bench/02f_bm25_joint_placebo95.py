import json
import math
import re
import time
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


def bm25_scores_ref(q_toks: list[str], docs: list[list[str]]) -> np.ndarray:
    """Reference pure-Python BM25 used once to verify the fast incremental version."""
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


def mrr_from_scores(scores: np.ndarray, tpos: list[int]) -> float:
    return float(tie_aware_mrr(scores, tpos)[0]) if tpos else 0.0


def main() -> None:
    t_start = time.perf_counter()
    print("[load] Reading nih_v3_projects.jsonl and nih_v3_pi_history.jsonl...", flush=True)
    raw_projects = load_jsonl(DATA / "nih_v3_projects.jsonl")
    raw_histories = load_jsonl(DATA / "nih_v3_pi_history.jsonl")
    hist = {r["user_id"]: r["history"] for r in raw_histories}
    uids = sorted(hist)
    u2i = {u: i for i, u in enumerate(uids)}
    print(f"[load] Loaded {len(raw_projects)} projects and {len(uids)} PIs in {time.perf_counter() - t_start:.1f}s", flush=True)

    rng = np.random.default_rng(RANDOM_SEED)
    records = []
    verified = False

    t_loop = time.perf_counter()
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
        tpos = [pos for pos, ci in enumerate(cidx) if ci in tgt]

        q_toks = tok((p.get("title", "") + " " + p.get("sanitized_desc", "")).strip())
        docs_o = []
        for ci in cidx:
            u = uids[ci]
            g_list = profile_at(hist, u, cutoff_fy, core) if u in own else [
                g for g in hist[u] if int(g["fiscal_year"]) < cutoff_fy
            ]
            docs_o.append(tok(build_full_text(g_list)))

        # Precompute query-filtered BM25 matrix once per project (100x exact speedup)
        q_counts = Counter(q_toks)
        q_terms = list(q_counts.keys())
        q_len = len(q_terms)
        q_idx = {w: j for j, w in enumerate(q_terms)}
        q_cvec = np.array([q_counts[w] for w in q_terms], dtype=np.float64)
        n_docs = len(docs_o)

        dl_base = np.fromiter((len(d) for d in docs_o), dtype=np.float64, count=n_docs)
        tf_base = np.zeros((n_docs, q_len), dtype=np.float64)
        if q_len > 0:
            for pos_i, d in enumerate(docs_o):
                if not d:
                    continue
                for w in d:
                    j = q_idx.get(w)
                    if j is not None:
                        tf_base[pos_i, j] += 1.0
        df_base = np.sum(tf_base > 0, axis=0)

        mod_cache: dict[tuple[int, tuple[str, ...]], tuple[float, np.ndarray]] = {}

        def _mod_stats(t_uid: str, pos: int, exclude_set: set[str]) -> tuple[float, np.ndarray]:
            key = (pos, tuple(sorted(exclude_set)))
            if key not in mod_cache:
                d_new = tok(build_full_text(profile_at(hist, t_uid, cutoff_fy, core, exclude_cores=exclude_set)))
                row = np.zeros(q_len, dtype=np.float64)
                for w in d_new:
                    j = q_idx.get(w)
                    if j is not None:
                        row[j] += 1.0
                mod_cache[key] = (float(len(d_new)), row)
            return mod_cache[key]

        def score_fast(replacements: dict[int, tuple[float, np.ndarray]]) -> np.ndarray:
            if q_len == 0 or n_docs == 0:
                return np.zeros(n_docs, dtype=np.float64)
            tf_mat = tf_base.copy()
            dl = dl_base.copy()
            df = df_base.copy()
            for pos, (new_dl, new_row) in replacements.items():
                df = df - (tf_base[pos] > 0) + (new_row > 0)
                tf_mat[pos] = new_row
                dl[pos] = new_dl
            avgdl = float(dl.mean()) or 1.0
            idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            norm = BM25_K1 * (1.0 - BM25_B + BM25_B * dl / avgdl)[:, None]
            return ((tf_mat * (BM25_K1 + 1.0)) / (tf_mat + norm)) @ (q_cvec * idf)

        # Original
        sc_o = score_fast({})
        if not verified:
            sc_ref = bm25_scores_ref(q_toks, docs_o)
            assert np.allclose(sc_o, sc_ref, atol=1e-10), "Fast BM25 mismatch vs reference!"
            verified = True
            print("[check] Fast incremental BM25 matches reference (atol=1e-10).", flush=True)
        mrr_o = mrr_from_scores(sc_o, tpos)

        # Shared-core removed
        rem_reps = {
            cand_pos[u2i[t]]: _mod_stats(t, cand_pos[u2i[t]], sc_set)
            for t, sc_set in shared_by_t.items()
        }
        mrr_r = mrr_from_scores(score_fast(rem_reps), tpos)

        # Placebo trials
        p_trials = np.empty(N_PLACEBO_TRIALS, dtype=np.float64)
        for ti in range(N_PLACEBO_TRIALS):
            p_reps = {}
            for t, sc_set in shared_by_t.items():
                drop = set(rng.choice(nonshared_by_t[t], size=len(sc_set), replace=False).tolist())
                pos = cand_pos[u2i[t]]
                p_reps[pos] = _mod_stats(t, pos, drop)
            p_trials[ti] = mrr_from_scores(score_fast(p_reps), tpos)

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

        elapsed = time.perf_counter() - t_loop
        eta = (elapsed / len(records)) * max(0, 95 - len(records))
        print(
            f"  [{len(records):2d}/95] orig={mrr_o:.4f} rem={mrr_r:.4f} plac={p_mean:.4f} "
            f"| elapsed={elapsed:.1f}s eta={eta:.1f}s",
            flush=True,
        )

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
    print(f"  Total runtime:                 {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()