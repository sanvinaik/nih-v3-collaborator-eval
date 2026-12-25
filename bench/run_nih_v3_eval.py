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


def cluster_boot_mean_null(vec: np.ndarray, anchor_ids: list[str], n_boot: int = 10_000, seed: int = 42):
    """Percentile CI + null-centered anchor-PI-clustered bootstrap p-value."""
    rng = np.random.default_rng(seed)
    clusters = defaultdict(list)
    for i, a in enumerate(anchor_ids):
        clusters[a].append(i)
    keys = list(clusters.keys())
    n_c = len(keys)
    obs = float(np.mean(vec))
    vec_null = vec - obs
    boots = np.empty(n_boot, dtype=np.float64)
    boots_null = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = []
        for s in rng.integers(0, n_c, size=n_c):
            idx.extend(clusters[keys[s]])
        arr = np.array(idx, dtype=np.int64)
        boots[b] = float(np.mean(vec[arr]))
        boots_null[b] = float(np.mean(vec_null[arr]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float(np.mean(np.abs(boots_null) >= abs(obs)))
    return obs, float(lo), float(hi), p


def cluster_boot_diff_null(vec: np.ndarray, mask: np.ndarray, anchor_ids: list[str], n_boot: int = 10_000, seed: int = 42):
    """Percentile CI + null-centered anchor-PI-clustered bootstrap p-value for mean(vec[mask]) - mean(vec[~mask])."""
    rng = np.random.default_rng(seed)
    clusters = defaultdict(list)
    for i, a in enumerate(anchor_ids):
        clusters[a].append(i)
    keys = list(clusters.keys())
    n_c = len(keys)
    m1 = float(np.mean(vec[mask]))
    m0 = float(np.mean(vec[~mask]))
    obs = m1 - m0
    vec_null = vec.copy()
    vec_null[mask] -= m1
    vec_null[~mask] -= m0
    boots = []
    boots_null = []
    for _ in range(n_boot):
        idx = []
        for s in rng.integers(0, n_c, size=n_c):
            idx.extend(clusters[keys[s]])
        arr = np.array(idx, dtype=np.int64)
        hm = mask[arr]
        if hm.sum() == 0 or (~hm).sum() == 0:
            continue
        boots.append(float(np.mean(vec[arr][hm]) - np.mean(vec[arr][~hm])))
        boots_null.append(float(np.mean(vec_null[arr][hm]) - np.mean(vec_null[arr][~hm])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float(np.mean(np.abs(np.array(boots_null)) >= abs(obs)))
    return obs, float(lo), float(hi), p


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for r, idx in enumerate(order):
        val = (m - r) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def bm25_rank_mrr(query_text: str, docs: list[list[str]], cand_indices: list[int], target_set: set[int]) -> float:
    q = tok(query_text)
    if not q or not cand_indices:
        return 0.0
    sub_docs = [docs[i] for i in cand_indices]
    n = len(sub_docs)
    avgdl = float(np.mean([len(d) for d in sub_docs])) or 1.0
    df = Counter()
    tfs = [Counter(d) for d in sub_docs]
    for tf in tfs:
        for w in tf:
            df[w] += 1
    k1, b = 1.5, 0.75
    scores = np.zeros(n, dtype=np.float64)
    for pos, tf in enumerate(tfs):
        dl = len(sub_docs[pos])
        s = 0.0
        for w in q:
            if w not in tf:
                continue
            idf = math.log(1.0 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * (tf[w] * (k1 + 1.0)) / (tf[w] + k1 * (1.0 - b + b * dl / avgdl))
        scores[pos] = s
    order = np.argsort(-scores)
    for r, pos in enumerate(order, 1):
        if cand_indices[int(pos)] in target_set:
            return 1.0 / r
    return 0.0


def main() -> None:
    raw_projects = [json.loads(l) for l in (DATA / "nih_v3_projects.jsonl").open(encoding="utf-8") if l.strip()]
    hist_by_uid = {
        json.loads(l)["user_id"]: json.loads(l)["history"]
        for l in (DATA / "nih_v3_pi_history.jsonl").open(encoding="utf-8")
        if l.strip()
    }
    all_uids = sorted(hist_by_uid.keys())
    u2i = {u: i for i, u in enumerate(all_uids)}

    # Filter to primary set: true_first_fiscal_year where anchor + all target co-PIs have >= 1 prior grant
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
        eval_projects.append({**p, "cutoff_fy": true_fy})

    n_proj = len(eval_projects)
    print(f"[load] Primary eval set (all_pis_have_prior @ true_first_fy): n={n_proj} projects, {len(all_uids)} total investigators")

    # Precompute labels (prior_tie, title_overlap >= 0.50) and anchor IDs
    anchors = [p["anchor_user_id"] for p in eval_projects]
    prior_flag = np.zeros(n_proj, dtype=bool)
    ov_high = np.zeros(n_proj, dtype=bool)
    for pi, p in enumerate(eval_projects):
        cnum = p["core_project_num"]
        cutoff = p["cutoff_fy"]
        a = p["anchor_user_id"]
        prior_ids = prior_co_pi_ids_at(hist_by_uid, a, cutoff, cnum)
        prior_flag[pi] = any(t in prior_ids for t in p["collaborator_user_ids"])

        qt = set(tok(p.get("title", "")))
        if qt:
            max_ov = max(
                len(qt & set(tok(build_profile_texts(profile_at(hist_by_uid, t, cutoff, cnum))[0]))) / len(qt)
                for t in p["collaborator_user_ids"]
            )
        else:
            max_ov = 0.0
        ov_high[pi] = max_ov >= 0.50

    print(f"[labels] Prior NIH Co-PI: {int(prior_flag.sum())} | No Prior NIH Grant: {int((~prior_flag).sum())}")
    print(f"[labels] Title Overlap >= 0.50: {int(ov_high.sum())} | < 0.50: {int((~ov_high).sum())}")
    tp = int((prior_flag & ov_high).sum())
    fp = int(((~prior_flag) & ov_high).sum())
    fn = int((prior_flag & (~ov_high)).sum())
    print(f"[audit] Overlap>=0.50 vs PriorCoPI: Prec={tp/(tp+fp):.3f} ({tp}/{tp+fp}), Rec={tp/(tp+fn):.3f} ({tp}/{tp+fn})")

    # Build query-time profile text cache keyed by (uid, cutoff_fy)
    # Note: strictly excludes query_core inside the loop only for PIs on that query project
    unique_cutoffs = sorted({p["cutoff_fy"] for p in eval_projects})
    print(f"[cache] Unique cutoff years: {unique_cutoffs}")

    # Load both zero-shot encoders
    encoders = {
        "const_BGE": SentenceTransformer("BAAI/bge-small-en-v1.5"),
        "const_MiniLM": SentenceTransformer("all-MiniLM-L6-v2"),
    }

    # Pre-encode query texts
    q_texts = [p.get("title", "") + " " + p.get("sanitized_desc", "") for p in eval_projects]
    q_embs = {name: enc.encode(q_texts, normalize_embeddings=True, show_progress_bar=False) for name, enc in encoders.items()}

    # Pre-encode per-(uid, cutoff_fy) texts (excluding nothing; self-core overridden only for project's own PIs)
    base_dom_text = {}
    base_sk_text = {}
    base_dom_emb = {name: {} for name in encoders}
    base_sk_emb = {name: {} for name in encoders}
    unique_texts = set()
    for cy in unique_cutoffs:
        for u in all_uids:
            grants = [h for h in hist_by_uid[u] if int(h["fiscal_year"]) < cy]
            dt, st = build_profile_texts(grants)
            base_dom_text[(u, cy)] = dt
            base_sk_text[(u, cy)] = st
            unique_texts.add(dt)
            unique_texts.add(st)

    unique_texts_list = sorted(unique_texts)
    t2i = {t: i for i, t in enumerate(unique_texts_list)}
    print(f"[cache] Deduplicated {len(unique_cutoffs) * len(all_uids) * 2} profile strings -> {len(unique_texts_list)} unique texts", flush=True)

    for name, enc in encoders.items():
        print(f"[embed] Encoding {len(unique_texts_list)} unique texts with {name}...", flush=True)
        mat = enc.encode(unique_texts_list, batch_size=128, normalize_embeddings=True, show_progress_bar=True)
        for cy in unique_cutoffs:
            base_dom_emb[name][cy] = mat[[t2i[base_dom_text[(u, cy)]] for u in all_uids]]
            base_sk_emb[name][cy] = mat[[t2i[base_sk_text[(u, cy)]] for u in all_uids]]

    # Evaluate Protocol A (temporally eligible universe)
    mrr_A = {"BM25": np.zeros(n_proj), "const_BGE": np.zeros(n_proj), "const_MiniLM": np.zeros(n_proj)}
    pool_sizes_A = []

    for pi, p in enumerate(eval_projects):
        cy = p["cutoff_fy"]
        cnum = p["core_project_num"]
        a = p["anchor_user_id"]
        ai = u2i[a]
        targets = {u2i[t] for t in p["collaborator_user_ids"]}

        # Temporally eligible candidates (exclude anchor & anyone with 0 grants before cy)
        cand_idx = [
            i for i, u in enumerate(all_uids)
            if i != ai and any(int(h["fiscal_year"]) < cy and h["core_project_num"] != cnum for h in hist_by_uid[u])
        ]
        pool_sizes_A.append(len(cand_idx))

        # BM25 on exact query-specific profile texts
        docs = [tok(base_dom_text[(all_uids[i], cy)] + " " + base_sk_text[(all_uids[i], cy)]) for i in range(len(all_uids))]
        for u in p["pi_ids"]:
            dt, st = build_profile_texts(profile_at(hist_by_uid, u, cy, cnum))
            docs[u2i[u]] = tok(dt + " " + st)
        mrr_A["BM25"][pi] = bm25_rank_mrr(q_texts[pi], docs, cand_idx, targets)

        # Factored zero-shot dense baselines (0.80*sqrt(dom) + 0.20*skill_query)
        for name, enc in encoders.items():
            ed = base_dom_emb[name][cy].copy()
            es = base_sk_emb[name][cy].copy()
            # Re-encode only the query project's own PIs strictly excluding cnum
            for u in p["pi_ids"]:
                dt, st = build_profile_texts(profile_at(hist_by_uid, u, cy, cnum))
                ed[u2i[u]] = enc.encode([dt], normalize_embeddings=True, show_progress_bar=False)[0]
                es[u2i[u]] = enc.encode([st], normalize_embeddings=True, show_progress_bar=False)[0]
            s_dom = bcos(ed[cand_idx], ed[ai])
            s_qd = bcos(es[cand_idx], q_embs[name][pi])
            sc = 0.80 * np.sqrt(s_dom) + 0.20 * s_qd
            order = np.argsort(-sc)
            rank = next((r for r, pos in enumerate(order, 1) if cand_idx[int(pos)] in targets), None)
            mrr_A[name][pi] = 1.0 / rank if rank else 0.0

    print(f"\n[pool] Protocol A avg temporally eligible candidates: {np.mean(pool_sizes_A):.1f} (min={min(pool_sizes_A)}, max={max(pool_sizes_A)})")

    print("\n=== TABLE 1. PER-METHOD MRR BY HISTORICAL TIE (NULL-CENTERED CLUSTER BOOTSTRAP) ===")
    for name in ["BM25", "const_BGE", "const_MiniLM"]:
        vec = mrr_A[name]
        obs, lo, hi, p = cluster_boot_diff_null(vec, prior_flag, anchors)
        print(
            f"  {name:12s} | Agg={vec.mean():.4f} | Prior={vec[prior_flag].mean():.4f} | "
            f"NoPrior={vec[~prior_flag].mean():.4f} | Diff={obs:+.4f} [{lo:+.4f}, {hi:+.4f}] | p={p:.4f}"
        )

    print("\n=== TABLE 2. WITHIN-STRATUM (NO PRIOR TIE) & HOLM-ADJUSTED INTERACTIONS ===")
    np_idx = np.where(~prior_flag)[0]
    np_anchors = [anchors[i] for i in np_idx]
    for name in ["const_BGE", "const_MiniLM"]:
        obs, lo, hi, p = cluster_boot_mean_null((mrr_A["BM25"] - mrr_A[name])[np_idx], np_anchors)
        print(f"  NoPrior BM25 - {name:12s} (n={len(np_idx)}): {obs:+.4f} [{lo:+.4f}, {hi:+.4f}] | p={p:.4f}")

    inter_ps, inter_rows = [], []
    for name in ["const_MiniLM", "const_BGE"]:
        obs, lo, hi, p = cluster_boot_diff_null(mrr_A["BM25"] - mrr_A[name], prior_flag, anchors)
        inter_ps.append(p)
        inter_rows.append((name, obs, lo, hi, p))
    for (name, obs, lo, hi, p), padj in zip(inter_rows, holm_bonferroni(inter_ps)):
        print(f"  Interaction (Prior-NoPrior) BM25 - {name:12s}: {obs:+.4f} [{lo:+.4f}, {hi:+.4f}] | raw p={p:.4f} | Holm p={padj:.4f}")

    print("\n=== TABLE 3. 2x2 SEPARATION OF CONFOUNDS (PRIOR TIE x TITLE OVERLAP >= 0.50) ===")
    for p_val, p_lbl in [(False, "NoPrior"), (True, "Prior  ")]:
        for o_val, o_lbl in [(False, "<0.50 "), (True, ">=0.50")]:
            m = (prior_flag == p_val) & (ov_high == o_val)
            print(
                f"  {p_lbl} | ov {o_lbl} | n={int(m.sum()):3d} | "
                f"BM25={mrr_A['BM25'][m].mean():.4f} | "
                f"BGE={mrr_A['const_BGE'][m].mean():.4f} | "
                f"MiniLM={mrr_A['const_MiniLM'][m].mean():.4f}"
            )

    c_clean = (~prior_flag) & (~ov_high)
    c_idx = np.where(c_clean)[0]
    c_anchors = [anchors[i] for i in c_idx]
    print(f"\n=== CLEANEST DISCOVERY CELL (NO PRIOR TIE, OVERLAP < 0.50, n={len(c_idx)}) ===")
    for name in ["const_BGE", "const_MiniLM"]:
        obs, lo, hi, p = cluster_boot_mean_null((mrr_A["BM25"] - mrr_A[name])[c_idx], c_anchors)
        print(f"  BM25 - {name:12s}: {obs:+.4f} [{lo:+.4f}, {hi:+.4f}] | p={p:.4f}")


if __name__ == "__main__":
    main()
