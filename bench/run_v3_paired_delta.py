import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DATA = Path("bench/data")
CACHE_PATH = DATA / "v3_emb_cache.npz"
STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "over", "under", "using", "based", "study", "project", "summary",
    "grant", "nih", "research", "aim", "aims", "specific", "data", "analysis",
    "of", "in", "to", "a", "an", "on", "by", "as", "at", "is", "be", "or",
}


def tok(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 2 and w not in STOP]


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def profile_at(h, u, cy, cnum, ex=None):
    return [
        g for g in h.get(u, [])
        if int(g["fiscal_year"]) < cy and g["core_project_num"] != cnum
        and (not ex or g["core_project_num"] not in ex)
    ]


def build_dom_skills(grants):
    dom = " | ".join(dict.fromkeys(g["title"] for g in grants if g.get("title")))
    skills = " ".join(dict.fromkeys(g["terms"] for g in grants if g.get("terms")))[:4000]
    return dom.strip(), skills.strip(), f"{dom} {skills}".strip()


def prior_ids(h, u, cy, cnum):
    return {pid for g in profile_at(h, u, cy, cnum) for pid in g.get("pi_ids", []) if pid != u}


def bm25_scores(q_toks, docs):
    n = len(docs)
    if not q_toks or n == 0:
        return np.zeros(n, dtype=np.float64)
    tfs = [Counter(d) for d in docs]
    df = Counter(w for tf in tfs for w in tf)
    avgdl = float(np.mean([len(d) for d in docs])) or 1.0
    sc = np.zeros(n, dtype=np.float64)
    for pos, tf in enumerate(tfs):
        dl = len(docs[pos])
        s = 0.0
        for w in q_toks:
            if w in tf:
                idf = math.log(1.0 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * (tf[w] * 2.5) / (tf[w] + 1.5 * (0.25 + 0.75 * dl / avgdl))
        sc[pos] = s
    return sc


def mrr_from_scores(sc, cidx, tgt):
    for r, pos in enumerate(np.argsort(-sc), 1):
        if cidx[int(pos)] in tgt:
            return 1.0 / r
    return 0.0


def cluster_boot_diff_null(vec, mask, anchor_ids, n_boot=10_000, seed=42):
    rng = np.random.default_rng(seed)
    clusters = defaultdict(list)
    for i, a in enumerate(anchor_ids):
        clusters[a].append(i)
    keys = list(clusters.keys())
    n_c = len(keys)
    m1, m0 = float(np.mean(vec[mask])), float(np.mean(vec[~mask]))
    obs = m1 - m0
    vec_null = vec.copy()
    vec_null[mask] -= m1
    vec_null[~mask] -= m0
    boots, boots_null = [], []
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


def main():
    raw = [json.loads(l) for l in (DATA / "nih_v3_projects.jsonl").open(encoding="utf-8") if l.strip()]
    hist = {
        json.loads(l)["user_id"]: json.loads(l)["history"]
        for l in (DATA / "nih_v3_pi_history.jsonl").open(encoding="utf-8")
        if l.strip()
    }
    uids = sorted(hist)
    u2i = {u: i for i, u in enumerate(uids)}

    ep = []
    for p in raw:
        c = p["core_project_num"]
        rf = int(p.get("representative_fiscal_year", p["fiscal_year"]))
        fy = min([rf] + [int(g["fiscal_year"]) for u in p["pi_ids"] for g in hist.get(u, []) if g["core_project_num"] == c])
        if profile_at(hist, p["anchor_user_id"], fy, c) and all(profile_at(hist, t, fy, c) for t in p["collaborator_user_ids"]):
            ep.append({**p, "cutoff_fy": fy})

    n = len(ep)
    anchors = [p["anchor_user_id"] for p in ep]
    q_texts = [(p.get("title", "") + " " + p.get("sanitized_desc", "")).strip() for p in ep]
    cutoffs = sorted({p["cutoff_fy"] for p in ep})

    base_dom, base_sk, base_full = {}, {}, {}
    all_texts = set(q_texts)
    for cy in cutoffs:
        for u in uids:
            d, s, f = build_dom_skills([g for g in hist[u] if int(g["fiscal_year"]) < cy])
            base_dom[(u, cy)], base_sk[(u, cy)], base_full[(u, cy)] = d, s, f
            all_texts.update((d, s, f))
    for p in ep:
        cy, cnum, a = p["cutoff_fy"], p["core_project_num"], p["anchor_user_id"]
        a_prof = profile_at(hist, a, cy, cnum)
        a_cores = {g["core_project_num"] for g in a_prof}
        shared = set()
        for t in p["collaborator_user_ids"]:
            shared |= (a_cores & {g["core_project_num"] for g in profile_at(hist, t, cy, cnum)})
        all_texts.update(build_dom_skills(a_prof))
        if shared:
            all_texts.update(build_dom_skills(profile_at(hist, a, cy, cnum, ex=shared)))
        for u in p["pi_ids"]:
            all_texts.update(build_dom_skills(profile_at(hist, u, cy, cnum)))
            if shared:
                all_texts.update(build_dom_skills(profile_at(hist, u, cy, cnum, ex=shared)))
    all_texts.discard("")
    ut_list = sorted(all_texts)
    t2i = {t: i for i, t in enumerate(ut_list)}

    cache = np.load(CACHE_PATH, allow_pickle=False)
    mat_m, mat_b = cache["minilm_mat"], cache["bge_mat"]
    zero_m, zero_b = np.zeros(mat_m.shape[1], dtype=np.float32), np.zeros(mat_b.shape[1], dtype=np.float32)
    vec = lambda mat, zero, text: mat[t2i[text]] if text else zero

    pf = np.zeros(n, dtype=bool)
    prior_copi_counts = np.zeros(n, dtype=int)
    orig = {k: np.zeros(n) for k in ["bm25", "const_MiniLM", "const_BGE", "qd_MiniLM"]}
    ns = {k: np.zeros(n) for k in ["bm25", "const_MiniLM", "const_BGE", "qd_MiniLM"]}
    weights = [(0.0, 1.0), (0.2, 0.8), (0.5, 0.5), (0.8, 0.2), (1.0, 0.0)]
    sweep_m = {w: np.zeros(n) for w in weights}
    sweep_b = {w: np.zeros(n) for w in weights}

    for pi, p in enumerate(ep):
        cy, cnum, a = p["cutoff_fy"], p["core_project_num"], p["anchor_user_id"]
        ai = u2i[a]
        tgt = {u2i[t] for t in p["collaborator_user_ids"]}
        cidx = [i for i, u in enumerate(uids) if i != ai and any(int(g["fiscal_year"]) < cy and g["core_project_num"] != cnum for g in hist[u])]
        pids = prior_ids(hist, a, cy, cnum)
        pf[pi] = any(t in pids for t in p["collaborator_user_ids"])
        prior_copi_counts[pi] = sum(1 for ci in cidx if uids[ci] in pids)

        a_prof = profile_at(hist, a, cy, cnum)
        a_cores = {g["core_project_num"] for g in a_prof}
        shared = set()
        for t in p["collaborator_user_ids"]:
            shared |= (a_cores & {g["core_project_num"] for g in profile_at(hist, t, cy, cnum)})
        own = set(p["pi_ids"])

        docs_o, docs_n = [], []
        d_o, s_o, f_o, d_n, s_n, f_n = [], [], [], [], [], []
        for ci in cidx:
            u = uids[ci]
            if u in own:
                do, so, fo = build_dom_skills(profile_at(hist, u, cy, cnum))
                docs_o.append(tok(fo))
                d_o.append(do); s_o.append(so); f_o.append(fo)
                if ci in tgt and shared:
                    dn, sn, fn = build_dom_skills(profile_at(hist, u, cy, cnum, ex=shared))
                    docs_n.append(tok(fn))
                    d_n.append(dn); s_n.append(sn); f_n.append(fn)
                else:
                    docs_n.append(docs_o[-1])
                    d_n.append(do); s_n.append(so); f_n.append(fo)
            else:
                do, so, fo = base_dom[(u, cy)], base_sk[(u, cy)], base_full[(u, cy)]
                t_o = tok(fo)
                docs_o.append(t_o); docs_n.append(t_o)
                d_o.append(do); s_o.append(so); f_o.append(fo)
                d_n.append(do); s_n.append(so); f_n.append(fo)

        qt = tok(q_texts[pi])
        orig["bm25"][pi] = mrr_from_scores(bm25_scores(qt, docs_o), cidx, tgt)
        ns["bm25"][pi] = mrr_from_scores(bm25_scores(qt, docs_n), cidx, tgt)

        ad_o = build_dom_skills(a_prof)[0]
        ad_n = build_dom_skills(profile_at(hist, a, cy, cnum, ex=shared))[0] if shared else ad_o

        qv_m, av_m_o, av_m_n = vec(mat_m, zero_m, q_texts[pi]), vec(mat_m, zero_m, ad_o), vec(mat_m, zero_m, ad_n)
        dm_o = np.sqrt(bcos(np.array([vec(mat_m, zero_m, t) for t in d_o]), av_m_o))
        sm_o = bcos(np.array([vec(mat_m, zero_m, t) for t in s_o]), qv_m)
        dm_n = np.sqrt(bcos(np.array([vec(mat_m, zero_m, t) for t in d_n]), av_m_n))
        sm_n = bcos(np.array([vec(mat_m, zero_m, t) for t in s_n]), qv_m)
        orig["const_MiniLM"][pi] = mrr_from_scores(0.80 * dm_o + 0.20 * sm_o, cidx, tgt)
        ns["const_MiniLM"][pi] = mrr_from_scores(0.80 * dm_n + 0.20 * sm_n, cidx, tgt)
        orig["qd_MiniLM"][pi] = mrr_from_scores(bcos(np.array([vec(mat_m, zero_m, t) for t in f_o]), qv_m), cidx, tgt)
        ns["qd_MiniLM"][pi] = mrr_from_scores(bcos(np.array([vec(mat_m, zero_m, t) for t in f_n]), qv_m), cidx, tgt)

        qv_b, av_b_o, av_b_n = vec(mat_b, zero_b, q_texts[pi]), vec(mat_b, zero_b, ad_o), vec(mat_b, zero_b, ad_n)
        db_o = np.sqrt(bcos(np.array([vec(mat_b, zero_b, t) for t in d_o]), av_b_o))
        sb_o = bcos(np.array([vec(mat_b, zero_b, t) for t in s_o]), qv_b)
        db_n = np.sqrt(bcos(np.array([vec(mat_b, zero_b, t) for t in d_n]), av_b_n))
        sb_n = bcos(np.array([vec(mat_b, zero_b, t) for t in s_n]), qv_b)
        orig["const_BGE"][pi] = mrr_from_scores(0.80 * db_o + 0.20 * sb_o, cidx, tgt)
        ns["const_BGE"][pi] = mrr_from_scores(0.80 * db_n + 0.20 * sb_n, cidx, tgt)

        for w in weights:
            sweep_m[w][pi] = mrr_from_scores(w[0] * dm_o + w[1] * sm_o, cidx, tgt)
            sweep_b[w][pi] = mrr_from_scores(w[0] * db_o + w[1] * sb_o, cidx, tgt)

    print("=== 1. PAIRED INTERACTION-CHANGE CIs: (orig - noshared) of [Prior - NoPrior on (BM25 - Dense)] ===")
    for name in ["const_MiniLM", "const_BGE", "qd_MiniLM"]:
        delta_vec = (orig["bm25"] - orig[name]) - (ns["bm25"] - ns[name])
        obs, lo, hi, pval = cluster_boot_diff_null(delta_vec, pf, anchors)
        print(f"  BM25 - {name:<12}: {obs:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | p={pval:.4f}")

    print("\n=== 2. ELIGIBLE PRIOR CO-PI COUNT PER ANCHOR (IN CANDIDATE POOL) ===")
    for label, sub in [("All n=393", prior_copi_counts), ("Prior-Tie n=122", prior_copi_counts[pf]), ("No-Prior n=271", prior_copi_counts[~pf])]:
        q25, q50, q75 = np.percentile(sub, [25, 50, 75])
        print(f"  {label:<16}: mean={sub.mean():.2f}, median={q50:.1f}, IQR=[{q25:.1f}, {q75:.1f}], max={sub.max()}")

    print("\n=== 3. WEIGHT SWEEP (w_dom * sqrt(d_sim) + w_task * s_sim, ORIGINAL PROFILES) ===")
    print("  Weights (dom,task) | MiniLM (Agg / P / NP)   | BGE (Agg / P / NP)")
    for w in weights:
        am, pm, npm = sweep_m[w].mean(), sweep_m[w][pf].mean(), sweep_m[w][~pf].mean()
        ab, pb, npb = sweep_b[w].mean(), sweep_b[w][pf].mean(), sweep_b[w][~pf].mean()
        print(f"  ({w[0]:.1f}, {w[1]:.1f})         | {am:.4f} / {pm:.4f} / {npm:.4f} | {ab:.4f} / {pb:.4f} / {npb:.4f}")

if __name__ == "__main__":
    main()
