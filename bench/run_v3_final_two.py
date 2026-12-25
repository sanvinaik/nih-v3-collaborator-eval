import json, math, re, numpy as np
from collections import Counter
from pathlib import Path
from sentence_transformers import SentenceTransformer

DATA = Path("bench/data")
STOP = {
    "the","and","for","with","from","that","this","are","was","were","into",
    "over","under","using","based","study","project","summary","grant","nih",
    "research","aim","aims","specific","data","analysis","of","in","to","a",
    "an","on","by","as","at","is","be","or",
}
tok = lambda s: [w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 2 and w not in STOP]

def bcos(mat, vec):
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)

def profile_at(h, u, cy, cnum, ex=None):
    return [g for g in h.get(u, []) if int(g["fiscal_year"]) < cy and g["core_project_num"] != cnum and (not ex or g["core_project_num"] not in ex)]

def build_dom_skills(grants):
    dom = " | ".join(dict.fromkeys(g["title"] for g in grants if g.get("title")))
    skills = " ".join(dict.fromkeys(g["terms"] for g in grants if g.get("terms")))[:4000]
    return dom.strip(), skills.strip(), f"{dom} {skills}".strip()

def prior_ids(h, u, cy, cnum):
    return {pid for g in profile_at(h, u, cy, cnum) for pid in g.get("pi_ids", []) if pid != u}

def expected_rr_uniform(n_pool, n_rel):
    """Expected 1/rank of first relevant item when placing n_rel items uniformly at random in n_pool."""
    if n_rel <= 0 or n_pool <= 0:
        return 0.0
    if n_rel == 1:
        return float(np.mean(1.0 / np.arange(1, n_pool + 1)))
    # P(first hit at rank r) = C(n_pool - r, n_rel - 1) / C(n_pool, n_rel)
    from math import comb
    denom = comb(n_pool, n_rel)
    return sum((1.0 / r) * comb(n_pool - r, n_rel - 1) / denom for r in range(1, n_pool - n_rel + 2))

def bm25(q_toks, docs, tfs, df, avgdl):
    n = len(docs); sc = np.zeros(n); k1, b = 1.5, 0.75
    for pos, tf in enumerate(tfs):
        dl = len(docs[pos]); s = 0.0
        for w in q_toks:
            if w in tf:
                idf = math.log(1.0 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * (tf[w] * (k1 + 1.0)) / (tf[w] + k1 * (1.0 - b + b * dl / avgdl))
        sc[pos] = s
    return sc

def mrr(sc, cidx, tgt):
    for r, pos in enumerate(np.argsort(-sc), 1):
        if cidx[int(pos)] in tgt:
            return 1.0 / r
    return 0.0

def cluster_ci(vals, anchors, rng, n_boot=10000):
    by_a = {}
    for v, a in zip(vals, anchors):
        by_a.setdefault(a, []).append(v)
    cl = [np.array(v, dtype=float) for v in by_a.values()]
    boot = [np.concatenate([cl[i] for i in rng.integers(0, len(cl), len(cl))]).mean() for _ in range(n_boot)]
    return float(np.mean(vals)), tuple(np.percentile(boot, [2.5, 97.5]).round(4))

def main():
    raw = [json.loads(l) for l in (DATA / "nih_v3_projects.jsonl").open(encoding="utf-8") if l.strip()]
    hist = {json.loads(l)["user_id"]: json.loads(l)["history"] for l in (DATA / "nih_v3_pi_history.jsonl").open(encoding="utf-8") if l.strip()}
    uids = sorted(hist); u2i = {u: i for i, u in enumerate(uids)}
    rng = np.random.default_rng(42)

    ep = []
    for p in raw:
        c = p["core_project_num"]; rf = int(p.get("representative_fiscal_year", p["fiscal_year"]))
        fy = min([rf] + [int(g["fiscal_year"]) for u in p["pi_ids"] for g in hist.get(u, []) if g["core_project_num"] == c])
        if profile_at(hist, p["anchor_user_id"], fy, c) and all(profile_at(hist, t, fy, c) for t in p["collaborator_user_ids"]):
            ep.append({**p, "cutoff_fy": fy})

    # 1. ORACLE TIE-BREAKING RECONCILIATION (ID-sorted vs uniform random)
    o_id, o_unif, o_noprior = [], [], []
    for p in ep:
        cy, cnum, a = p["cutoff_fy"], p["core_project_num"], p["anchor_user_id"]
        ai = u2i[a]; tgt = {u2i[t] for t in p["collaborator_user_ids"]}
        cidx = [i for i, u in enumerate(uids) if i != ai and any(int(g["fiscal_year"]) < cy and g["core_project_num"] != cnum for g in hist[u])]
        pids = prior_ids(hist, a, cy, cnum)
        cand_prior = sorted([uids[ci] for ci in cidx if uids[ci] in pids])
        n_rel_prior = sum(1 for u in cand_prior if u2i[u] in tgt)
        if n_rel_prior > 0:
            for r, u in enumerate(cand_prior, 1):
                if u2i[u] in tgt:
                    o_id.append(1.0 / r); break
            o_unif.append(expected_rr_uniform(len(cand_prior), n_rel_prior))
        else:
            o_noprior.append(expected_rr_uniform(len(cidx) - len(cand_prior), len(tgt)))

    print("=== 1. ORACLE CEILING RECONCILIATION (Prior-Tie n=122) ===")
    print(f"ID-sorted tie-break MRR       : {np.mean(o_id):.4f}")
    print(f"Uniform-random tie-break MRR  : {np.mean(o_unif):.4f}")
    print(f"No-prior expected random MRR  : {np.mean(o_noprior):.4f}")

    # 2. BM25 DROP CI (full n=122 & subset n=102)
    base_toks = {(u, cy): tok(build_dom_skills([g for g in hist[u] if int(g["fiscal_year"]) < cy])[2]) for cy in {p["cutoff_fy"] for p in ep} for u in uids}
    bm25_orig_p, bm25_ns_p, bm25_anchors_p = [], [], []
    sub_orig, sub_ns, sub_anchors = [], [], []
    for p in ep:
        cy, cnum, a = p["cutoff_fy"], p["core_project_num"], p["anchor_user_id"]
        ai = u2i[a]; tgt = {u2i[t] for t in p["collaborator_user_ids"]}
        cidx = [i for i, u in enumerate(uids) if i != ai and any(int(g["fiscal_year"]) < cy and g["core_project_num"] != cnum for g in hist[u])]
        pids = prior_ids(hist, a, cy, cnum)
        pf = any(t in pids for t in p["collaborator_user_ids"])
        if not pf:
            continue
        a_cores = {g["core_project_num"] for g in profile_at(hist, a, cy, cnum)}
        own = set(p["pi_ids"])
        docs = [tok(build_dom_skills(profile_at(hist, uids[i], cy, cnum))[2]) if uids[i] in own else base_toks[(uids[i], cy)] for i in cidx]
        tfs = [Counter(d) for d in docs]; df = Counter(w for tf in tfs for w in tf); avgdl = float(np.mean([len(d) for d in docs])) or 1.0
        qt = tok(p.get("title", "") + " " + p.get("sanitized_desc", ""))
        m_o = mrr(bm25(qt, docs, tfs, df, avgdl), cidx, tgt)

        shared = {}
        for pos, ci in enumerate(cidx):
            if ci in tgt:
                oc = {g["core_project_num"] for g in profile_at(hist, uids[ci], cy, cnum)}
                if oc & a_cores:
                    shared[pos] = (oc & a_cores, sorted(oc - a_cores))
        d2, t2, df2 = list(docs), list(tfs), Counter(df)
        for pos, (s, _) in shared.items():
            for w in t2[pos]: df2[w] -= 1
            nd = tok(build_dom_skills(profile_at(hist, uids[cidx[pos]], cy, cnum, ex=s))[2])
            d2[pos], t2[pos] = nd, Counter(nd)
            for w in t2[pos]: df2[w] += 1
        m_n = mrr(bm25(qt, d2, t2, df2, float(np.mean([len(x) for x in d2])) or 1.0), cidx, tgt)
        bm25_orig_p.append(m_o); bm25_ns_p.append(m_n); bm25_anchors_p.append(a)
        if shared and all(len(o) >= len(s) for s, o in shared.values()):
            sub_orig.append(m_o); sub_ns.append(m_n); sub_anchors.append(a)

    d_full, ci_full = cluster_ci(np.array(bm25_orig_p) - np.array(bm25_ns_p), bm25_anchors_p, rng)
    d_sub, ci_sub = cluster_ci(np.array(sub_orig) - np.array(sub_ns), sub_anchors, rng)
    print("\n=== 2. BM25 PRIOR-TIE DROP (orig - noshared) ===")
    print(f"Full n=122  : {d_full:+.4f} | 95% anchor-clustered CI {list(ci_full)}")
    print(f"Subset n=102: {d_sub:+.4f} | 95% anchor-clustered CI {list(ci_sub)}")

    # 3. FACTORED DENSE BASELINES (const_MiniLM, const_BGE) — SHARED GRANTS REMOVED FROM BOTH ANCHOR & TARGET
    for mname, label in [("all-MiniLM-L6-v2", "const_MiniLM"), ("BAAI/bge-small-en-v1.5", "const_BGE")]:
        print(f"\n=== 3. FACTORED BASELINE REMOVAL: {label} ===")
        enc = SentenceTransformer(mname)
        q_texts = [(p.get("title", "") + " " + p.get("sanitized_desc", "")).strip() for p in ep]
        base_dom, base_sk = {}, {}
        ut = set(q_texts)
        for cy in {p["cutoff_fy"] for p in ep}:
            for u in uids:
                d, s, _ = build_dom_skills([g for g in hist[u] if int(g["fiscal_year"]) < cy])
                base_dom[(u, cy)] = d; base_sk[(u, cy)] = s
                ut.add(d); ut.add(s)
        ut_list = sorted(ut); t2i = {t: i for i, t in enumerate(ut_list)}
        mat = enc.encode(ut_list, batch_size=256, normalize_embeddings=True, show_progress_bar=False)

        orig_m, ns_m, pf_arr = [], [], []
        for pi, p in enumerate(ep):
            cy, cnum, a = p["cutoff_fy"], p["core_project_num"], p["anchor_user_id"]
            ai = u2i[a]; tgt = {u2i[t] for t in p["collaborator_user_ids"]}
            cidx = [i for i, u in enumerate(uids) if i != ai and any(int(g["fiscal_year"]) < cy and g["core_project_num"] != cnum for g in hist[u])]
            pids = prior_ids(hist, a, cy, cnum)
            pf = any(t in pids for t in p["collaborator_user_ids"])
            pf_arr.append(pf)
            a_prof = profile_at(hist, a, cy, cnum)
            a_cores = {g["core_project_num"] for g in a_prof}
            shared_cores = set()
            for t in p["collaborator_user_ids"]:
                shared_cores |= (a_cores & {g["core_project_num"] for g in profile_at(hist, t, cy, cnum)})

            # Anchor dom vectors (orig vs no-shared)
            ad_orig = build_dom_skills(a_prof)[0]
            av_orig = enc.encode([ad_orig], normalize_embeddings=True, show_progress_bar=False)[0]
            if shared_cores:
                ad_ns = build_dom_skills(profile_at(hist, a, cy, cnum, ex=shared_cores))[0]
                av_ns = enc.encode([ad_ns], normalize_embeddings=True, show_progress_bar=False)[0] if ad_ns else np.zeros_like(av_orig)
            else:
                av_ns = av_orig

            own = set(p["pi_ids"])
            ed_o = np.array([mat[t2i[base_dom[(uids[i], cy)]]] for i in cidx])
            es_o = np.array([mat[t2i[base_sk[(uids[i], cy)]]] for i in cidx])
            ed_n, es_n = ed_o.copy(), es_o.copy()
            for pos, ci in enumerate(cidx):
                u = uids[ci]
                if u in own:
                    d_o, s_o, _ = build_dom_skills(profile_at(hist, u, cy, cnum))
                    ed_o[pos] = enc.encode([d_o], normalize_embeddings=True, show_progress_bar=False)[0]
                    es_o[pos] = enc.encode([s_o], normalize_embeddings=True, show_progress_bar=False)[0]
                    if ci in tgt and shared_cores:
                        d_n, s_n, _ = build_dom_skills(profile_at(hist, u, cy, cnum, ex=shared_cores))
                        ed_n[pos] = enc.encode([d_n], normalize_embeddings=True, show_progress_bar=False)[0] if d_n else np.zeros_like(ed_o[pos])
                        es_n[pos] = enc.encode([s_n], normalize_embeddings=True, show_progress_bar=False)[0] if s_n else np.zeros_like(es_o[pos])
                    else:
                        ed_n[pos], es_n[pos] = ed_o[pos], es_o[pos]

            qv = mat[t2i[q_texts[pi]]]
            sc_o = 0.80 * np.sqrt(bcos(ed_o, av_orig)) + 0.20 * bcos(es_o, qv)
            sc_n = 0.80 * np.sqrt(bcos(ed_n, av_ns)) + 0.20 * bcos(es_n, qv)
            orig_m.append(mrr(sc_o, cidx, tgt))
            ns_m.append(mrr(sc_n, cidx, tgt))

        pf_b = np.array(pf_arr, dtype=bool); o_a = np.array(orig_m); n_a = np.array(ns_m)
        print(f"orig     : Agg={o_a.mean():.4f} | Prior={o_a[pf_b].mean():.4f} | NoPrior={o_a[~pf_b].mean():.4f} | Gap={o_a[pf_b].mean()-o_a[~pf_b].mean():+.4f}")
        print(f"noshared : Agg={n_a.mean():.4f} | Prior={n_a[pf_b].mean():.4f} | NoPrior={n_a[~pf_b].mean():.4f} | Gap={n_a[pf_b].mean()-n_a[~pf_b].mean():+.4f}")

if __name__ == "__main__":
    main()
