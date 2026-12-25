import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

DATA = Path("bench/data")
CACHE_PATH = DATA / "v3_emb_cache.npz"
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


def profile_at(h: dict[str, list[dict]], u: str, cy: int, cnum: str, ex: set[str] | None = None) -> list[dict]:
    return [
        g for g in h.get(u, [])
        if int(g["fiscal_year"]) < cy and g["core_project_num"] != cnum
        and (not ex or g["core_project_num"] not in ex)
    ]


def build_dom_skills(grants: list[dict]) -> tuple[str, str, str]:
    dom = " | ".join(dict.fromkeys(g["title"] for g in grants if g.get("title")))
    skills = " ".join(dict.fromkeys(g["terms"] for g in grants if g.get("terms")))[:4000]
    return dom.strip(), skills.strip(), f"{dom} {skills}".strip()


def prior_ids(h: dict[str, list[dict]], u: str, cy: int, cnum: str) -> set[str]:
    return {pid for g in profile_at(h, u, cy, cnum) for pid in g.get("pi_ids", []) if pid != u}


def trunc_wp(text: str, tokenizer, max_len: int = 256) -> str:
    ids = tokenizer.encode(text, add_special_tokens=True, truncation=True, max_length=max_len)
    return tokenizer.decode(ids, skip_special_tokens=True)


def bm25_scores(q_toks: list[str], docs: list[list[str]]) -> np.ndarray:
    n = len(docs)
    if not q_toks or n == 0:
        return np.zeros(n, dtype=np.float64)
    tfs = [Counter(d) for d in docs]
    df = Counter(w for tf in tfs for w in tf)
    avgdl = float(np.mean([len(d) for d in docs])) or 1.0
    k1, b = 1.5, 0.75
    sc = np.zeros(n, dtype=np.float64)
    for pos, tf in enumerate(tfs):
        dl = len(docs[pos])
        s = 0.0
        for w in q_toks:
            if w in tf:
                idf = math.log(1.0 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * (tf[w] * (k1 + 1.0)) / (tf[w] + k1 * (1.0 - b + b * dl / avgdl))
        sc[pos] = s
    return sc


def mrr_from_scores(sc: np.ndarray, cidx: list[int], tgt: set[int]) -> float:
    for r, pos in enumerate(np.argsort(-sc), 1):
        if cidx[int(pos)] in tgt:
            return 1.0 / r
    return 0.0


def cluster_boot_diff_null(vec: np.ndarray, mask: np.ndarray, anchor_ids: list[str], n_boot: int = 10_000, seed: int = 42):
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


def load_or_encode(ut_list: list[str], model_name: str, cache_key: str, batch_size: int) -> tuple[np.ndarray, dict[str, int]]:
    t2i = {t: i for i, t in enumerate(ut_list)}
    if CACHE_PATH.exists():
        data = np.load(CACHE_PATH, allow_pickle=False)
        if f"{cache_key}_mat" in data and f"{cache_key}_n" in data and int(data[f"{cache_key}_n"]) == len(ut_list):
            print(f"[cache hit] Loaded {cache_key} ({len(ut_list)} texts) from {CACHE_PATH}", flush=True)
            return data[f"{cache_key}_mat"], t2i

    print(f"[encode] Encoding {len(ut_list)} unique texts with {model_name}...", flush=True)
    enc = SentenceTransformer(model_name)
    mat = enc.encode(ut_list, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)

    existing = dict(np.load(CACHE_PATH, allow_pickle=False)) if CACHE_PATH.exists() else {}
    existing[f"{cache_key}_mat"] = mat
    existing[f"{cache_key}_n"] = np.array(len(ut_list), dtype=np.int64)
    np.savez_compressed(CACHE_PATH, **existing)
    print(f"[cache save] Saved {cache_key} to {CACHE_PATH}", flush=True)
    return mat, t2i


def main() -> None:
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
    print(f"[load] n={n} primary nih_v3 projects | {len(uids)} investigators", flush=True)

    # Collect EVERY unique text once (base + own + no-shared) so we never encode inside the loop
    base_dom, base_sk, base_full = {}, {}, {}
    all_texts = set(q_texts)
    for cy in cutoffs:
        for u in uids:
            d, s, f = build_dom_skills([g for g in hist[u] if int(g["fiscal_year"]) < cy])
            base_dom[(u, cy)] = d
            base_sk[(u, cy)] = s
            base_full[(u, cy)] = f
            all_texts.update((d, s, f))

    for p in ep:
        cy, cnum, a = p["cutoff_fy"], p["core_project_num"], p["anchor_user_id"]
        a_prof = profile_at(hist, a, cy, cnum)
        a_cores = {g["core_project_num"] for g in a_prof}
        shared_cores = set()
        for t in p["collaborator_user_ids"]:
            shared_cores |= (a_cores & {g["core_project_num"] for g in profile_at(hist, t, cy, cnum)})
        all_texts.update(build_dom_skills(a_prof))
        if shared_cores:
            all_texts.update(build_dom_skills(profile_at(hist, a, cy, cnum, ex=shared_cores)))
        for u in p["pi_ids"]:
            all_texts.update(build_dom_skills(profile_at(hist, u, cy, cnum)))
            if shared_cores:
                all_texts.update(build_dom_skills(profile_at(hist, u, cy, cnum, ex=shared_cores)))

    all_texts.discard("")
    ut_list = sorted(all_texts)

    # Encode once and cache to disk
    mat_m, t2i = load_or_encode(ut_list, "all-MiniLM-L6-v2", "minilm", batch_size=256)
    mat_b, _ = load_or_encode(ut_list, "BAAI/bge-small-en-v1.5", "bge", batch_size=128)
    tz = SentenceTransformer("all-MiniLM-L6-v2").tokenizer
    zero_m = np.zeros(mat_m.shape[1], dtype=np.float32)
    zero_b = np.zeros(mat_b.shape[1], dtype=np.float32)

    def vec(mat, zero, text: str) -> np.ndarray:
        return mat[t2i[text]] if text else zero

    # Storage
    pf = np.zeros(n, dtype=bool)
    mrr_orig = {k: np.zeros(n) for k in ["bm25", "const_MiniLM", "const_BGE", "qd_MiniLM", "prior_then_bm25"]}
    mrr_ns = {k: np.zeros(n) for k in ["bm25", "const_MiniLM", "const_BGE", "qd_MiniLM"]}
    mrr_disc = {k: [] for k in ["bm25", "const_MiniLM", "const_BGE", "qd_MiniLM"]}
    mrr_bm25_t256 = np.zeros(n)

    print("\n[score] Scoring all 393 queries from cached embeddings...", flush=True)
    for pi, p in enumerate(ep):
        cy, cnum, a = p["cutoff_fy"], p["core_project_num"], p["anchor_user_id"]
        ai = u2i[a]
        tgt = {u2i[t] for t in p["collaborator_user_ids"]}
        cidx = [
            i for i, u in enumerate(uids)
            if i != ai and any(int(g["fiscal_year"]) < cy and g["core_project_num"] != cnum for g in hist[u])
        ]
        pids = prior_ids(hist, a, cy, cnum)
        pf[pi] = any(t in pids for t in p["collaborator_user_ids"])

        a_prof = profile_at(hist, a, cy, cnum)
        a_cores = {g["core_project_num"] for g in a_prof}
        shared_cores = set()
        for t in p["collaborator_user_ids"]:
            shared_cores |= (a_cores & {g["core_project_num"] for g in profile_at(hist, t, cy, cnum)})

        own = set(p["pi_ids"])
        docs_o, docs_n, docs_t256 = [], [], []
        d_texts_o, s_texts_o, f_texts_o = [], [], []
        d_texts_n, s_texts_n, f_texts_n = [], [], []

        for ci in cidx:
            u = uids[ci]
            if u in own:
                do, so, fo = build_dom_skills(profile_at(hist, u, cy, cnum))
                docs_o.append(tok(fo))
                docs_t256.append(tok(trunc_wp(fo, tz, 256)))
                d_texts_o.append(do); s_texts_o.append(so); f_texts_o.append(fo)
                if ci in tgt and shared_cores:
                    dn, sn, fn = build_dom_skills(profile_at(hist, u, cy, cnum, ex=shared_cores))
                    docs_n.append(tok(fn))
                    d_texts_n.append(dn); s_texts_n.append(sn); f_texts_n.append(fn)
                else:
                    docs_n.append(docs_o[-1])
                    d_texts_n.append(do); s_texts_n.append(so); f_texts_n.append(fo)
            else:
                do, so, fo = base_dom[(u, cy)], base_sk[(u, cy)], base_full[(u, cy)]
                t_o = tok(fo)
                docs_o.append(t_o)
                docs_n.append(t_o)
                docs_t256.append(tok(trunc_wp(fo, tz, 256)))
                d_texts_o.append(do); s_texts_o.append(so); f_texts_o.append(fo)
                d_texts_n.append(do); s_texts_n.append(so); f_texts_n.append(fo)

        qt_o = tok(q_texts[pi])
        qt_t256 = tok(trunc_wp(q_texts[pi], tz, 256))
        sc_bm25_o = bm25_scores(qt_o, docs_o)
        sc_bm25_n = bm25_scores(qt_o, docs_n)
        sc_bm25_t = bm25_scores(qt_t256, docs_t256)

        mrr_orig["bm25"][pi] = mrr_from_scores(sc_bm25_o, cidx, tgt)
        mrr_ns["bm25"][pi] = mrr_from_scores(sc_bm25_n, cidx, tgt)
        mrr_bm25_t256[pi] = mrr_from_scores(sc_bm25_t, cidx, tgt)

        sc_hyb = sc_bm25_o.copy()
        max_b = float(np.max(sc_hyb)) if len(sc_hyb) else 0.0
        for pos, ci in enumerate(cidx):
            if uids[ci] in pids:
                sc_hyb[pos] = max_b + 1.0 + sc_hyb[pos]
        mrr_orig["prior_then_bm25"][pi] = mrr_from_scores(sc_hyb, cidx, tgt)

        # MiniLM lookup (instant)
        qv_m = vec(mat_m, zero_m, q_texts[pi])
        ad_o = build_dom_skills(a_prof)[0]
        ad_n = build_dom_skills(profile_at(hist, a, cy, cnum, ex=shared_cores))[0] if shared_cores else ad_o
        av_m_o, av_m_n = vec(mat_m, zero_m, ad_o), vec(mat_m, zero_m, ad_n)

        ed_m_o = np.array([vec(mat_m, zero_m, t) for t in d_texts_o])
        es_m_o = np.array([vec(mat_m, zero_m, t) for t in s_texts_o])
        ef_m_o = np.array([vec(mat_m, zero_m, t) for t in f_texts_o])
        ed_m_n = np.array([vec(mat_m, zero_m, t) for t in d_texts_n])
        es_m_n = np.array([vec(mat_m, zero_m, t) for t in s_texts_n])
        ef_m_n = np.array([vec(mat_m, zero_m, t) for t in f_texts_n])

        sc_cm_o = 0.80 * np.sqrt(bcos(ed_m_o, av_m_o)) + 0.20 * bcos(es_m_o, qv_m)
        sc_cm_n = 0.80 * np.sqrt(bcos(ed_m_n, av_m_n)) + 0.20 * bcos(es_m_n, qv_m)
        sc_qd_o = bcos(ef_m_o, qv_m)
        sc_qd_n = bcos(ef_m_n, qv_m)
        mrr_orig["const_MiniLM"][pi] = mrr_from_scores(sc_cm_o, cidx, tgt)
        mrr_ns["const_MiniLM"][pi] = mrr_from_scores(sc_cm_n, cidx, tgt)
        mrr_orig["qd_MiniLM"][pi] = mrr_from_scores(sc_qd_o, cidx, tgt)
        mrr_ns["qd_MiniLM"][pi] = mrr_from_scores(sc_qd_n, cidx, tgt)

        # BGE lookup (instant)
        qv_b = vec(mat_b, zero_b, q_texts[pi])
        av_b_o, av_b_n = vec(mat_b, zero_b, ad_o), vec(mat_b, zero_b, ad_n)
        ed_b_o = np.array([vec(mat_b, zero_b, t) for t in d_texts_o])
        es_b_o = np.array([vec(mat_b, zero_b, t) for t in s_texts_o])
        ed_b_n = np.array([vec(mat_b, zero_b, t) for t in d_texts_n])
        es_b_n = np.array([vec(mat_b, zero_b, t) for t in s_texts_n])

        sc_cb_o = 0.80 * np.sqrt(bcos(ed_b_o, av_b_o)) + 0.20 * bcos(es_b_o, qv_b)
        sc_cb_n = 0.80 * np.sqrt(bcos(ed_b_n, av_b_n)) + 0.20 * bcos(es_b_n, qv_b)
        mrr_orig["const_BGE"][pi] = mrr_from_scores(sc_cb_o, cidx, tgt)
        mrr_ns["const_BGE"][pi] = mrr_from_scores(sc_cb_n, cidx, tgt)

        if not pf[pi]:
            keep_pos = [pos for pos, ci in enumerate(cidx) if uids[ci] not in pids]
            cidx_d = [cidx[pos] for pos in keep_pos]
            mrr_disc["bm25"].append(mrr_from_scores(sc_bm25_o[keep_pos], cidx_d, tgt))
            mrr_disc["const_MiniLM"].append(mrr_from_scores(sc_cm_o[keep_pos], cidx_d, tgt))
            mrr_disc["const_BGE"].append(mrr_from_scores(sc_cb_o[keep_pos], cidx_d, tgt))
            mrr_disc["qd_MiniLM"].append(mrr_from_scores(sc_qd_o[keep_pos], cidx_d, tgt))

        if (pi + 1) % 50 == 0 or (pi + 1) == n:
            print(f"  {pi+1}/{n}", flush=True)

    # ===== REPORT =====
    print("\n=== 1. POST-REMOVAL INTERACTION CIs (Prior - NoPrior on BM25 - Dense) ===")
    for name in ["const_MiniLM", "const_BGE", "qd_MiniLM"]:
        obs, lo, hi, pval = cluster_boot_diff_null(mrr_ns["bm25"] - mrr_ns[name], pf, anchors)
        print(f"  noshared BM25 - {name:<12}: {obs:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | p={pval:.4f}")

    print("\n=== 2. MIXTURE-SENSITIVITY TABLE (Aggregate MRR vs Prior-Tie Share p) ===")
    shares = [0.00, 0.25, 0.3104, 0.50, 0.75, 1.00]
    hdr = f"  {'Method':<16}" + "".join(f"  p={s:.2f}" for s in shares)
    print(hdr)
    for name in ["bm25", "const_MiniLM", "const_BGE", "qd_MiniLM", "prior_then_bm25"]:
        pm = float(mrr_orig[name][pf].mean())
        npm = float(mrr_orig[name][~pf].mean())
        row = f"  {name:<16}" + "".join(f"  {s*pm + (1-s)*npm:.4f}" for s in shares)
        print(row)

    print("\n=== 3. DISCOVERY-ONLY (No-Prior n=271, Known Prior Co-PIs Filtered Out) ===")
    for name in ["bm25", "const_MiniLM", "const_BGE", "qd_MiniLM"]:
        print(f"  {name:<14}: {np.mean(mrr_disc[name]):.4f} (vs unfiltered NoPrior: {mrr_orig[name][~pf].mean():.4f})")

    print("\n=== 4. WORD-PIECE 256-TOKEN TRUNCATION CHECK (MiniLM Tokenizer) ===")
    print(f"  bm25_full     : Agg={mrr_orig['bm25'].mean():.4f} | Prior={mrr_orig['bm25'][pf].mean():.4f} | NoPrior={mrr_orig['bm25'][~pf].mean():.4f}")
    print(f"  bm25_wp256    : Agg={mrr_bm25_t256.mean():.4f} | Prior={mrr_bm25_t256[pf].mean():.4f} | NoPrior={mrr_bm25_t256[~pf].mean():.4f}")
    print(f"  qd_MiniLM_256 : Agg={mrr_orig['qd_MiniLM'].mean():.4f} | Prior={mrr_orig['qd_MiniLM'][pf].mean():.4f} | NoPrior={mrr_orig['qd_MiniLM'][~pf].mean():.4f}")


if __name__ == "__main__":
    main()
