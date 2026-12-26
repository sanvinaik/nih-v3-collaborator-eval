import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from bench.eval_utils import (
    cluster_boot_diff_null_v2,
    cluster_boot_mean_null_v2,
    tie_aware_mrr,
)


DATA = Path("bench/data")
CACHE_PATH = DATA / "v3_emb_cache.npz"

N_BOOT = 10_000
BOOT_SEED = 42

BM25_K1 = 1.5
BM25_B = 0.75

STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "over", "under", "using", "based", "study", "project", "summary",
    "grant", "nih", "research", "aim", "aims", "specific", "data", "analysis",
    "of", "in", "to", "a", "an", "on", "by", "as", "at", "is", "be", "or",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}, line {line_no}: {exc}") from exc
    return rows


def tok(s: str) -> list[str]:
    return [
        w for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    ]


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def profile_at(hist, uid, cy, core, exclude=None):
    ex = exclude or set()
    return [
        g for g in hist.get(uid, [])
        if int(g["fiscal_year"]) < cy
        and g["core_project_num"] != core
        and g["core_project_num"] not in ex
    ]


def build_dom_skills(grants: list[dict]) -> tuple[str, str, str]:
    dom = " | ".join(dict.fromkeys(g["title"] for g in grants if g.get("title")))
    skills = " ".join(dict.fromkeys(g["terms"] for g in grants if g.get("terms")))[:4000]
    return dom.strip(), skills.strip(), f"{dom} {skills}".strip()


def prior_ids(hist, uid, cy, core) -> set[str]:
    return {
        pid
        for g in profile_at(hist, uid, cy, core)
        for pid in g.get("pi_ids", [])
        if pid != uid
    }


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


def mrr_from_scores(sc: np.ndarray, cidx: list[int], tgt: set[int]) -> float:
    tpos = [pos for pos, ci in enumerate(cidx) if ci in tgt]
    return float(tie_aware_mrr(sc, tpos)[0]) if tpos else 0.0


def load_cache_map(cache_key: str) -> dict[str, np.ndarray]:
    with np.load(CACHE_PATH, allow_pickle=False) as z:
        texts = z[f"{cache_key}_texts"].tolist()
        mat = np.asarray(z[f"{cache_key}_mat"], dtype=np.float32)
    return {t: v for t, v in zip(texts, mat)}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def main() -> None:
    raw_projects = load_jsonl(DATA / "nih_v3_projects.jsonl")
    raw_hist = load_jsonl(DATA / "nih_v3_pi_history.jsonl")
    hist = {r["user_id"]: r["history"] for r in raw_hist}
    uids = sorted(hist)
    u2i = {u: i for i, u in enumerate(uids)}

    ep = []
    for p in raw_projects:
        cnum = p["core_project_num"]
        anchor = p["anchor_user_id"]
        targets = list(p["collaborator_user_ids"])
        if anchor not in hist or any(t not in hist for t in targets):
            continue
        rf = int(p.get("representative_fiscal_year", p["fiscal_year"]))
        project_fys = [
            int(g["fiscal_year"])
            for u in p["pi_ids"]
            for g in hist.get(u, [])
            if g["core_project_num"] == cnum
        ]
        cy = min([rf] + project_fys)
        if not profile_at(hist, anchor, cy, cnum):
            continue
        if not all(profile_at(hist, t, cy, cnum) for t in targets):
            continue
        ep.append({**p, "cutoff_fy": cy})

    n = len(ep)
    anchors = [p["anchor_user_id"] for p in ep]
    q_texts = [(p.get("title", "") + " " + p.get("sanitized_desc", "")).strip() for p in ep]

    print(f"[load] n={n} evaluation projects | Loading cached embeddings...", flush=True)
    emb_m = load_cache_map("minilm")
    emb_b = load_cache_map("bge")
    tokenizer = SentenceTransformer("all-MiniLM-L6-v2").tokenizer

    methods = ["bm25", "bm25_wp256", "const_MiniLM", "const_BGE", "qd_MiniLM"]
    mrr_o = {k: np.zeros(n, dtype=np.float64) for k in methods}
    mrr_ns = {k: np.zeros(n, dtype=np.float64) for k in ["bm25", "const_MiniLM", "const_BGE", "qd_MiniLM"]}
    pf = np.zeros(n, dtype=bool)

    print(f"\n[score] Scoring {n} projects...", flush=True)

    for pi, p in enumerate(ep):
        cy = p["cutoff_fy"]
        cnum = p["core_project_num"]
        anchor = p["anchor_user_id"]
        ai = u2i[anchor]
        targets = set(p["collaborator_user_ids"])
        tgt = {u2i[t] for t in targets}
        own = set(p["pi_ids"])

        cidx = [
            i for i, u in enumerate(uids)
            if i != ai and profile_at(hist, u, cy, cnum)
        ]

        pids = prior_ids(hist, anchor, cy, cnum)
        pf[pi] = any(t in pids for t in targets)

        a_prof = profile_at(hist, anchor, cy, cnum)
        a_cores = {g["core_project_num"] for g in a_prof}

        shared_by_t = {}
        for t in targets:
            tc = {g["core_project_num"] for g in profile_at(hist, t, cy, cnum)}
            if a_cores & tc:
                shared_by_t[t] = a_cores & tc
        shared_union = set().union(*shared_by_t.values()) if shared_by_t else set()

        d_o, s_o, f_o = [], [], []
        d_n, s_n, f_n = [], [], []
        docs_o, docs_n, docs_t = [], [], []

        for ci in cidx:
            u = uids[ci]
            if u in own:
                do, so, fo = build_dom_skills(profile_at(hist, u, cy, cnum))
                ts = shared_by_t.get(u, set())
                dn, sn, fn = build_dom_skills(profile_at(hist, u, cy, cnum, exclude=ts)) if ts else (do, so, fo)
            else:
                do, so, fo = build_dom_skills([g for g in hist[u] if int(g["fiscal_year"]) < cy])
                dn, sn, fn = do, so, fo

            d_o.append(do); s_o.append(so); f_o.append(fo)
            d_n.append(dn); s_n.append(sn); f_n.append(fn)
            docs_o.append(tok(fo))
            docs_n.append(tok(fn))
            docs_t.append(tok(trunc_wp(fo, tokenizer, 256)))

        qt = tok(q_texts[pi])
        qt_t = tok(trunc_wp(q_texts[pi], tokenizer, 256))

        mrr_o["bm25"][pi] = mrr_from_scores(bm25_scores(qt, docs_o), cidx, tgt)
        mrr_ns["bm25"][pi] = mrr_from_scores(bm25_scores(qt, docs_n), cidx, tgt)
        mrr_o["bm25_wp256"][pi] = mrr_from_scores(bm25_scores(qt_t, docs_t), cidx, tgt)

        ad_o = build_dom_skills(a_prof)[0]
        ad_n = build_dom_skills(profile_at(hist, anchor, cy, cnum, exclude=shared_union))[0] if shared_union else ad_o

        qv_m = emb_m[q_texts[pi]]
        ed_mo = np.asarray([emb_m[t] for t in d_o])
        es_mo = np.asarray([emb_m[t] for t in s_o])
        ef_mo = np.asarray([emb_m[t] for t in f_o])
        ed_mn = np.asarray([emb_m[t] for t in d_n])
        es_mn = np.asarray([emb_m[t] for t in s_n])
        ef_mn = np.asarray([emb_m[t] for t in f_n])

        mrr_o["const_MiniLM"][pi] = mrr_from_scores(
            0.80 * np.sqrt(bcos(ed_mo, emb_m[ad_o])) + 0.20 * bcos(es_mo, qv_m), cidx, tgt
        )
        mrr_ns["const_MiniLM"][pi] = mrr_from_scores(
            0.80 * np.sqrt(bcos(ed_mn, emb_m[ad_n])) + 0.20 * bcos(es_mn, qv_m), cidx, tgt
        )
        mrr_o["qd_MiniLM"][pi] = mrr_from_scores(bcos(ef_mo, qv_m), cidx, tgt)
        mrr_ns["qd_MiniLM"][pi] = mrr_from_scores(bcos(ef_mn, qv_m), cidx, tgt)

        qv_b = emb_b[q_texts[pi]]
        ed_bo = np.asarray([emb_b[t] for t in d_o])
        es_bo = np.asarray([emb_b[t] for t in s_o])
        ed_bn = np.asarray([emb_b[t] for t in d_n])
        es_bn = np.asarray([emb_b[t] for t in s_n])

        mrr_o["const_BGE"][pi] = mrr_from_scores(
            0.80 * np.sqrt(bcos(ed_bo, emb_b[ad_o])) + 0.20 * bcos(es_bo, qv_b), cidx, tgt
        )
        mrr_ns["const_BGE"][pi] = mrr_from_scores(
            0.80 * np.sqrt(bcos(ed_bn, emb_b[ad_n])) + 0.20 * bcos(es_bn, qv_b), cidx, tgt
        )

        if (pi + 1) % 25 == 0 or (pi + 1) == n:
            print(f"  Scored {pi + 1}/{n} projects", flush=True)

    def print_paired(label: str, diff_vec: np.ndarray, mask: np.ndarray) -> None:
        sub_d = diff_vec[mask]
        sub_a = [a for a, m in zip(anchors, mask) if m]
        obs, lo, hi, pval, _ = cluster_boot_mean_null_v2(sub_d, sub_a, n_boot=N_BOOT, seed=BOOT_SEED)
        print(f"  {label:<28}: {obs:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] | p={pval:.4f}")

    all_mask = np.ones(n, dtype=bool)
    print("\n=== 1. PAIRED ORIGINAL-PROFILE COMPARISONS (TABLE 1) ===")
    for name in ["const_MiniLM", "const_BGE", "qd_MiniLM"]:
        print(f"\n  BM25 - {name}:")
        diff = mrr_o["bm25"] - mrr_o[name]
        print_paired("Aggregate (n=393)", diff, all_mask)
        print_paired("Prior-Tie (n=122)", diff, pf)
        print_paired("No-Prior  (n=271)", diff, ~pf)

    print("\n=== 2. PAIRED 256-TOKEN TRUNCATION CHECK (bm25_wp256 - qd_MiniLM) ===")
    t_diff = mrr_o["bm25_wp256"] - mrr_o["qd_MiniLM"]
    print_paired("Aggregate (n=393)", t_diff, all_mask)
    print_paired("Prior-Tie (n=122)", t_diff, pf)
    print_paired("No-Prior  (n=271)", t_diff, ~pf)

    print("\n=== 3. HOLM-BONFERRONI ADJUSTED TABLE 4 INTERACTIONS ===")
    for section, fn in [
        ("Post-Removal Interaction (Prior - NoPrior on BM25 - Dense)", lambda k: mrr_ns["bm25"] - mrr_ns[k]),
        ("Interaction Change (Original - Post)", lambda k: (mrr_o["bm25"] - mrr_o[k]) - (mrr_ns["bm25"] - mrr_ns[k])),
    ]:
        print(f"\n  {section}:")
        raw_res = []
        for k in ["const_MiniLM", "const_BGE", "qd_MiniLM"]:
            obs, lo, hi, pval, _ = cluster_boot_diff_null_v2(
                fn(k), pf.astype(int), anchors, n_boot=N_BOOT, seed=BOOT_SEED
            )
            raw_res.append((k, obs, lo, hi, pval))
        adjs = holm_adjust([r[4] for r in raw_res])
        for (k, obs, lo, hi, pval), p_holm in zip(raw_res, adjs):
            print(
                f"    {k:<14}: {obs:+.4f} | 95% CI [{lo:+.4f}, {hi:+.4f}] "
                f"| raw p={pval:.4f} | Holm p={p_holm:.4f}"
            )


if __name__ == "__main__":
    main()