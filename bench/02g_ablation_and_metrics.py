import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from bench.eval_utils import tie_aware_mrr

DATA = Path("bench/data")

PRIMARY_CACHE_PATH = DATA / "v3_emb_cache.npz"
PRIMARY_TEXTS_PATH = DATA / "v3_emb_cache_texts.json"

SHARED_MINILM_NPZ = DATA / "v3_shared_removal_minilm.npz"
SHARED_MINILM_JSON = DATA / "v3_shared_removal_minilm_texts.json"

SHARED_BGE_NPZ = DATA / "v3_shared_removal_bge.npz"
SHARED_BGE_JSON = DATA / "v3_shared_removal_bge_texts.json"

FULLTEXT_CACHE_PATH = DATA / "v3_emb_cache_fulltext.npz"
FULLTEXT_KEY = "minilm_fulltext_all"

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


def profile_at(hist: dict[str, list[dict]], uid: str, cutoff_fy: int, core_num: str) -> list[dict]:
    return [
        g for g in hist.get(uid, [])
        if int(g["fiscal_year"]) < cutoff_fy and g["core_project_num"] != core_num
    ]


def build_dom(grants: list[dict]) -> str:
    return " | ".join(dict.fromkeys(g["title"] for g in grants if g.get("title")))


def build_skills(grants: list[dict]) -> str:
    return " ".join(dict.fromkeys(g["terms"] for g in grants if g.get("terms")))[:4000]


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


def compute_metrics(scores: np.ndarray, tpos: list[int]) -> tuple[float, float, float, float]:
    """Returns (proj_mrr, per_target_mrr, recall@5, recall@10) with tie-aware ranks."""
    if not tpos:
        return 0.0, 0.0, 0.0, 0.0
    proj_mrr = float(tie_aware_mrr(scores, tpos)[0])

    t_ranks = []
    for pos in tpos:
        s = scores[pos]
        greater = int(np.sum(scores > s))
        equal = int(np.sum(scores == s))
        t_ranks.append(greater + 0.5 * (equal + 1))

    pt_mrr = float(np.mean([1.0 / r for r in t_ranks]))
    r5 = float(np.mean([r <= 5.0 for r in t_ranks]))
    r10 = float(np.mean([r <= 10.0 for r in t_ranks]))
    return proj_mrr, pt_mrr, r5, r10


def bcos(x: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + x) * 0.5, 0.0, 1.0)


def _ingest_shared_removal_cache(
    npz_path: Path, json_path: Path, target_map: dict[str, np.ndarray], label: str
) -> None:
    if not npz_path.exists() or not json_path.exists():
        return
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    texts = meta.get("texts", [])
    with np.load(npz_path, allow_pickle=False) as z:
        if "embeddings" not in z.files:
            print(f"[warn] {npz_path.name} missing 'embeddings'; keys={z.files}", flush=True)
            return
        embs = np.asarray(z["embeddings"], dtype=np.float32)
    added = 0
    for t, v in zip(texts, embs):
        if t not in target_map:
            target_map[t] = v
            added += 1
    print(f"[cache] Loaded {added:,} vectors from {npz_path.name} ({label})", flush=True)


def _ingest_primary_cache(
    minilm_map: dict[str, np.ndarray], bge_map: dict[str, np.ndarray]
) -> None:
    if not PRIMARY_CACHE_PATH.exists() or not PRIMARY_TEXTS_PATH.exists():
        return
    lookup = json.loads(PRIMARY_TEXTS_PATH.read_text(encoding="utf-8"))
    q_texts = lookup.get("query_texts", [])
    p_texts = lookup.get("unique_profile_texts", [])
    with np.load(PRIMARY_CACHE_PATH, allow_pickle=False) as z:
        print(f"[cache] {PRIMARY_CACHE_PATH.name} keys: {z.files}", flush=True)
        for key, texts, dst in [
            ("minilm_queries", q_texts, minilm_map),
            ("minilm_profiles", p_texts, minilm_map),
            ("bge_queries", q_texts, bge_map),
            ("bge_profiles", p_texts, bge_map),
        ]:
            if key in z.files and len(texts) == len(z[key]):
                for t, v in zip(texts, np.asarray(z[key], dtype=np.float32)):
                    dst.setdefault(t, v)


def _ingest_fulltext_cache(expected_texts: list[str]) -> dict[str, np.ndarray] | None:
    if not FULLTEXT_CACHE_PATH.exists():
        return None
    with np.load(FULLTEXT_CACHE_PATH, allow_pickle=False) as z:
        if FULLTEXT_KEY not in z.files:
            print(f"[warn] {FULLTEXT_CACHE_PATH.name} keys={z.files} (missing {FULLTEXT_KEY})", flush=True)
            return None
        embs = np.asarray(z[FULLTEXT_KEY], dtype=np.float32)
    if embs.shape[0] != len(expected_texts):
        print(
            f"[warn] Skipping fulltext cache: rows={embs.shape[0]} vs expected={len(expected_texts)}",
            flush=True,
        )
        return None
    print(f"[cache] Loaded {embs.shape[0]:,} vectors from {FULLTEXT_CACHE_PATH.name}", flush=True)
    return {t: v for t, v in zip(expected_texts, embs)}


def main() -> None:
    raw_projects = load_jsonl(DATA / "nih_v3_projects.jsonl")
    raw_histories = load_jsonl(DATA / "nih_v3_pi_history.jsonl")
    hist = {r["user_id"]: r["history"] for r in raw_histories}
    uids = sorted(hist)
    u2i = {u: i for i, u in enumerate(uids)}

    minilm_map: dict[str, np.ndarray] = {}
    bge_map: dict[str, np.ndarray] = {}
    _ingest_shared_removal_cache(SHARED_MINILM_NPZ, SHARED_MINILM_JSON, minilm_map, "MiniLM")
    _ingest_shared_removal_cache(SHARED_BGE_NPZ, SHARED_BGE_JSON, bge_map, "BGE")
    _ingest_primary_cache(minilm_map, bge_map)

    has_minilm = len(minilm_map) > 0
    has_bge = len(bge_map) > 0

    eval_projects = []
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
        eval_projects.append({**p, "cutoff_fy": cutoff_fy})

    methods = ["bm25"]
    if has_minilm:
        methods += ["const_MiniLM", "no_anchor_MiniLM"]
    if has_bge:
        methods += ["const_BGE", "no_anchor_BGE"]

    res: dict[str, list[tuple[float, float, float, float]]] = {m: [] for m in methods}
    prior_flags: list[bool] = []
    skipped_m, skipped_b = 0, 0

    for p in eval_projects:
        core = p["core_project_num"]
        cutoff_fy = p["cutoff_fy"]
        anchor = p["anchor_user_id"]
        targets = p["collaborator_user_ids"]
        pi_ids = p["pi_ids"]

        a_prof = profile_at(hist, anchor, cutoff_fy, core)
        is_prior = any(t in prior_ids_at(hist, anchor, cutoff_fy, core) for t in targets)
        prior_flags.append(is_prior)

        ai = u2i[anchor]
        tgt = {u2i[t] for t in targets}
        own = set(pi_ids)
        cidx = [i for i, u in enumerate(uids) if i != ai and profile_at(hist, u, cutoff_fy, core)]
        tpos = [pos for pos, ci in enumerate(cidx) if ci in tgt]

        q_text = (p.get("title", "") + " " + p.get("sanitized_desc", "")).strip()
        q_toks = tok(q_text)

        doms_c, skills_c, docs_c = [], [], []
        for ci in cidx:
            u = uids[ci]
            g_list = profile_at(hist, u, cutoff_fy, core) if u in own else [
                g for g in hist[u] if int(g["fiscal_year"]) < cutoff_fy
            ]
            d_txt = build_dom(g_list).strip()
            s_txt = build_skills(g_list).strip()
            doms_c.append(d_txt)
            skills_c.append(s_txt)
            docs_c.append(tok(f"{d_txt} {s_txt}".strip()))

        # 1. BM25
        res["bm25"].append(compute_metrics(bm25_scores(q_toks, docs_c), tpos))

        # 2. Factored & No-Anchor Dense
        a_dom = build_dom(a_prof).strip()
        for tag, emap, enabled in [("MiniLM", minilm_map, has_minilm), ("BGE", bge_map, has_bge)]:
            if not enabled:
                continue
            if (
                a_dom not in emap
                or q_text not in emap
                or any(d not in emap for d in doms_c)
                or any(s not in emap for s in skills_c)
            ):
                if tag == "MiniLM":
                    skipped_m += 1
                else:
                    skipped_b += 1
                res[f"const_{tag}"].append((0.0, 0.0, 0.0, 0.0))
                res[f"no_anchor_{tag}"].append((0.0, 0.0, 0.0, 0.0))
                continue
            va_d = emap[a_dom]
            vq = emap[q_text]
            vc_d = np.vstack([emap[d] for d in doms_c])
            vc_s = np.vstack([emap[s] for s in skills_c])
            d_sim = bcos(vc_d @ va_d)
            s_sim = bcos(vc_s @ vq)
            res[f"const_{tag}"].append(compute_metrics(0.80 * np.sqrt(d_sim) + 0.20 * s_sim, tpos))
            res[f"no_anchor_{tag}"].append(compute_metrics(s_sim, tpos))

    if skipped_m or skipped_b:
        print(f"[warn] Missing-vector fallbacks: MiniLM={skipped_m}, BGE={skipped_b}", flush=True)

    pf = np.asarray(prior_flags, dtype=bool)
    print(f"\n=== METRICS & NO-ANCHOR ABLATION (n={len(pf)}: Prior={pf.sum()}, NoPrior={(~pf).sum()}) ===")
    header = f"{'Method':18s} | {'Stratum':8s} | {'ProjMRR':>7s} | {'TgtMRR':>7s} | {'R@5':>7s} | {'R@10':>7s}"
    print(header)
    print("-" * len(header))
    for m in methods:
        arr = np.asarray(res[m], dtype=np.float64)
        for label, mask in [("Agg", np.ones(len(pf), dtype=bool)), ("Prior", pf), ("NoPrior", ~pf)]:
            v = arr[mask].mean(axis=0)
            print(f"{m:18s} | {label:8s} | {v[0]:7.4f} | {v[1]:7.4f} | {v[2]:7.4f} | {v[3]:7.4f}")
        print("-" * len(header))


if __name__ == "__main__":
    main()