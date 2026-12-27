import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from bench.eval_utils import tie_aware_mrr

DATA = Path("bench/data")
MODEL_NAME = "allenai/specter2_base"
CACHE_NPZ = DATA / "v3_emb_cache_specter2.npz"
CACHE_JSON = DATA / "v3_emb_cache_specter2_texts.json"
BATCH_SIZE = 64  # Lower to 32 if CPU RAM is tight


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def profile_at(hist: dict[str, list[dict]], uid: str, cutoff_fy: int, core_num: str) -> list[dict]:
    return [
        g for g in hist.get(uid, [])
        if int(g["fiscal_year"]) < cutoff_fy and g["core_project_num"] != core_num
    ]


def build_dom(grants: list[dict]) -> str:
    return " | ".join(dict.fromkeys(g["title"] for g in grants if g.get("title"))).strip()


def build_skills(grants: list[dict]) -> str:
    return " ".join(dict.fromkeys(g["terms"] for g in grants if g.get("terms")))[:4000].strip()


def prior_ids_at(hist: dict[str, list[dict]], uid: str, cutoff_fy: int, core_num: str) -> set[str]:
    return {
        pid
        for g in profile_at(hist, uid, cutoff_fy, core_num)
        for pid in g.get("pi_ids", [])
        if pid != uid
    }


def bcos(x: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + x) * 0.5, 0.0, 1.0)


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


def load_or_encode(unique_texts: list[str]) -> dict[str, np.ndarray]:
    if CACHE_NPZ.exists() and CACHE_JSON.exists():
        meta = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
        cached_texts = meta.get("texts", [])
        if cached_texts == unique_texts:
            with np.load(CACHE_NPZ, allow_pickle=False) as z:
                embs = np.asarray(z["embeddings"], dtype=np.float32)
            print(f"[cache] Loaded {len(cached_texts):,} SPECTER2 vectors from {CACHE_NPZ.name}", flush=True)
            return dict(zip(cached_texts, embs))

    print(f"[embed] Loading {MODEL_NAME} and encoding {len(unique_texts):,} unique texts...", flush=True)
    t0 = time.perf_counter()
    enc = SentenceTransformer(MODEL_NAME)
    embs = enc.encode(
        unique_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    np.savez(CACHE_NPZ, embeddings=embs)
    CACHE_JSON.write_text(json.dumps({"model": MODEL_NAME, "texts": unique_texts}), encoding="utf-8")
    print(f"[cache] Saved {len(unique_texts):,} vectors to {CACHE_NPZ.name} in {time.perf_counter() - t0:.1f}s", flush=True)
    return dict(zip(unique_texts, embs))


def main() -> None:
    raw_projects = load_jsonl(DATA / "nih_v3_projects.jsonl")
    raw_histories = load_jsonl(DATA / "nih_v3_pi_history.jsonl")
    hist = {r["user_id"]: r["history"] for r in raw_histories}
    uids = sorted(hist)
    u2i = {u: i for i, u in enumerate(uids)}

    eval_projects = []
    text_set: set[str] = set()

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

        is_prior = any(t in prior_ids_at(hist, anchor, cutoff_fy, core) for t in targets)
        q_text = (p.get("title", "") + " " + p.get("sanitized_desc", "")).strip()
        a_dom = build_dom(a_prof)
        text_set.add(q_text)
        text_set.add(a_dom)

        ai = u2i[anchor]
        own = set(pi_ids)
        cidx = [i for i, u in enumerate(uids) if i != ai and profile_at(hist, u, cutoff_fy, core)]
        doms_c, skills_c, full_c = [], [], []
        for ci in cidx:
            u = uids[ci]
            g_list = profile_at(hist, u, cutoff_fy, core) if u in own else [
                g for g in hist[u] if int(g["fiscal_year"]) < cutoff_fy
            ]
            d_txt = build_dom(g_list)
            s_txt = build_skills(g_list)
            f_txt = f"{d_txt} {s_txt}".strip()
            doms_c.append(d_txt)
            skills_c.append(s_txt)
            full_c.append(f_txt)
            text_set.add(d_txt)
            text_set.add(s_txt)
            text_set.add(f_txt)

        eval_projects.append({
            "is_prior": is_prior,
            "q_text": q_text,
            "a_dom": a_dom,
            "cidx": cidx,
            "tgt": {u2i[t] for t in targets},
            "doms_c": doms_c,
            "skills_c": skills_c,
            "full_c": full_c,
        })

    unique_texts = sorted(text_set)
    emap = load_or_encode(unique_texts)

    methods = ["const_SPECTER2", "no_anchor_SPECTER2", "qd_SPECTER2"]
    res: dict[str, list[tuple[float, float, float, float]]] = {m: [] for m in methods}
    prior_flags = np.array([ep["is_prior"] for ep in eval_projects], dtype=bool)

    for ep in eval_projects:
        tpos = [pos for pos, ci in enumerate(ep["cidx"]) if ci in ep["tgt"]]
        va_d = emap[ep["a_dom"]]
        vq = emap[ep["q_text"]]
        vc_d = np.vstack([emap[d] for d in ep["doms_c"]])
        vc_s = np.vstack([emap[s] for s in ep["skills_c"]])
        vc_f = np.vstack([emap[f] for f in ep["full_c"]])

        d_sim = bcos(vc_d @ va_d)
        s_sim = bcos(vc_s @ vq)
        qd_sim = vc_f @ vq

        res["const_SPECTER2"].append(compute_metrics(0.80 * np.sqrt(d_sim) + 0.20 * s_sim, tpos))
        res["no_anchor_SPECTER2"].append(compute_metrics(s_sim, tpos))
        res["qd_SPECTER2"].append(compute_metrics(qd_sim, tpos))

    print(f"\n=== SPECTER2 RESULTS (n={len(prior_flags)}: Prior={prior_flags.sum()}, NoPrior={(~prior_flags).sum()}) ===")
    header = f"{'Method':20s} | {'Stratum':8s} | {'ProjMRR':>7s} | {'TgtMRR':>7s} | {'R@5':>7s} | {'R@10':>7s}"
    print(header)
    print("-" * len(header))
    for m in methods:
        arr = np.asarray(res[m], dtype=np.float64)
        for label, mask in [("Agg", np.ones(len(prior_flags), dtype=bool)), ("Prior", prior_flags), ("NoPrior", ~prior_flags)]:
            v = arr[mask].mean(axis=0)
            print(f"{m:20s} | {label:8s} | {v[0]:7.4f} | {v[1]:7.4f} | {v[2]:7.4f} | {v[3]:7.4f}")
        print("-" * len(header))


if __name__ == "__main__":
    main()