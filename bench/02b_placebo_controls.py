import json
import math
import re
from collections import Counter
from pathlib import Path
import numpy as np

DATA = Path("bench/data")
STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "over", "under", "using", "based", "study", "project", "summary",
    "grant", "nih", "research", "aim", "aims", "specific", "data", "analysis",
    "of", "in", "to", "a", "an", "on", "by", "as", "at", "is", "be", "or",
}


def tok(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 2 and w not in STOP]


def profile_at(hist_by_uid: dict[str, list[dict]], uid: str, cutoff_fy: int, query_core: str, exclude_cores: set[str] | None = None) -> list[dict]:
    out = []
    for h in hist_by_uid.get(uid, []):
        c = h["core_project_num"]
        if int(h["fiscal_year"]) < cutoff_fy and c != query_core:
            if exclude_cores and c in exclude_cores:
                continue
            out.append(h)
    return out


def build_profile_text(grants: list[dict]) -> str:
    titles = " | ".join(dict.fromkeys(g["title"] for g in grants if g.get("title")))
    terms = " ".join(dict.fromkeys(g["terms"] for g in grants if g.get("terms")))[:4000]
    return f"{titles} {terms}".strip()


def prior_co_pi_ids_at(hist_by_uid: dict[str, list[dict]], uid: str, cutoff_fy: int, query_core: str) -> set[str]:
    out = set()
    for g in profile_at(hist_by_uid, uid, cutoff_fy, query_core):
        for pid in g.get("pi_ids", []):
            if pid != uid:
                out.add(pid)
    return out


def bm25_scores(query_text: str, docs: list[list[str]]) -> np.ndarray:
    q = tok(query_text)
    n = len(docs)
    if not q or n == 0:
        return np.zeros(n, dtype=np.float64)
    avgdl = float(np.mean([len(d) for d in docs])) or 1.0
    df = Counter()
    tfs = [Counter(d) for d in docs]
    for tf in tfs:
        for w in tf:
            df[w] += 1
    k1, b = 1.5, 0.75
    scores = np.zeros(n, dtype=np.float64)
    for pos, tf in enumerate(tfs):
        dl = len(docs[pos])
        s = 0.0
        for w in q:
            if w not in tf:
                continue
            idf = math.log(1.0 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * (tf[w] * (k1 + 1.0)) / (tf[w] + k1 * (1.0 - b + b * dl / avgdl))
        scores[pos] = s
    return scores


def mrr_from_scores(scores: np.ndarray, cand_indices: list[int], target_set: set[int]) -> float:
    order = np.argsort(-scores)
    for r, pos in enumerate(order, 1):
        if cand_indices[int(pos)] in target_set:
            return 1.0 / r
    return 0.0


def main():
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
        eval_projects.append({**p, "cutoff_fy": true_fy})

    n = len(eval_projects)
    unique_cutoffs = sorted({p["cutoff_fy"] for p in eval_projects})
    base_full_toks = {}
    for cy in unique_cutoffs:
        for u in all_uids:
            grants = [h for h in hist_by_uid[u] if int(h["fiscal_year"]) < cy]
            base_full_toks[(u, cy)] = tok(build_profile_text(grants))
    q_texts = [(p.get("title", "") + " " + p.get("sanitized_desc", "")).strip() for p in eval_projects]

    res = {"bm25_orig": []}
    prior_flags = np.zeros(n, dtype=bool)
    sub, n_mismatch, n_empty = [], 0, 0
    rng = np.random.default_rng(42)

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
        prior_ids = prior_co_pi_ids_at(hist_by_uid, a, cy, cnum)
        prior_flags[pi] = any(t in prior_ids for t in p["collaborator_user_ids"])
        a_cores = {g["core_project_num"] for g in profile_at(hist_by_uid, a, cy, cnum)}

        own_set = set(p["pi_ids"])
        docs_orig = []
        for ci in cand_idx:
            u = all_uids[ci]
            if u in own_set:
                docs_orig.append(tok(build_profile_text(profile_at(hist_by_uid, u, cy, cnum))))
            else:
                docs_orig.append(base_full_toks[(u, cy)])

        sc_bm25_orig = bm25_scores(q_texts[pi], docs_orig)
        res["bm25_orig"].append(mrr_from_scores(sc_bm25_orig, cand_idx, targets))

        shared = {}
        for pos, ci in enumerate(cand_idx):
            if ci in targets:
                own = {g["core_project_num"] for g in profile_at(hist_by_uid, all_uids[ci], cy, cnum)}
                if own & a_cores:
                    shared[pos] = (own & a_cores, sorted(own - a_cores))
        if shared:
            n_mismatch += int(not prior_flags[pi])
            n_empty += sum(not other for _, other in shared.values())
            if all(len(other) >= len(s) for s, other in shared.values()):
                def mrr_without(drop):
                    docs = list(docs_orig)
                    for pos, cores in drop.items():
                        u = all_uids[cand_idx[pos]]
                        docs[pos] = tok(build_profile_text(profile_at(hist_by_uid, u, cy, cnum, exclude_cores=cores)))
                    return mrr_from_scores(bm25_scores(q_texts[pi], docs), cand_idx, targets)

                placebo = np.mean([
                    mrr_without({k: set(rng.choice(o, len(s), replace=False).tolist()) for k, (s, o) in shared.items()})
                    for _ in range(10)
                ])
                sub.append((
                    bool(prior_flags[pi]),
                    res["bm25_orig"][-1],
                    mrr_without({k: s for k, (s, _) in shared.items()}),
                    placebo,
                ))

    print("no-prior projects with a shared core:", n_mismatch, "| targets left empty:", n_empty)
    rows = np.array([r[1:] for r in sub if r[0]], dtype=float)
    print("prior-tie subset n =", len(rows), "| orig, noshared, placebo:", rows.mean(axis=0).round(4))


if __name__ == "__main__":
    main()
