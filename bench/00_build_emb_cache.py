import json
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer

from bench.eval_utils import load_or_encode_hashed

DATA = Path("bench/data")
CACHE_PATH = DATA / "v3_emb_cache.npz"

MODEL_NAMES = {
    "bge": "BAAI/bge-small-en-v1.5",
    "minilm": "all-MiniLM-L6-v2",
}


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def profile_at(
    hist_by_uid: dict[str, list[dict]],
    uid: str,
    cutoff_fy: int,
    query_core: str,
) -> list[dict]:
    return [
        h
        for h in hist_by_uid.get(uid, [])
        if int(h["fiscal_year"]) < cutoff_fy and h["core_project_num"] != query_core
    ]


def build_profile_texts(grants: list[dict]) -> tuple[str, str]:
    titles = " | ".join(dict.fromkeys(g["title"] for g in grants if g.get("title")))
    terms = " ".join(dict.fromkeys(g["terms"] for g in grants if g.get("terms")))
    return titles, terms[:4000]


def main() -> None:
    t0 = time.perf_counter()

    raw_projects = load_jsonl(DATA / "nih_v3_projects.jsonl")
    raw_histories = load_jsonl(DATA / "nih_v3_pi_history.jsonl")
    hist_by_uid = {r["user_id"]: r["history"] for r in raw_histories}
    all_uids = sorted(hist_by_uid)

    # 1. Build evaluation set (same cutoff logic as 01a_main_eval.py)
    eval_projects = []
    for p in raw_projects:
        core = p["core_project_num"]
        rep_fy = int(p.get("representative_fiscal_year", p["fiscal_year"]))
        fys = [
            int(g["fiscal_year"])
            for uid in p["pi_ids"]
            for g in hist_by_uid[uid]
            if g["core_project_num"] == core
        ]
        true_first_fy = min([rep_fy] + fys)

        if not profile_at(hist_by_uid, p["anchor_user_id"], true_first_fy, core):
            continue
        if not all(profile_at(hist_by_uid, t, true_first_fy, core) for t in p["collaborator_user_ids"]):
            continue
        eval_projects.append({**p, "cutoff_fy": true_first_fy})

    # 2. Collect every unique text that 01a_main_eval.py could ever ask for
    q_texts = [
        (p.get("title", "") + " " + p.get("sanitized_desc", "")).strip()
        for p in eval_projects
    ]

    unique_cutoffs = sorted({p["cutoff_fy"] for p in eval_projects})
    profile_texts: set[str] = set()

    # Base pre-cutoff profiles
    for cutoff in unique_cutoffs:
        for uid in all_uids:
            grants = [h for h in hist_by_uid[uid] if int(h["fiscal_year"]) < cutoff]
            dom, skills = build_profile_texts(grants)
            profile_texts.add(dom)
            profile_texts.add(skills)

    # Query-specific excluded profiles for all project PIs
    for p in eval_projects:
        cutoff = p["cutoff_fy"]
        core = p["core_project_num"]
        for uid in p["pi_ids"]:
            dom, skills = build_profile_texts(profile_at(hist_by_uid, uid, cutoff, core))
            profile_texts.add(dom)
            profile_texts.add(skills)

    unique_profile_texts = sorted(profile_texts)
    print(f"[cache] Eval projects: {len(eval_projects)}")
    print(f"[cache] Queries to encode: {len(q_texts)}")
    print(f"[cache] Unique profile texts to encode: {len(unique_profile_texts)}")

    # 3. Encode once per model with SHA-256 content-hash validation
    for short_key, model_name in MODEL_NAMES.items():
        print(f"\n[embed] Loading {model_name} ...", flush=True)
        encoder = SentenceTransformer(model_name)

        t1 = time.perf_counter()
        load_or_encode_hashed(
            cache_path=CACHE_PATH,
            key=f"{short_key}_queries",
            texts=q_texts,
            model_name=model_name,
            encoder=encoder,
            batch_size=128,
        )
        print(f"  [ok] {short_key}_queries cached ({time.perf_counter() - t1:.1f}s)", flush=True)

        t2 = time.perf_counter()
        load_or_encode_hashed(
            cache_path=CACHE_PATH,
            key=f"{short_key}_profiles",
            texts=unique_profile_texts,
            model_name=model_name,
            encoder=encoder,
            batch_size=128,
        )
        print(f"  [ok] {short_key}_profiles cached ({time.perf_counter() - t2:.1f}s)", flush=True)

    # 4. Save text-to-index lookup alongside the cache
    lookup_path = DATA / "v3_emb_cache_texts.json"
    with lookup_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "unique_profile_texts": unique_profile_texts,
                "queries": q_texts,
            },
            f,
        )

    print(f"\n[done] Saved hash-validated embeddings -> {CACHE_PATH}")
    print(f"[done] Saved text lookup index -> {lookup_path}")
    print(f"[done] Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()