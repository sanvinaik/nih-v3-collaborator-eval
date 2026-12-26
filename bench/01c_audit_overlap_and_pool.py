import json
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path("bench/data")


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}, line {line_no}: {exc}") from exc
    return records


def profile_at(hist: dict[str, list[dict]], uid: str, cutoff_fy: int, core_num: str) -> list[dict]:
    return [
        g for g in hist.get(uid, [])
        if int(g["fiscal_year"]) < cutoff_fy and g["core_project_num"] != core_num
    ]


def prior_ids_at(hist: dict[str, list[dict]], uid: str, cutoff_fy: int, core_num: str) -> set[str]:
    return {
        pid
        for g in profile_at(hist, uid, cutoff_fy, core_num)
        for pid in g.get("pi_ids", [])
        if pid != uid
    }


def summarize_dist(label: str, values: list[int]) -> None:
    arr = np.asarray(values, dtype=float)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    print(
        f"  {label:<12}: n={len(arr)}, min={int(arr.min())}, "
        f"p25={q25:.1f}, median={q50:.1f}, mean={arr.mean():.2f}, "
        f"p75={q75:.1f}, max={int(arr.max())}"
    )


def main() -> None:
    raw_projects = load_jsonl(DATA / "nih_v3_projects.jsonl")
    raw_histories = load_jsonl(DATA / "nih_v3_pi_history.jsonl")

    hist = {r["user_id"]: r["history"] for r in raw_histories}
    uids = sorted(hist)

    # 1. Project eligibility funnel
    n_total = len(raw_projects)
    n_anchor_prior = 0
    n_all_pis_prior = 0
    eval_projects = []

    for p in raw_projects:
        core = p["core_project_num"]
        anchor = p["anchor_user_id"]
        targets = p["collaborator_user_ids"]
        pi_ids = p["pi_ids"]

        if anchor not in hist or any(t not in hist for t in targets):
            continue

        rep_fy = int(p.get("representative_fiscal_year", p["fiscal_year"]))
        project_fys = [
            int(g["fiscal_year"])
            for u in pi_ids
            for g in hist.get(u, [])
            if g["core_project_num"] == core
        ]
        cutoff_fy = min([rep_fy] + project_fys) if project_fys else rep_fy

        if profile_at(hist, anchor, cutoff_fy, core):
            n_anchor_prior += 1
        if all(profile_at(hist, u, cutoff_fy, core) for u in pi_ids):
            n_all_pis_prior += 1

        if profile_at(hist, anchor, cutoff_fy, core) and all(
            profile_at(hist, t, cutoff_fy, core) for t in targets
        ):
            eval_projects.append({**p, "cutoff_fy": cutoff_fy})

    print("=== 1. PROJECT ELIGIBILITY FUNNEL ===")
    print(f"  Total unique core projects in file      : {n_total}")
    print(f"  Anchor has >=1 pre-cutoff grant         : {n_anchor_prior}")
    print(f"  All listed PIs have >=1 pre-cutoff grant: {n_all_pis_prior}")
    print(f"  Eligible eval (anchor + all targets)    : {len(eval_projects)}")

    # 2. Candidate pool distribution + overlap stats + the 11 no-prior shared-core cases
    pool_all, pool_prior, pool_noprior = [], [], []
    anchor_counts = Counter()
    target_counts = Counter()
    core_counts = Counter()
    noprior_shared_cases = []

    for p in eval_projects:
        core = p["core_project_num"]
        cutoff_fy = p["cutoff_fy"]
        anchor = p["anchor_user_id"]
        targets = p["collaborator_user_ids"]

        anchor_counts[anchor] += 1
        core_counts[core] += 1
        for t in targets:
            target_counts[t] += 1

        pool_size = sum(
            1 for u in uids
            if u != anchor and profile_at(hist, u, cutoff_fy, core)
        )
        pool_all.append(pool_size)

        pids = prior_ids_at(hist, anchor, cutoff_fy, core)
        is_prior = any(t in pids for t in targets)
        (pool_prior if is_prior else pool_noprior).append(pool_size)

        # Check shared core_project_num between anchor and targets
        anchor_prof = profile_at(hist, anchor, cutoff_fy, core)
        anchor_cores = {g["core_project_num"] for g in anchor_prof}

        shared_hits = []
        for t in targets:
            t_prof = profile_at(hist, t, cutoff_fy, core)
            t_cores = {g["core_project_num"] for g in t_prof}
            overlap = sorted(anchor_cores & t_cores)
            if overlap and not is_prior:
                shared_hits.append((t, overlap, anchor_prof, t_prof))

        if shared_hits:
            noprior_shared_cases.append((core, cutoff_fy, anchor, shared_hits))

    print("\n=== 2. CANDIDATE POOL SIZE DISTRIBUTION ===")
    summarize_dist("All", pool_all)
    summarize_dist("Prior-Tie", pool_prior)
    summarize_dist("No-Prior", pool_noprior)

    print("\n=== 3. OVERLAP & DEPENDENCE STRUCTURE ===")
    print(
        f"  Anchors : {len(anchor_counts)} unique | "
        f"{sum(c >= 2 for c in anchor_counts.values())} appear >=2x | "
        f"max={max(anchor_counts.values())}"
    )
    print(
        f"  Targets : {len(target_counts)} unique | "
        f"{sum(target_counts.values())} total slots | "
        f"{sum(c >= 2 for c in target_counts.values())} appear >=2x | "
        f"max={max(target_counts.values())}"
    )
    print(
        f"  Cores   : {len(core_counts)} unique | "
        f"{sum(c >= 2 for c in core_counts.values())} appear >=2x | "
        f"max={max(core_counts.values())}"
    )

    print(f"\n=== 4. NO-PRIOR PROJECTS WITH SHARED CORE ({len(noprior_shared_cases)} cases) ===")
    for core, cutoff_fy, anchor, hits in noprior_shared_cases:
        print(f"\n  Eval core={core} (cutoff FY={cutoff_fy}), anchor={anchor}")
        for t, overlap, a_prof, t_prof in hits:
            print(f"    target={t} | shared cores={overlap}")
            for sc in overlap:
                a_recs = [(g["fiscal_year"], g.get("pi_ids", [])) for g in a_prof if g["core_project_num"] == sc]
                t_recs = [(g["fiscal_year"], g.get("pi_ids", [])) for g in t_prof if g["core_project_num"] == sc]
                print(f"      shared={sc}:")
                print(f"        anchor records: {a_recs}")
                print(f"        target records: {t_recs}")


if __name__ == "__main__":
    main()
