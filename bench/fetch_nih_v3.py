import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests

API_URL = "https://api.reporter.nih.gov/v2/projects/search"
OUT_DIR = Path("bench/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED_QUERIES = [
    ["virtual reality", "rehabilitation"],
    ["machine learning", "oncology", "clinical"],
    ["robotics", "surgery", "sensor"],
    ["wearable", "neurology", "signal processing"],
    ["bioengineering", "drug delivery", "imaging"],
    ["artificial intelligence", "radiology", "workflow"],
    ["telemedicine", "mental health", "mobile"],
    ["deep learning", "pathology", "biomarker"],
    ["natural language processing", "electronic health record"],
    ["brain computer interface", "decoding"],
    ["genomics", "single cell", "machine learning"],
    ["biomechanics", "exoskeleton", "stroke"],
    ["ultrasound", "image reconstruction", "neural network"],
    ["cardiology", "wearable", "arrhythmia"],
    ["ophthalmology", "optical coherence tomography", "deep learning"],
    ["federated learning", "healthcare", "privacy"],
    ["surgical simulation", "haptics", "training"],
    ["digital twin", "precision medicine", "modeling"],
]


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return " ".join(str(x).strip() for x in value if x is not None and str(x).strip())
    return str(value).strip()


def derive_core_num(pid: str) -> str:
    s = (pid or "").strip()
    s = re.sub(r"^[0-9]", "", s)
    s = re.sub(r"-\d{2}[A-Z0-9]*$", "", s)
    return s


def resolve_core_num(
    api_core: Any, project_num: str, audit: dict[str, int]
) -> tuple[str, bool]:
    """Prefer API CoreProjectNum; track & validate any fallback derivation."""
    c_api = normalize_text(api_core)
    c_fb = derive_core_num(project_num)
    if c_api:
        if c_fb and c_api != c_fb:
            audit["fallback_mismatch_vs_api"] += 1
        return c_api, False
    if c_fb:
        audit["fallback_used"] += 1
        return c_fb, True
    audit["unresolvable_core_num"] += 1
    return "", True


def post_with_retry(payload: dict[str, Any], retries: int = 3) -> dict[str, Any]:
    for attempt in range(retries):
        resp = requests.post(API_URL, json=payload, timeout=30)
        if resp.status_code in (500, 502, 503, 504) and attempt < retries - 1:
            time.sleep(2.0 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("Unreachable retry loop exit")


def search_projects_paginated(
    advanced_text: list[str], page_size: int = 100
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch ALL matching project records with explicit completeness verification."""
    out: list[dict[str, Any]] = []
    offset = 0
    api_total: int | None = None
    meta_total_present = True
    meta_total_stable = True
    error: str | None = None

    try:
        while True:
            payload = {
                "criteria": {
                    "advanced_text_search": {
                        "operator": "and",
                        "search_field": "all",
                        "search_text": " ".join(advanced_text),
                    },
                    "fiscal_years": [2020, 2021, 2022, 2023, 2024, 2025],
                },
                "include_fields": [
                    "ProjectNum", "CoreProjectNum", "ProjectTitle", "AbstractText",
                    "FiscalYear", "PrincipalInvestigators", "Terms",
                ],
                "offset": offset,
                "limit": page_size,
                "sort_field": "project_start_date",
                "sort_order": "desc",
            }
            data = post_with_retry(payload)
            meta = data.get("meta") or {}
            page_total = meta.get("total")
            if page_total is None:
                meta_total_present = False
                break
            page_total_int = int(page_total)
            if api_total is None:
                api_total = page_total_int
            elif page_total_int != api_total:
                meta_total_stable = False

            batch = data.get("results") or []
            if not batch:
                break
            out.extend(batch)
            offset += len(batch)
            if offset >= api_total or len(batch) < page_size:
                break
            time.sleep(0.1)
    except Exception as e:
        error = str(e)

    complete = (
        error is None
        and meta_total_present
        and api_total is not None
        and len(out) == api_total
    )
    status = {
        "api_total": api_total,
        "fetched": len(out),
        "meta_total_present": meta_total_present,
        "meta_total_stable": meta_total_stable,
        "complete": complete,
        "error": error,
    }
    return out, status


def fetch_pi_history_complete(
    profile_id: int, page_size: int = 100
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch ALL history records for a PI, separating retrieval vs record validity."""
    out: list[dict[str, Any]] = []
    offset = 0
    api_total: int | None = None
    meta_total_present = True
    meta_total_stable = True
    raw_returned = 0
    discarded_missing_fields = 0
    core_audit = {
        "fallback_used": 0,
        "fallback_mismatch_vs_api": 0,
        "unresolvable_core_num": 0,
    }
    error: str | None = None

    try:
        while True:
            payload = {
                "criteria": {"pi_profile_ids": [profile_id]},
                "include_fields": [
                    "ProjectNum", "CoreProjectNum", "ProjectTitle",
                    "FiscalYear", "PrincipalInvestigators", "Terms",
                ],
                "offset": offset,
                "limit": page_size,
                "sort_field": "fiscal_year",
                "sort_order": "desc",
            }
            data = post_with_retry(payload)
            meta = data.get("meta") or {}
            page_total = meta.get("total")
            if page_total is None:
                meta_total_present = False
                break
            page_total_int = int(page_total)
            if api_total is None:
                api_total = page_total_int
            elif page_total_int != api_total:
                meta_total_stable = False

            batch = data.get("results") or []
            if not batch:
                break
            raw_returned += len(batch)
            for h in batch:
                pnum = normalize_text(h.get("project_num"))
                cnum, _ = resolve_core_num(h.get("core_project_num"), pnum, core_audit)
                fy = h.get("fiscal_year")
                if not cnum or not pnum or fy is None:
                    discarded_missing_fields += 1
                    continue
                out.append({
                    "project_num": pnum,
                    "core_project_num": cnum,
                    "fiscal_year": int(fy),
                    "title": normalize_text(h.get("project_title")),
                    "terms": normalize_text(h.get("terms")),
                    "pi_ids": sorted({
                        str(int(p["profile_id"]))
                        for p in (h.get("principal_investigators") or [])
                        if p.get("profile_id") is not None
                    }),
                })
            offset += len(batch)
            if offset >= api_total or len(batch) < page_size:
                break
            time.sleep(0.08)
    except Exception as e:
        error = str(e)

    if error is not None or not meta_total_present or api_total is None:
        retrieval_status = "failed"
    elif raw_returned == api_total:
        retrieval_status = "complete"
    else:
        retrieval_status = "truncated"

    if raw_returned == 0:
        record_status = "all_valid" if retrieval_status == "complete" and api_total == 0 else "none_valid"
    elif discarded_missing_fields == 0:
        record_status = "all_valid"
    elif len(out) == 0:
        record_status = "none_valid"
    else:
        record_status = "some_discarded"

    info = {
        "retrieval_status": retrieval_status,
        "record_status": record_status,
        "api_total": api_total,
        "meta_total_present": meta_total_present,
        "meta_total_stable": meta_total_stable,
        "raw_returned": raw_returned,
        "accepted_records": len(out),
        "discarded_missing_fields": discarded_missing_fields,
        "core_num_audit": core_audit,
        "error": error,
    }
    return out, info


def select_representative_project(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic selection: earliest fiscal year within window, then project_num."""
    return sorted(
        recs,
        key=lambda x: (int(x["fiscal_year"]), normalize_text(x.get("project_num"))),
    )[0]


def main() -> None:
    total_search_appearances = 0
    search_status_by_query: dict[str, dict[str, Any]] = {}
    project_core_audit = {
        "fallback_used": 0,
        "fallback_mismatch_vs_api": 0,
        "unresolvable_core_num": 0,
    }

    project_year_records: dict[str, dict[str, Any]] = {}
    query_sets_by_pnum: dict[str, set[str]] = defaultdict(set)
    query_sets_by_core: dict[str, set[str]] = defaultdict(set)

    for terms in SEED_QUERIES:
        q_label = " | ".join(terms)
        print(f"[fetch] Querying (paginated): {terms}")
        results, q_status = search_projects_paginated(terms, page_size=100)
        search_status_by_query[q_label] = q_status
        print(f"  meta.total={q_status['api_total']}, fetched={q_status['fetched']}, complete={q_status['complete']}")

        for r in results:
            total_search_appearances += 1
            pis = [pi for pi in (r.get("principal_investigators") or []) if pi.get("profile_id") is not None]
            if len(pis) < 2:
                continue
            pnum = normalize_text(r.get("project_num"))
            cnum, _ = resolve_core_num(r.get("core_project_num"), pnum, project_core_audit)
            fy = r.get("fiscal_year")
            if not pnum or not cnum or fy is None:
                continue
            if not (normalize_text(r.get("project_title")) and normalize_text(r.get("abstract_text"))):
                continue
            query_sets_by_pnum[pnum].add(q_label)
            query_sets_by_core[cnum].add(q_label)
            if pnum not in project_year_records:
                r["_resolved_core_project_num"] = cnum
                project_year_records[pnum] = r
        time.sleep(0.2)

    incomplete_queries = [q for q, st in search_status_by_query.items() if not st["complete"]]
    by_core: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pnum, r in project_year_records.items():
        by_core[r["_resolved_core_project_num"]].append(r)

    multi_year_core_groups = sum(
        1 for recs in by_core.values()
        if len({int(x["fiscal_year"]) for x in recs}) > 1
    )
    selected_by_core = {cnum: select_representative_project(recs) for cnum, recs in by_core.items()}

    print(
        f"\n[dedup] appearances={total_search_appearances} | "
        f"unique multi-PI project-years={len(project_year_records)} | "
        f"unique core projects={len(selected_by_core)} | "
        f"multi-year core groups={multi_year_core_groups} | "
        f"incomplete_queries={len(incomplete_queries)}"
    )

    pi_ids = sorted({
        int(pi["profile_id"])
        for r in selected_by_core.values()
        for pi in (r.get("principal_investigators") or [])
        if pi.get("profile_id") is not None
    })
    print(f"[history] Fetching COMPLETE grant-level histories for {len(pi_ids)} investigators...")

    pi_hist_out: dict[str, list[dict[str, Any]]] = {}
    pi_status_out: dict[str, dict[str, Any]] = {}
    pi_retrieval_counts = defaultdict(int)
    pi_record_counts = defaultdict(int)

    for idx, pid in enumerate(pi_ids, 1):
        uid = str(pid)
        hist, info = fetch_pi_history_complete(pid, page_size=100)
        pi_hist_out[uid] = hist
        pi_status_out[uid] = info
        pi_retrieval_counts[info["retrieval_status"]] += 1
        pi_record_counts[info["record_status"]] += 1
        if idx % 50 == 0 or idx == len(pi_ids):
            print(
                f"  fetched {idx}/{len(pi_ids)} | "
                f"retrieval={dict(pi_retrieval_counts)} | records={dict(pi_record_counts)}"
            )
        time.sleep(0.08)

    projects_out = []
    exclusions = defaultdict(int)
    for cnum in sorted(selected_by_core.keys()):
        r = selected_by_core[cnum]
        pnum = normalize_text(r.get("project_num"))
        fy = int(r["fiscal_year"])
        pi_profile_ids = list(dict.fromkeys(
            str(int(pi["profile_id"]))
            for pi in (r.get("principal_investigators") or [])
            if pi.get("profile_id") is not None
        ))
        if len(pi_profile_ids) < 2:
            exclusions["fewer_than_2_pis"] += 1
            continue

        ret_statuses = [pi_status_out[u]["retrieval_status"] for u in pi_profile_ids]
        rec_statuses = [pi_status_out[u]["record_status"] for u in pi_profile_ids]

        if any(s == "failed" for s in ret_statuses):
            exclusions["pi_history_retrieval_failed"] += 1
            continue
        if any(s == "truncated" for s in ret_statuses):
            exclusions["pi_history_retrieval_truncated"] += 1
            continue
        if any(s != "all_valid" for s in rec_statuses):
            exclusions["pi_history_has_discarded_records"] += 1
            continue

        anchor_uid = pi_profile_ids[0]
        target_uids = pi_profile_ids[1:]
        anchor_has_prior = any(
            h["core_project_num"] != cnum and h["fiscal_year"] < fy
            for h in pi_hist_out[anchor_uid]
        )
        all_targets_have_prior = all(
            any(h["core_project_num"] != cnum and h["fiscal_year"] < fy for h in pi_hist_out[u])
            for u in target_uids
        )

        projects_out.append({
            "project_id": f"nih_{pnum}",
            "project_num": pnum,
            "core_project_num": cnum,
            "fiscal_year": fy,
            "n_project_year_records_for_core": len(by_core[cnum]),
            "query_sets_for_selected_project_year": sorted(query_sets_by_pnum[pnum]),
            "query_sets_for_core_project": sorted(query_sets_by_core[cnum]),
            "title": normalize_text(r.get("project_title")),
            "sanitized_desc": normalize_text(r.get("abstract_text"))[:2500],
            "pi_ids": pi_profile_ids,
            "anchor_user_id": anchor_uid,
            "collaborator_user_ids": target_uids,
            "anchor_has_prior": anchor_has_prior,
            "all_targets_have_prior": all_targets_have_prior,
        })

    h_path = OUT_DIR / "nih_v3_pi_history.jsonl"
    p_path = OUT_DIR / "nih_v3_projects.jsonl"
    m_path = OUT_DIR / "nih_v3_meta.json"

    used_uids = sorted({uid for p in projects_out for uid in p["pi_ids"]})
    with h_path.open("w", encoding="utf-8") as f:
        for uid in used_uids:
            f.write(json.dumps({
                "user_id": uid,
                "retrieval_status": pi_status_out[uid]["retrieval_status"],
                "record_status": pi_status_out[uid]["record_status"],
                "audit": pi_status_out[uid],
                "history": pi_hist_out[uid],
            }) + "\n")
    with p_path.open("w", encoding="utf-8") as f:
        for p in projects_out:
            f.write(json.dumps(p) + "\n")

    meta = {
        "dataset_complete": len(incomplete_queries) == 0,
        "incomplete_queries": incomplete_queries,
        "total_search_appearances": total_search_appearances,
        "unique_multi_pi_project_year_records": len(project_year_records),
        "unique_core_projects": len(selected_by_core),
        "multi_year_core_project_groups": multi_year_core_groups,
        "project_core_num_audit": project_core_audit,
        "unique_investigators_fetched": len(pi_ids),
        "pi_retrieval_status_counts": dict(pi_retrieval_counts),
        "pi_record_status_counts": dict(pi_record_counts),
        "exclusions_by_reason": dict(exclusions),
        "projects_saved_with_complete_valid_history": len(projects_out),
        "projects_anchor_has_prior": sum(1 for p in projects_out if p["anchor_has_prior"]),
        "projects_all_pis_have_prior": sum(1 for p in projects_out if p["anchor_has_prior"] and p["all_targets_have_prior"]),
        "search_status_by_query": search_status_by_query,
    }
    m_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n[done] nih_v3 dataset-construction audit saved!")
    print(json.dumps({k: v for k, v in meta.items() if k != "search_status_by_query"}, indent=2))


if __name__ == "__main__":
    main()
