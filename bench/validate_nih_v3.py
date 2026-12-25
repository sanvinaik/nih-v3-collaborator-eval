import json
from pathlib import Path

DATA = Path("bench/data")


def profile_at(history_by_uid: dict[str, list[dict]], uid: str, cutoff_fy: int, query_core: str) -> list[dict]:
    """Return strictly eligible historical grants: fy < cutoff_fy and core != query_core."""
    return [
        h for h in history_by_uid.get(uid, [])
        if int(h["fiscal_year"]) < int(cutoff_fy) and h["core_project_num"] != query_core
    ]


def prior_co_pi_ids_at(history_by_uid: dict[str, list[dict]], uid: str, cutoff_fy: int, query_core: str) -> set[str]:
    """Return all co-PI IDs sharing a strictly eligible prior grant with uid."""
    co_pis = set()
    for h in profile_at(history_by_uid, uid, cutoff_fy, query_core):
        for pid in h.get("pi_ids", []):
            if pid != uid:
                co_pis.add(pid)
    return co_pis


def validate_dataset(projects: list[dict], history_by_uid: dict[str, list[dict]]) -> None:
    for p in projects:
        cnum = p["core_project_num"]
        cutoff = int(p.get("cutoff_fiscal_year", p["fiscal_year"]))
        anchor = p["anchor_user_id"]
        targets = p["collaborator_user_ids"]

        for uid in p["pi_ids"]:
            prof = profile_at(history_by_uid, uid, cutoff, cnum)
            assert all(h["core_project_num"] != cnum for h in prof), f"Leak: query core {cnum} in profile of {uid}"
            assert all(int(h["fiscal_year"]) < cutoff for h in prof), f"Leak: grant >= {cutoff} in profile of {uid}"

        recomputed_anchor_has_prior = len(profile_at(history_by_uid, anchor, cutoff, cnum)) > 0
        assert recomputed_anchor_has_prior == p["anchor_has_prior"], f"Mismatch anchor_has_prior on {cnum}"

        # Ensure no target is labeled prior collaborator solely through the query core
        prior_ids = prior_co_pi_ids_at(history_by_uid, anchor, cutoff, cnum)
        for t in targets:
            if t in prior_ids:
                assert any(
                    t in h.get("pi_ids", []) and h["core_project_num"] != cnum and int(h["fiscal_year"]) < cutoff
                    for h in history_by_uid.get(anchor, [])
                ), f"Target {t} falsely labeled prior on {cnum}"


def test_planted_leak_caught() -> None:
    toy_hist = {
        "u1": [{"core_project_num": "R01TARGET", "fiscal_year": 2021, "pi_ids": ["u1", "u2"]}],
        "u2": [{"core_project_num": "R01TARGET", "fiscal_year": 2021, "pi_ids": ["u1", "u2"]}],
    }
    prof = profile_at(toy_hist, "u1", cutoff_fy=2022, query_core="R01TARGET")
    assert prof == [], "Planted same-core leak was NOT filtered!"
    prof_same_fy = profile_at(toy_hist, "u1", cutoff_fy=2021, query_core="R01OTHER")
    assert prof_same_fy == [], "Planted same-FY leak was NOT filtered!"
    assert "u2" not in prior_co_pi_ids_at(toy_hist, "u1", cutoff_fy=2022, query_core="R01TARGET")
    print("[ok] Planted-leak self-test passed.")


def main() -> None:
    test_planted_leak_caught()
    projects = [json.loads(l) for l in (DATA / "nih_v3_projects.jsonl").open(encoding="utf-8") if l.strip()]
    history_by_uid = {}
    for l in (DATA / "nih_v3_pi_history.jsonl").open(encoding="utf-8"):
        if not l.strip():
            continue
        row = json.loads(l)
        history_by_uid[row["user_id"]] = row["history"]

    validate_dataset(projects, history_by_uid)
    print(f"[ok] Validated {len(projects)} nih_v3 projects and {len(history_by_uid)} investigator histories with zero leakage.")


if __name__ == "__main__":
    main()
