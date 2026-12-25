import unittest
from unittest.mock import patch

from bench import fetch_nih_v3 as mod


def _make_fake_pages(total: int, page_size: int, kind: str = "project", drop_total: bool = False, invalid_idx: set[int] | None = None):
    invalid_idx = invalid_idx or set()
    calls = []

    def fake_post(payload, retries=3):
        offset = payload["offset"]
        limit = payload["limit"]
        calls.append(offset)
        end = min(offset + limit, total)
        batch = []
        for i in range(offset, end):
            if kind == "project":
                batch.append({
                    "project_num": f"1R01AA{i:06d}-01",
                    "core_project_num": f"R01AA{i:06d}",
                    "fiscal_year": 2022,
                    "project_title": f"Title {i}",
                    "abstract_text": f"Abstract {i}",
                    "principal_investigators": [{"profile_id": 100}, {"profile_id": 200}],
                })
            else:
                rec = {
                    "project_num": f"1R01BB{i:06d}-01",
                    "core_project_num": f"R01BB{i:06d}",
                    "fiscal_year": 2020,
                    "project_title": f"Hist {i}",
                    "terms": ["ml", "imaging"] if i % 2 == 0 else "ml; imaging",
                    "principal_investigators": [{"profile_id": 100}],
                }
                if i in invalid_idx:
                    rec["fiscal_year"] = None
                batch.append(rec)
        meta = {} if drop_total else {"total": total}
        return {"meta": meta, "results": batch}

    return fake_post, calls


class TestFetchNihV3(unittest.TestCase):
    def test_search_paginates_250_records(self):
        fake_post, _ = _make_fake_pages(250, 100, kind="project")
        with patch.object(mod, "post_with_retry", side_effect=fake_post):
            rows, status = mod.search_projects_paginated(["ml"], page_size=100)
        self.assertEqual(len(rows), 250)
        self.assertTrue(status["complete"])
        self.assertEqual(status["api_total"], 250)

    def test_history_paginates_250_records_and_normalizes_terms(self):
        fake_post, _ = _make_fake_pages(250, 100, kind="history")
        with patch.object(mod, "post_with_retry", side_effect=fake_post):
            rows, info = mod.fetch_pi_history_complete(100, page_size=100)
        self.assertEqual(len(rows), 250)
        self.assertEqual(info["retrieval_status"], "complete")
        self.assertEqual(info["record_status"], "all_valid")
        self.assertEqual(rows[0]["terms"], "ml imaging")

    def test_missing_meta_total_flagged(self):
        fake_post, _ = _make_fake_pages(120, 100, kind="project", drop_total=True)
        with patch.object(mod, "post_with_retry", side_effect=fake_post):
            _, status = mod.search_projects_paginated(["ml"], page_size=100)
        self.assertFalse(status["meta_total_present"])
        self.assertFalse(status["complete"])

    def test_invalid_history_records_marked_some_discarded(self):
        fake_post, _ = _make_fake_pages(120, 100, kind="history", invalid_idx={5, 10, 15, 20})
        with patch.object(mod, "post_with_retry", side_effect=fake_post):
            rows, info = mod.fetch_pi_history_complete(100, page_size=100)
        self.assertEqual(info["retrieval_status"], "complete")
        self.assertEqual(info["record_status"], "some_discarded")
        self.assertEqual(info["discarded_missing_fields"], 4)
        self.assertEqual(len(rows), 116)

    def test_deterministic_representative_selection(self):
        r1 = {"fiscal_year": 2021, "project_num": "5R01AA000001-03"}
        r2 = {"fiscal_year": 2021, "project_num": "5R01AA000001-02"}
        r3 = {"fiscal_year": 2022, "project_num": "5R01AA000001-04"}
        chosen = mod.select_representative_project([r3, r1, r2])
        self.assertEqual(chosen["project_num"], "5R01AA000001-02")

    def test_core_num_audit_prefers_api(self):
        audit = {"fallback_used": 0, "fallback_mismatch_vs_api": 0, "unresolvable_core_num": 0}
        c, used_fb = mod.resolve_core_num("R01AA000001", "5R01AA000001-03", audit)
        self.assertEqual(c, "R01AA000001")
        self.assertFalse(used_fb)
        self.assertEqual(audit["fallback_used"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
