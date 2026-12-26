import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from bench.eval_utils import tie_aware_mrr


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


# ============================================================
# TEXT / PROFILE HELPERS
# ============================================================

def load_jsonl(path: Path) -> list[dict]:
    rows = []

    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_no}: {exc}"
                ) from exc

    return rows


def load_history(path: Path) -> dict[str, list[dict]]:
    hist = {}

    for row in load_jsonl(path):
        uid = row["user_id"]

        if uid in hist:
            raise ValueError(f"Duplicate investigator history: {uid}")

        hist[uid] = row["history"]

    return hist


def tok(s: str) -> list[str]:
    return [
        w for w in re.findall(r"[a-z0-9]+", (s or "").lower())
        if len(w) > 2 and w not in STOP
    ]


def bcos(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    return np.clip((1.0 + (mat @ vec)) * 0.5, 0.0, 1.0)


def profile_at(
    h: dict[str, list[dict]],
    u: str,
    cy: int,
    cnum: str,
    ex: set[str] | None = None,
) -> list[dict]:
    return [
        g for g in h.get(u, [])
        if int(g["fiscal_year"]) < cy
        and g["core_project_num"] != cnum
        and (not ex or g["core_project_num"] not in ex)
    ]


def build_dom_skills(
    grants: list[dict],
) -> tuple[str, str, str]:
    dom = " | ".join(
        dict.fromkeys(g["title"] for g in grants if g.get("title"))
    )

    skills = " ".join(
        dict.fromkeys(g["terms"] for g in grants if g.get("terms"))
    )[:4000]

    return dom.strip(), skills.strip(), f"{dom} {skills}".strip()


def prior_ids(
    h: dict[str, list[dict]],
    u: str,
    cy: int,
    cnum: str,
) -> set[str]:
    return {
        pid
        for g in profile_at(h, u, cy, cnum)
        for pid in g.get("pi_ids", [])
        if pid != u
    }


def trunc_wp(text: str, tokenizer, max_len: int = 256) -> str:
    ids = tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_len,
    )

    return tokenizer.decode(ids, skip_special_tokens=True)


# ============================================================
# BM25
# ============================================================

def bm25_scores(
    q_toks: list[str],
    docs: list[list[str]],
) -> np.ndarray:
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

            idf = math.log(
                1.0 + (n - df[w] + 0.5) / (df[w] + 0.5)
            )

            numerator = tf[w] * (BM25_K1 + 1.0)

            denominator = (
                tf[w]
                + BM25_K1 * (
                    1.0 - BM25_B + BM25_B * dl / avgdl
                )
            )

            score += idf * numerator / denominator

        sc[pos] = score

    return sc


# ============================================================
# TIE-AWARE MRR
# ============================================================

def mrr_from_scores(
    sc: np.ndarray,
    cidx: list[int],
    tgt: set[int],
) -> float:
    if len(sc) != len(cidx):
        raise ValueError(
            f"Score/candidate length mismatch: {len(sc)} vs {len(cidx)}"
        )

    if not tgt:
        return 0.0

    target_positions = [
        pos for pos, candidate_idx in enumerate(cidx)
        if candidate_idx in tgt
    ]

    if not target_positions:
        return 0.0

    return float(tie_aware_mrr(sc, target_positions)[0])


# ============================================================
# CLUSTER BOOTSTRAP
# ============================================================

def cluster_boot_diff_null(
    vec: np.ndarray,
    mask: np.ndarray,
    anchor_ids: list[str],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
):
    vec = np.asarray(vec, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    anchor_ids = np.asarray(anchor_ids)

    if vec.ndim != 1 or mask.ndim != 1:
        raise ValueError("vec and mask must be one-dimensional.")

    if len(vec) != len(mask) or len(vec) != len(anchor_ids):
        raise ValueError("vec, mask, and anchor_ids must have equal lengths.")

    if not np.all(np.isfinite(vec)):
        raise ValueError("Bootstrap input contains non-finite values.")

    if mask.sum() == 0 or (~mask).sum() == 0:
        raise ValueError("Both comparison groups must be nonempty.")

    clusters = defaultdict(list)

    for i, anchor in enumerate(anchor_ids):
        clusters[anchor].append(i)

    keys = list(clusters.keys())
    n_clusters = len(keys)

    if n_clusters < 2:
        raise ValueError("At least two distinct anchors are required.")

    m1 = float(np.mean(vec[mask]))
    m0 = float(np.mean(vec[~mask]))

    observed = m1 - m0

    # Group-centered null distribution.
    vec_null = vec.copy()
    vec_null[mask] -= m1
    vec_null[~mask] -= m0

    rng = np.random.default_rng(seed)

    boots = []
    boots_null = []

    for _ in range(n_boot):
        sampled_clusters = rng.integers(
            0,
            n_clusters,
            size=n_clusters,
        )

        idx = []

        for sampled_idx in sampled_clusters:
            idx.extend(clusters[keys[sampled_idx]])

        idx = np.asarray(idx, dtype=np.int64)

        sampled_mask = mask[idx]

        if sampled_mask.sum() == 0 or (~sampled_mask).sum() == 0:
            continue

        sampled_values = vec[idx]
        sampled_null = vec_null[idx]

        boot_stat = (
            np.mean(sampled_values[sampled_mask])
            - np.mean(sampled_values[~sampled_mask])
        )

        null_stat = (
            np.mean(sampled_null[sampled_mask])
            - np.mean(sampled_null[~sampled_mask])
        )

        boots.append(float(boot_stat))
        boots_null.append(float(null_stat))

    if not boots:
        raise ValueError(
            "No valid bootstrap replicates. Check group/cluster structure."
        )

    lo, hi = np.percentile(boots, [2.5, 97.5])

    # Add-one correction for the empirical two-sided p-value.
    extreme = np.sum(np.abs(boots_null) >= abs(observed))
    p_value = (1.0 + extreme) / (1.0 + len(boots_null))

    return (
        float(observed),
        float(lo),
        float(hi),
        float(p_value),
    )


# ============================================================
# EMBEDDING CACHE
# ============================================================

def validate_embedding_matrix(
    mat: np.ndarray,
    expected_rows: int,
    cache_key: str,
) -> None:
    if mat.ndim != 2:
        raise ValueError(
            f"{cache_key} embedding matrix must be two-dimensional."
        )

    if mat.shape[0] != expected_rows:
        raise ValueError(
            f"{cache_key} row count mismatch: "
            f"{mat.shape[0]} vs {expected_rows}"
        )

    if not np.all(np.isfinite(mat)):
        raise ValueError(
            f"{cache_key} embedding matrix contains non-finite values."
        )

    norms = np.linalg.norm(mat, axis=1)

    if not np.allclose(norms, 1.0, atol=2e-2):
        raise ValueError(
            f"{cache_key} embeddings do not appear normalized. "
            "The scoring function assumes cosine-compatible embeddings."
        )


def load_or_encode(
    ut_list: list[str],
    model_name: str,
    cache_key: str,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, int]]:
    t2i = {t: i for i, t in enumerate(ut_list)}

    mat_key = f"{cache_key}_mat"
    text_key = f"{cache_key}_texts"

    if CACHE_PATH.exists():
        with np.load(CACHE_PATH, allow_pickle=False) as data:
            keys = set(data.files)

            if mat_key in keys and text_key in keys:
                cached_texts = data[text_key].tolist()

                if cached_texts == ut_list:
                    mat = data[mat_key]

                    validate_embedding_matrix(
                        mat,
                        len(ut_list),
                        cache_key,
                    )

                    print(
                        f"[cache hit] Loaded {cache_key}: "
                        f"{len(ut_list)} aligned texts",
                        flush=True,
                    )

                    return mat, t2i

                print(
                    f"[cache invalid] {cache_key} text ordering differs. "
                    "Re-encoding this embedding set.",
                    flush=True,
                )

            else:
                print(
                    f"[cache invalid] {cache_key} has no text-order metadata. "
                    "Re-encoding this embedding set.",
                    flush=True,
                )

    print(
        f"[encode] Encoding {len(ut_list)} texts with {model_name}...",
        flush=True,
    )

    enc = SentenceTransformer(model_name)

    mat = enc.encode(
        ut_list,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    validate_embedding_matrix(
        mat,
        len(ut_list),
        cache_key,
    )

    existing = {}

    if CACHE_PATH.exists():
        with np.load(CACHE_PATH, allow_pickle=False) as data:
            existing = {
                key: data[key]
                for key in data.files
                if key not in {mat_key, text_key, f"{cache_key}_n"}
            }

    existing[mat_key] = mat
    existing[text_key] = np.asarray(ut_list, dtype=np.str_)
    existing[f"{cache_key}_n"] = np.array(
        len(ut_list),
        dtype=np.int64,
    )

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        CACHE_PATH,
        **existing,
    )

    print(
        f"[cache save] Saved {cache_key} to {CACHE_PATH}",
        flush=True,
    )

    return mat, t2i


# ============================================================
# EVALUATION HELPERS
# ============================================================

def subgroup_mean(values: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")

    return float(np.mean(values[mask]))


def print_subgroup_metrics(
    label: str,
    values: np.ndarray,
    mask: np.ndarray,
) -> None:
    print(
        f"{label:<14}: "
        f"{subgroup_mean(values, np.ones(len(values), dtype=bool)):.4f} | "
        f"{subgroup_mean(values, mask):.4f} | "
        f"{subgroup_mean(values, ~mask):.4f}"
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    projects_path = DATA / "nih_v3_projects.jsonl"
    history_path = DATA / "nih_v3_pi_history.jsonl"

    raw = load_jsonl(projects_path)
    hist = load_history(history_path)

    uids = sorted(hist)
    u2i = {u: i for i, u in enumerate(uids)}

    # --------------------------------------------------------
    # 1. Build temporally valid evaluation projects
    # --------------------------------------------------------

    ep = []

    for p in raw:
        cnum = p["core_project_num"]
        rf = int(
            p.get(
                "representative_fiscal_year",
                p["fiscal_year"],
            )
        )

        project_fys = [
            int(g["fiscal_year"])
            for u in p["pi_ids"]
            for g in hist.get(u, [])
            if g["core_project_num"] == cnum
        ]

        if not project_fys:
            raise ValueError(
                f"No matching PI history for project {cnum}. "
                "Cannot establish its first fiscal year."
            )

        cutoff_fy = min([rf] + project_fys)

        anchor = p["anchor_user_id"]
        targets = list(p["collaborator_user_ids"])

        missing_users = [
            u for u in [anchor] + targets
            if u not in hist
        ]

        if missing_users:
            raise ValueError(
                f"Missing investigator histories for project {cnum}: "
                f"{missing_users}"
            )

        if not profile_at(hist, anchor, cutoff_fy, cnum):
            continue

        if not all(
            profile_at(hist, t, cutoff_fy, cnum)
            for t in targets
        ):
            continue

        ep.append({
            **p,
            "cutoff_fy": cutoff_fy,
        })

    n = len(ep)

    if n == 0:
        raise ValueError("No temporally valid evaluation projects.")

    anchors = [p["anchor_user_id"] for p in ep]

    q_texts = [
        (
            p.get("title", "")
            + " "
            + p.get("sanitized_desc", "")
        ).strip()
        for p in ep
    ]

    cutoffs = sorted({
        p["cutoff_fy"]
        for p in ep
    })

    print(
        f"[load] n={n} primary NIH projects | "
        f"{len(uids)} investigators",
        flush=True,
    )

    # --------------------------------------------------------
    # 2. Construct candidate base profiles
    # --------------------------------------------------------

    base_dom = {}
    base_sk = {}
    base_full = {}

    # Keep empty strings. They need real cached embeddings too.
    all_texts = set(q_texts)

    for cy in cutoffs:
        for u in uids:
            grants = [
                g for g in hist[u]
                if int(g["fiscal_year"]) < cy
            ]

            d, s, f = build_dom_skills(grants)

            base_dom[(u, cy)] = d
            base_sk[(u, cy)] = s
            base_full[(u, cy)] = f

            all_texts.update((d, s, f))

    # --------------------------------------------------------
    # 3. Construct shared-core sets and all required texts
    # --------------------------------------------------------

    shared_by_project = []

    for p in ep:
        cy = p["cutoff_fy"]
        cnum = p["core_project_num"]
        anchor = p["anchor_user_id"]
        targets = list(p["collaborator_user_ids"])

        own = set(p["pi_ids"])

        if not set(targets).issubset(own):
            raise ValueError(
                f"Project {cnum}: collaborator targets are not all in "
                "pi_ids. Candidate-profile construction needs review."
            )

        a_prof = profile_at(hist, anchor, cy, cnum)

        anchor_cores = {
            g["core_project_num"]
            for g in a_prof
        }

        # Shared cores are calculated separately for each target.
        shared_by_target = {}

        for target in targets:
            target_cores = {
                g["core_project_num"]
                for g in profile_at(hist, target, cy, cnum)
            }

            shared_by_target[target] = (
                anchor_cores & target_cores
            )

        # The anchor loses the union across all true targets.
        shared_union = set().union(
            *shared_by_target.values()
        ) if shared_by_target else set()

        shared_by_project.append({
            "shared_by_target": shared_by_target,
            "shared_union": shared_union,
        })

        all_texts.update(build_dom_skills(a_prof))

        anchor_no_shared = profile_at(
            hist,
            anchor,
            cy,
            cnum,
            ex=shared_union,
        )

        all_texts.update(build_dom_skills(anchor_no_shared))

        # Original and target-specific intervention profiles.
        for u in own:
            original_profile = profile_at(
                hist,
                u,
                cy,
                cnum,
            )

            all_texts.update(
                build_dom_skills(original_profile)
            )

            target_shared = shared_by_target.get(u, set())

            if target_shared:
                target_no_shared = profile_at(
                    hist,
                    u,
                    cy,
                    cnum,
                    ex=target_shared,
                )

                all_texts.update(
                    build_dom_skills(target_no_shared)
                )

    ut_list = sorted(all_texts)

    print(
        f"[texts] {len(ut_list)} unique texts to embed",
        flush=True,
    )

    # --------------------------------------------------------
    # 4. Load or encode embeddings
    # --------------------------------------------------------

    mat_m, t2i = load_or_encode(
        ut_list,
        "all-MiniLM-L6-v2",
        "minilm",
        batch_size=256,
    )

    mat_b, t2i_b = load_or_encode(
        ut_list,
        "BAAI/bge-small-en-v1.5",
        "bge",
        batch_size=128,
    )

    if t2i != t2i_b:
        raise ValueError("MiniLM and BGE text lookup indices differ.")

    # Use the MiniLM tokenizer for the word-piece truncation check.
    tokenizer = SentenceTransformer(
        "all-MiniLM-L6-v2"
    ).tokenizer

    def vec(mat: np.ndarray, text: str) -> np.ndarray:
        try:
            return mat[t2i[text]]
        except KeyError as exc:
            raise KeyError(
                f"Text missing from embedding cache: {text[:100]!r}"
            ) from exc

    # --------------------------------------------------------
    # 5. Result storage
    # --------------------------------------------------------

    methods = [
        "bm25",
        "const_MiniLM",
        "const_BGE",
        "qd_MiniLM",
    ]

    mrr_orig = {
        k: np.zeros(n, dtype=np.float64)
        for k in methods + ["prior_then_bm25"]
    }

    mrr_ns = {
        k: np.zeros(n, dtype=np.float64)
        for k in methods
    }

    mrr_disc = {
        k: []
        for k in methods
    }

    mrr_bm25_t256 = np.zeros(n, dtype=np.float64)

    pf = np.zeros(n, dtype=bool)

    # --------------------------------------------------------
    # 6. Score projects
    # --------------------------------------------------------

    print(
        f"\n[score] Scoring {n} projects...",
        flush=True,
    )

    for pi, p in enumerate(ep):
        cy = p["cutoff_fy"]
        cnum = p["core_project_num"]
        anchor = p["anchor_user_id"]

        ai = u2i[anchor]

        target_users = set(p["collaborator_user_ids"])
        tgt = {u2i[t] for t in target_users}

        shared_by_target = (
            shared_by_project[pi]["shared_by_target"]
        )

        shared_union = (
            shared_by_project[pi]["shared_union"]
        )

        # Candidate pool.
        cidx = [
            i
            for i, u in enumerate(uids)
            if i != ai
            and any(
                int(g["fiscal_year"]) < cy
                and g["core_project_num"] != cnum
                for g in hist[u]
            )
        ]

        if not cidx:
            raise ValueError(
                f"Project {cnum}: empty candidate pool."
            )

        if not tgt.issubset(set(cidx)):
            raise ValueError(
                f"Project {cnum}: one or more targets are absent "
                "from the candidate pool."
            )

        pids = prior_ids(
            hist,
            anchor,
            cy,
            cnum,
        )

        pf[pi] = any(
            target in pids
            for target in target_users
        )

        a_prof = profile_at(
            hist,
            anchor,
            cy,
            cnum,
        )

        own = set(p["pi_ids"])

        docs_o = []
        docs_n = []
        docs_t256 = []

        d_texts_o = []
        s_texts_o = []
        f_texts_o = []

        d_texts_n = []
        s_texts_n = []
        f_texts_n = []

        for ci in cidx:
            u = uids[ci]

            if u in own:
                # Original candidate profile.
                original_profile = profile_at(
                    hist,
                    u,
                    cy,
                    cnum,
                )

                do, so, fo = build_dom_skills(
                    original_profile
                )

                docs_o.append(tok(fo))
                docs_t256.append(
                    tok(trunc_wp(fo, tokenizer, 256))
                )

                d_texts_o.append(do)
                s_texts_o.append(so)
                f_texts_o.append(fo)

                # Target-specific removal.
                # Non-target candidates remain unchanged.
                target_shared = shared_by_target.get(
                    u,
                    set(),
                )

                if target_shared:
                    no_shared_profile = profile_at(
                        hist,
                        u,
                        cy,
                        cnum,
                        ex=target_shared,
                    )

                    dn, sn, fn = build_dom_skills(
                        no_shared_profile
                    )
                else:
                    dn, sn, fn = do, so, fo

                docs_n.append(tok(fn))

                d_texts_n.append(dn)
                s_texts_n.append(sn)
                f_texts_n.append(fn)

            else:
                # Non-project-PI candidates use the precomputed
                # historical base profile.
                do = base_dom[(u, cy)]
                so = base_sk[(u, cy)]
                fo = base_full[(u, cy)]

                t_o = tok(fo)

                docs_o.append(t_o)
                docs_n.append(t_o)

                docs_t256.append(
                    tok(trunc_wp(fo, tokenizer, 256))
                )

                d_texts_o.append(do)
                s_texts_o.append(so)
                f_texts_o.append(fo)

                d_texts_n.append(do)
                s_texts_n.append(so)
                f_texts_n.append(fo)

        # ----------------------------------------------------
        # BM25
        # ----------------------------------------------------

        qt_o = tok(q_texts[pi])

        qt_t256 = tok(
            trunc_wp(q_texts[pi], tokenizer, 256)
        )

        sc_bm25_o = bm25_scores(
            qt_o,
            docs_o,
        )

        sc_bm25_n = bm25_scores(
            qt_o,
            docs_n,
        )

        sc_bm25_t = bm25_scores(
            qt_t256,
            docs_t256,
        )

        mrr_orig["bm25"][pi] = mrr_from_scores(
            sc_bm25_o,
            cidx,
            tgt,
        )

        mrr_ns["bm25"][pi] = mrr_from_scores(
            sc_bm25_n,
            cidx,
            tgt,
        )

        mrr_bm25_t256[pi] = mrr_from_scores(
            sc_bm25_t,
            cidx,
            tgt,
        )

        # ----------------------------------------------------
        # Prior-then-BM25 baseline
        # ----------------------------------------------------

        sc_hyb = sc_bm25_o.copy()

        max_b = (
            float(np.max(sc_hyb))
            if len(sc_hyb)
            else 0.0
        )

        for pos, ci in enumerate(cidx):
            if uids[ci] in pids:
                sc_hyb[pos] = (
                    max_b + 1.0 + sc_hyb[pos]
                )

        mrr_orig["prior_then_bm25"][pi] = (
            mrr_from_scores(
                sc_hyb,
                cidx,
                tgt,
            )
        )

        # ----------------------------------------------------
        # Anchor representations
        # ----------------------------------------------------

        ad_o = build_dom_skills(a_prof)[0]

        anchor_no_shared = profile_at(
            hist,
            anchor,
            cy,
            cnum,
            ex=shared_union,
        )

        ad_n = build_dom_skills(
            anchor_no_shared
        )[0]

        # ----------------------------------------------------
        # MiniLM
        # ----------------------------------------------------

        qv_m = vec(
            mat_m,
            q_texts[pi],
        )

        av_m_o = vec(mat_m, ad_o)
        av_m_n = vec(mat_m, ad_n)

        ed_m_o = np.asarray([
            vec(mat_m, t)
            for t in d_texts_o
        ])

        es_m_o = np.asarray([
            vec(mat_m, t)
            for t in s_texts_o
        ])

        ef_m_o = np.asarray([
            vec(mat_m, t)
            for t in f_texts_o
        ])

        ed_m_n = np.asarray([
            vec(mat_m, t)
            for t in d_texts_n
        ])

        es_m_n = np.asarray([
            vec(mat_m, t)
            for t in s_texts_n
        ])

        ef_m_n = np.asarray([
            vec(mat_m, t)
            for t in f_texts_n
        ])

        sc_cm_o = (
            0.80 * np.sqrt(bcos(ed_m_o, av_m_o))
            + 0.20 * bcos(es_m_o, qv_m)
        )

        sc_cm_n = (
            0.80 * np.sqrt(bcos(ed_m_n, av_m_n))
            + 0.20 * bcos(es_m_n, qv_m)
        )

        sc_qd_o = bcos(
            ef_m_o,
            qv_m,
        )

        sc_qd_n = bcos(
            ef_m_n,
            qv_m,
        )

        mrr_orig["const_MiniLM"][pi] = (
            mrr_from_scores(
                sc_cm_o,
                cidx,
                tgt,
            )
        )

        mrr_ns["const_MiniLM"][pi] = (
            mrr_from_scores(
                sc_cm_n,
                cidx,
                tgt,
            )
        )

        mrr_orig["qd_MiniLM"][pi] = (
            mrr_from_scores(
                sc_qd_o,
                cidx,
                tgt,
            )
        )

        mrr_ns["qd_MiniLM"][pi] = (
            mrr_from_scores(
                sc_qd_n,
                cidx,
                tgt,
            )
        )

        # ----------------------------------------------------
        # BGE
        # ----------------------------------------------------

        qv_b = vec(
            mat_b,
            q_texts[pi],
        )

        av_b_o = vec(mat_b, ad_o)
        av_b_n = vec(mat_b, ad_n)

        ed_b_o = np.asarray([
            vec(mat_b, t)
            for t in d_texts_o
        ])

        es_b_o = np.asarray([
            vec(mat_b, t)
            for t in s_texts_o
        ])

        ed_b_n = np.asarray([
            vec(mat_b, t)
            for t in d_texts_n
        ])

        es_b_n = np.asarray([
            vec(mat_b, t)
            for t in s_texts_n
        ])

        sc_cb_o = (
            0.80 * np.sqrt(bcos(ed_b_o, av_b_o))
            + 0.20 * bcos(es_b_o, qv_b)
        )

        sc_cb_n = (
            0.80 * np.sqrt(bcos(ed_b_n, av_b_n))
            + 0.20 * bcos(es_b_n, qv_b)
        )

        mrr_orig["const_BGE"][pi] = (
            mrr_from_scores(
                sc_cb_o,
                cidx,
                tgt,
            )
        )

        mrr_ns["const_BGE"][pi] = (
            mrr_from_scores(
                sc_cb_n,
                cidx,
                tgt,
            )
        )

        # ----------------------------------------------------
        # Discovery-only: remove known prior co-PIs
        # ----------------------------------------------------

        if not pf[pi]:
            keep_pos = [
                pos
                for pos, ci in enumerate(cidx)
                if uids[ci] not in pids
            ]

            cidx_d = [
                cidx[pos]
                for pos in keep_pos
            ]

            mrr_disc["bm25"].append(
                mrr_from_scores(
                    sc_bm25_o[keep_pos],
                    cidx_d,
                    tgt,
                )
            )

            mrr_disc["const_MiniLM"].append(
                mrr_from_scores(
                    sc_cm_o[keep_pos],
                    cidx_d,
                    tgt,
                )
            )

            mrr_disc["const_BGE"].append(
                mrr_from_scores(
                    sc_cb_o[keep_pos],
                    cidx_d,
                    tgt,
                )
            )

            mrr_disc["qd_MiniLM"].append(
                mrr_from_scores(
                    sc_qd_o[keep_pos],
                    cidx_d,
                    tgt,
                )
            )

        if (pi + 1) % 50 == 0 or (pi + 1) == n:
            print(
                f"  {pi + 1}/{n}",
                flush=True,
            )

    # ========================================================
    # REPORT
    # ========================================================

    n_prior = int(pf.sum())
    n_no_prior = int((~pf).sum())

    print("\n=== EVALUATION GROUPS ===")
    print(f"  All projects       : {n}")
    print(f"  Prior-Tie projects : {n_prior}")
    print(f"  No-Prior projects  : {n_no_prior}")

    if n_prior == 0 or n_no_prior == 0:
        raise ValueError(
            "Both prior-tie and no-prior groups are required "
            "for the subgroup comparisons."
        )

    # --------------------------------------------------------
    # 1. Post-removal interaction
    # --------------------------------------------------------

    print(
        "\n=== 1. POST-REMOVAL PRIOR-TIE GAP "
        "(BM25 - Dense) ==="
    )

    for name in [
        "const_MiniLM",
        "const_BGE",
        "qd_MiniLM",
    ]:
        post_vec = (
            mrr_ns["bm25"] - mrr_ns[name]
        )

        obs, lo, hi, pval = cluster_boot_diff_null(
            post_vec,
            pf,
            anchors,
        )

        print(
            f"  BM25 - {name:<12}: "
            f"{obs:+.4f} | "
            f"95% CI [{lo:+.4f}, {hi:+.4f}] | "
            f"p={pval:.4f}"
        )

    # --------------------------------------------------------
    # 2. Change in interaction due to shared removal
    # --------------------------------------------------------

    print(
        "\n=== 2. CHANGE IN PRIOR-TIE GAP "
        "AFTER SHARED-CORE REMOVAL ==="
    )

    for name in [
        "const_MiniLM",
        "const_BGE",
        "qd_MiniLM",
    ]:
        original_gap = (
            mrr_orig["bm25"] - mrr_orig[name]
        )

        post_gap = (
            mrr_ns["bm25"] - mrr_ns[name]
        )

        # Positive values mean the BM25-minus-dense difference
        # decreased after removal.
        delta_vec = original_gap - post_gap

        obs, lo, hi, pval = cluster_boot_diff_null(
            delta_vec,
            pf,
            anchors,
        )

        print(
            f"  {name:<14}: "
            f"{obs:+.4f} | "
            f"95% CI [{lo:+.4f}, {hi:+.4f}] | "
            f"p={pval:.4f}"
        )

    # --------------------------------------------------------
    # 3. Mixture sensitivity
    # --------------------------------------------------------

    print(
        "\n=== 3. MIXTURE-SENSITIVITY TABLE "
        "(Aggregate MRR vs Prior-Tie Share p) ==="
    )

    shares = [
        0.00,
        0.25,
        0.3104,
        0.50,
        0.75,
        1.00,
    ]

    print(
        f"  {'Method':<18}"
        + "".join(f"  p={s:.2f}" for s in shares)
    )

    for name in [
        "bm25",
        "const_MiniLM",
        "const_BGE",
        "qd_MiniLM",
        "prior_then_bm25",
    ]:
        prior_mean = float(
            np.mean(mrr_orig[name][pf])
        )

        no_prior_mean = float(
            np.mean(mrr_orig[name][~pf])
        )

        row = (
            f"  {name:<18}"
            + "".join(
                f"  {s * prior_mean + (1.0 - s) * no_prior_mean:.4f}"
                for s in shares
            )
        )

        print(row)

    # --------------------------------------------------------
    # 4. Discovery-only
    # --------------------------------------------------------

    print(
        "\n=== 4. DISCOVERY-ONLY "
        "(No-Prior Projects, Known Prior Co-PIs Filtered Out) ==="
    )

    print(f"  No-Prior projects: {n_no_prior}")

    for name in methods:
        disc_mean = (
            float(np.mean(mrr_disc[name]))
            if mrr_disc[name]
            else float("nan")
        )

        unfiltered_mean = float(
            np.mean(mrr_orig[name][~pf])
        )

        print(
            f"  {name:<14}: "
            f"{disc_mean:.4f} "
            f"(vs unfiltered NoPrior: {unfiltered_mean:.4f})"
        )

    # --------------------------------------------------------
    # 5. Word-piece truncation check
    # --------------------------------------------------------

    print(
        "\n=== 5. WORD-PIECE 256-TOKEN "
        "TRUNCATION CHECK (MiniLM Tokenizer) ==="
    )

    print(
        f"  {'Method':<16}"
        f"{'Aggregate':>12}"
        f"{'Prior-Tie':>12}"
        f"{'No-Prior':>12}"
    )

    for label, values in [
        ("bm25_full", mrr_orig["bm25"]),
        ("bm25_wp256", mrr_bm25_t256),
        ("qd_MiniLM", mrr_orig["qd_MiniLM"]),
    ]:
        print(
            f"  {label:<16}"
            f"{np.mean(values):>12.4f}"
            f"{np.mean(values[pf]):>12.4f}"
            f"{np.mean(values[~pf]):>12.4f}"
        )


if __name__ == "__main__":
    main()