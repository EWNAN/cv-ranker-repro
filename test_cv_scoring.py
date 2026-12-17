"""Repeatable checks for the keyword-scoring fix. Run with:  pytest -v"""
from cv_scoring import SIMILARITY_THRESHOLD, score_all

ROWS = {r["id"]: r for r in score_all()}
NO_REAL_SKILLS = ["C03", "C04", "C05", "C08"]  # stuffer, interests, mentions, wrong meaning


def test_before_fix_everyone_gets_full_keyword_marks():
    """Reproduces the bug: plain keyword matching gives every CV 100/100."""
    assert all(r["before"] == 100 for r in ROWS.values())


def test_after_fix_awards_only_skills_shown_in_context():
    """Each CV gets marks for exactly the skills it shows real use of."""
    for r in ROWS.values():
        assert r["awarded_skills"] == r["expected_skills"], r["id"]


def test_after_fix_cvs_without_real_skills_score_zero():
    for cid in NO_REAL_SKILLS:
        assert ROWS[cid]["after"] == 0, cid


def test_after_fix_strong_candidates_rank_first():
    ranked = sorted(ROWS.values(), key=lambda r: r["after"], reverse=True)
    assert {ranked[0]["id"], ranked[1]["id"]} == {"C01", "C06"}


def test_threshold_has_a_safe_margin():
    """Real uses and keyword-only mentions should sit well apart, so the result
    doesn't depend on picking the threshold to the second decimal place."""
    real, fake = [], []
    for r in ROWS.values():
        for kw, d in r["details"].items():
            if d["best_sentence"] is None:
                continue
            (real if kw in r["expected_skills"] else fake).append(d["similarity"])
    assert min(real) >= SIMILARITY_THRESHOLD + 0.05
    assert max(fake) <= SIMILARITY_THRESHOLD - 0.05
