"""Keyword scoring for CVs: the original approach (keyword present = marks)
and the fix (marks only when the sentence around the keyword is semantically
close to what the role needs, measured with cosine similarity).

Made-up data only. See README.md.
"""
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).parent / "data" / "sample_cvs.json"
POINTS_PER_KEYWORD = 20          # 5 keywords x 20 = 100
SIMILARITY_THRESHOLD = 0.20      # set on this sample; calibrate on labelled CVs in real use


def load_data(path=DATA_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------- BEFORE: keyword present anywhere = full marks ----------

def keyword_score_before(cv_text, keywords):
    text = cv_text.lower()
    hits = {kw: kw in text for kw in keywords}
    return sum(hits.values()) * POINTS_PER_KEYWORD, hits


# ---------- AFTER: keyword must appear in a relevant sentence ----------

def _stem(word):
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _tokenize(text):
    words = re.findall(r"[a-z]+", text.lower())
    return [_stem(w) for w in words if w not in ENGLISH_STOP_WORDS]


def split_sentences(cv_text):
    parts = re.split(r"[\n.;]+", cv_text)
    return [p.strip() for p in parts if p.strip()]


def mask_keyword(text, keyword):
    """Remove the keyword itself so the similarity measures its context only.
    Otherwise every sentence that names the keyword shares words with the
    requirement and gets a free boost."""
    return re.sub(re.escape(keyword), " ", text, flags=re.IGNORECASE)


def build_vectorizer(data):
    """Fit TF-IDF on every requirement and every CV sentence in the sample."""
    keywords = list(data["requirements"])
    corpus = list(data["requirements"].values())
    for cand in data["candidates"]:
        corpus.extend(split_sentences(cand["cv"]))
    for kw in keywords:
        corpus = [mask_keyword(t, kw) for t in corpus]
    vec = TfidfVectorizer(tokenizer=_tokenize, token_pattern=None, lowercase=False)
    vec.fit(corpus)
    return vec


def keyword_score_after(cv_text, requirements, vectorizer, threshold=SIMILARITY_THRESHOLD):
    """For each keyword, find the CV sentences that mention it and compare the
    words around the keyword with that keyword's requirement (cosine
    similarity). Take the best sentence and award marks only if it clears the
    threshold."""
    sentences = split_sentences(cv_text)
    details = {}
    for kw, requirement in requirements.items():
        candidates = [s for s in sentences if kw in s.lower()]
        if not candidates:
            details[kw] = {"similarity": 0.0, "best_sentence": None, "awarded": False}
            continue
        req_vec = vectorizer.transform([mask_keyword(requirement, kw)])
        context = [mask_keyword(c, kw) for c in candidates]
        sims = cosine_similarity(vectorizer.transform(context), req_vec).ravel()
        best = int(sims.argmax())
        details[kw] = {
            "similarity": round(float(sims[best]), 3),
            "best_sentence": candidates[best],
            "awarded": bool(sims[best] >= threshold),
        }
    score = sum(d["awarded"] for d in details.values()) * POINTS_PER_KEYWORD
    return score, details


def score_all(data=None, threshold=SIMILARITY_THRESHOLD):
    """Return one row per candidate with before and after scores."""
    data = data or load_data()
    reqs = data["requirements"]
    vec = build_vectorizer(data)
    rows = []
    for cand in data["candidates"]:
        before, _ = keyword_score_before(cand["cv"], reqs.keys())
        after, details = keyword_score_after(cand["cv"], reqs, vec, threshold)
        rows.append({
            "id": cand["id"],
            "persona": cand["persona"],
            "before": before,
            "after": after,
            "expected": len(cand["expected_skills"]) * POINTS_PER_KEYWORD,
            "awarded_skills": sorted(k for k, d in details.items() if d["awarded"]),
            "expected_skills": sorted(cand["expected_skills"]),
            "details": details,
        })
    return rows
