"""
matcher.py — Core NLP engine for resume ↔ JD analysis.

Pipeline:
  1. SentenceTransformers  → semantic similarity (overall & section scores)
  2. spaCy (en_core_web_sm) → NER + noun-chunk keyword extraction
  3. TF-IDF cosine          → keyword overlap scoring
  4. Rule-based heuristics  → experience score, bonus detection
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import spacy

logger = logging.getLogger(__name__)


# ── Constants ─────────────────────────────────────────────────────────────────
TECH_SKILLS_VOCAB = {
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "kotlin", "swift", "r", "scala", "php", "ruby", "matlab", "bash", "sql",
    # ML / AI
    "machine learning", "deep learning", "nlp", "computer vision", "llm",
    "pytorch", "tensorflow", "keras", "scikit-learn", "hugging face",
    "transformers", "bert", "gpt", "rag", "langchain", "fine-tuning",
    "reinforcement learning", "xgboost", "lightgbm", "opencv",
    # Data
    "pandas", "numpy", "spark", "hadoop", "airflow", "dbt", "kafka",
    "elasticsearch", "postgresql", "mysql", "mongodb", "redis", "sqlite",
    "bigquery", "snowflake", "databricks",
    # Cloud / DevOps
    "aws", "gcp", "azure", "docker", "kubernetes", "terraform", "ci/cd",
    "github actions", "jenkins", "linux", "git",
    # Web / APIs
    "fastapi", "flask", "django", "react", "node.js", "rest api", "graphql",
    "streamlit", "gradio",
    # Data viz
    "matplotlib", "seaborn", "plotly", "tableau", "power bi",
    # Soft skills
    "communication", "leadership", "teamwork", "problem solving",
    "project management", "agile", "scrum",
}

EXPERIENCE_PATTERNS = [
    r"(\d+)\+?\s*years?\s+(?:of\s+)?experience",
    r"(\d+)\+?\s*yrs?\s+(?:of\s+)?experience",
    r"experience\s+of\s+(\d+)\+?\s*years?",
    r"minimum\s+(\d+)\+?\s*years?",
    r"at\s+least\s+(\d+)\+?\s*years?",
]

SECTION_HEADERS = {
    "skills":      r"\b(skills?|technologies|tech\s+stack|tools?|expertise)\b",
    "experience":  r"\b(experience|work\s+history|employment|career)\b",
    "education":   r"\b(education|degree|qualification|academic)\b",
    "projects":    r"\b(projects?|portfolio|work\s+samples?)\b",
    "summary":     r"\b(summary|objective|profile|about)\b",
}


# ── Data class ────────────────────────────────────────────────────────────────
@dataclass
class MatchResult:
    overall_score: int
    skills_score: int
    experience_score: int
    keywords_score: int
    matched_skills: List[str] = field(default_factory=list)
    missing_skills: List[str] = field(default_factory=list)
    bonus_skills: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    verdict: str = ""

    def to_dict(self) -> dict:
        return {
            "overall_score": self.overall_score,
            "skills_score": self.skills_score,
            "experience_score": self.experience_score,
            "keywords_score": self.keywords_score,
            "matched_skills": self.matched_skills,
            "missing_skills": self.missing_skills,
            "bonus_skills": self.bonus_skills,
            "suggestions": self.suggestions,
            "verdict": self.verdict,
        }


# ── Matcher ───────────────────────────────────────────────────────────────────
class ResumeMatcher:
    """
    Lazily loads heavy models on first use so Streamlit startup is instant.
    Models are cached on the instance; use @st.cache_resource to share
    across reruns (see note in README).
    """

    _st_model: SentenceTransformer | None = None
    _nlp: spacy.language.Language | None = None

    # ── Model loading ─────────────────────────────────────────────────────────
    def _load_models(self):
        if self._st_model is None:
            logger.info("Loading SentenceTransformer model…")
            ResumeMatcher._st_model = SentenceTransformer(
                "all-MiniLM-L6-v2"  # fast, 80MB, great for semantic similarity
            )
        if self._nlp is None:
            logger.info("Loading spaCy model…")
            try:
                ResumeMatcher._nlp = spacy.load("en_core_web_sm")
            except OSError:
                from spacy.cli import download
                download("en_core_web_sm")
                ResumeMatcher._nlp = spacy.load("en_core_web_sm")

    # ── Public API ────────────────────────────────────────────────────────────
    def analyze(self, resume: str, jd: str) -> dict:
        self._load_models()

        resume_skills = self._extract_skills(resume)
        jd_skills     = self._extract_skills(jd)

        matched  = sorted(resume_skills & jd_skills)
        missing  = sorted(jd_skills - resume_skills)
        bonus    = sorted(resume_skills - jd_skills)

        skills_score     = self._skills_score(resume_skills, jd_skills)
        experience_score = self._experience_score(resume, jd)
        keywords_score   = self._tfidf_score(resume, jd)
        semantic_score   = self._semantic_score(resume, jd)

        overall = int(
            0.35 * semantic_score +
            0.30 * skills_score +
            0.20 * keywords_score +
            0.15 * experience_score
        )
        overall = max(0, min(100, overall))

        suggestions = self._generate_suggestions(
            resume, jd, missing, resume_skills, jd_skills,
            overall, experience_score
        )
        verdict = self._verdict(overall, matched, missing, skills_score)

        result = MatchResult(
            overall_score    = overall,
            skills_score     = skills_score,
            experience_score = experience_score,
            keywords_score   = keywords_score,
            matched_skills   = matched[:14],
            missing_skills   = missing[:12],
            bonus_skills     = bonus[:10],
            suggestions      = suggestions,
            verdict          = verdict,
        )
        return result.to_dict()

    # ── Skill extraction ──────────────────────────────────────────────────────
    def _extract_skills(self, text: str) -> set[str]:
        lower = text.lower()
        found: set[str] = set()

        # 1. Vocab match
        for skill in TECH_SKILLS_VOCAB:
            pattern = r'\b' + re.escape(skill) + r'\b'
            if re.search(pattern, lower):
                found.add(skill)

        # 2. spaCy noun chunks & named entities (filter noise)
        doc = self._nlp(text[:50_000])  # cap for perf
        stopwords = self._nlp.Defaults.stop_words | {
            "experience", "ability", "knowledge", "understanding",
            "work", "team", "year", "years", "role", "position",
            "company", "skill", "skills", "requirement", "requirements",
        }
        for chunk in doc.noun_chunks:
            token = chunk.text.strip().lower()
            words = token.split()
            if 1 <= len(words) <= 3 and token not in stopwords and len(token) > 2:
                if not token[0].isdigit():
                    found.add(token)

        # 3. Named entities (ORG often = tech tools)
        for ent in doc.ents:
            if ent.label_ in ("ORG", "PRODUCT", "GPE"):
                token = ent.text.strip().lower()
                if 2 < len(token) < 30:
                    found.add(token)

        return found

    # ── Scoring helpers ───────────────────────────────────────────────────────
    def _skills_score(self, resume_skills: set, jd_skills: set) -> int:
        if not jd_skills:
            return 50
        overlap = len(resume_skills & jd_skills)
        score = int((overlap / len(jd_skills)) * 100)
        return max(0, min(100, score))

    def _semantic_score(self, resume: str, jd: str) -> int:
        """Sentence-level semantic similarity using SentenceTransformers."""
        # Truncate to keep it fast (model max is 512 tokens)
        r_chunk = self._chunk_text(resume, max_chars=2000)
        j_chunk = self._chunk_text(jd, max_chars=2000)
        embs = self._st_model.encode([r_chunk, j_chunk], convert_to_numpy=True)
        sim  = cosine_similarity(embs[0:1], embs[1:2])[0][0]
        score = int(sim * 120)  # scale: perfect match rarely = 1.0
        return max(0, min(100, score))

    def _tfidf_score(self, resume: str, jd: str) -> int:
        """TF-IDF cosine similarity for keyword coverage."""
        try:
            vec = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                min_df=1,
            )
            tfidf = vec.fit_transform([resume, jd])
            sim   = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
            return max(0, min(100, int(sim * 130)))
        except Exception:
            return 50

    def _experience_score(self, resume: str, jd: str) -> int:
        """Heuristic: compare years-of-experience mentioned in JD vs resume."""
        jd_years  = self._extract_years(jd)
        res_years = self._extract_years(resume)

        if jd_years is None:
            # No explicit requirement — check if resume shows any experience
            if res_years and res_years > 0:
                return min(100, 60 + res_years * 5)
            return 60  # neutral

        if res_years is None:
            return 45  # resume doesn't mention experience explicitly

        if res_years >= jd_years:
            bonus = min(20, (res_years - jd_years) * 5)
            return min(100, 80 + bonus)
        else:
            deficit = jd_years - res_years
            penalty = min(60, deficit * 15)
            return max(10, 80 - penalty)

    def _extract_years(self, text: str) -> int | None:
        lower = text.lower()
        years_found = []
        for pat in EXPERIENCE_PATTERNS:
            for m in re.finditer(pat, lower):
                years_found.append(int(m.group(1)))
        return max(years_found) if years_found else None

    # ── Suggestions ───────────────────────────────────────────────────────────
    def _generate_suggestions(
        self, resume: str, jd: str,
        missing: list, resume_skills: set, jd_skills: set,
        overall: int, exp_score: int
    ) -> list[str]:
        suggestions = []

        # 1. Top missing skills
        if missing:
            top = missing[:4]
            skills_str = ", ".join(f"`{s}`" for s in top)
            suggestions.append(
                f"Add these high-priority missing skills to your resume: {skills_str}. "
                f"Even brief project experience or coursework mentioning them significantly raises your ATS score."
            )

        # 2. Quantification nudge
        nums_in_resume = len(re.findall(r'\d+', resume))
        if nums_in_resume < 8:
            suggestions.append(
                "Quantify your impact — add specific numbers (e.g., 'reduced inference latency by 40%', "
                "'processed 2M records/day'). Recruiters and ATS systems weight metrics heavily."
            )

        # 3. Action verbs
        weak_verbs = ["responsible for", "worked on", "helped", "assisted", "involved in"]
        if any(v in resume.lower() for v in weak_verbs):
            suggestions.append(
                "Replace weak phrases like 'responsible for' or 'worked on' with strong action verbs: "
                "'Architected', 'Engineered', 'Optimized', 'Deployed', 'Led', 'Reduced'."
            )

        # 4. Experience gap
        if exp_score < 55:
            jd_yrs = self._extract_years(jd)
            if jd_yrs:
                suggestions.append(
                    f"The JD asks for ~{jd_yrs}+ years of experience. Bridge the gap by highlighting "
                    f"freelance work, open-source contributions, or academic projects that show equivalent depth."
                )

        # 5. Skills section placement
        if "skills" not in resume.lower()[:500]:
            suggestions.append(
                "Move your skills section to the top of your resume. ATS parsers and recruiters "
                "scan the first 1/3 of a resume most carefully."
            )

        # 6. Tailoring reminder
        if overall < 70:
            suggestions.append(
                "Tailor your summary/objective section to mirror the job description's language. "
                "Copy key phrases (e.g., role title, core stack) verbatim for better ATS keyword matching."
            )

        # 7. Portfolio / GitHub
        if "github" not in resume.lower() and "portfolio" not in resume.lower():
            if any(s in jd.lower() for s in ["machine learning", "software", "data", "engineer"]):
                suggestions.append(
                    "Add a GitHub or portfolio link. Technical roles almost always expect one — "
                    "it lets you implicitly claim the missing skills through project evidence."
                )

        return suggestions[:6]

    # ── Verdict ───────────────────────────────────────────────────────────────
    def _verdict(self, score: int, matched: list, missing: list, skill_score: int) -> str:
        m_count = len(matched)
        g_count = len(missing)

        if score >= 80:
            return (
                f"Excellent fit — your resume aligns strongly with this role. "
                f"You match {m_count} key skills with only {g_count} minor gaps. "
                f"Focus on polishing language and quantifying achievements before applying."
            )
        elif score >= 65:
            return (
                f"Good match — you cover the core requirements well ({m_count} matched skills). "
                f"Address the {g_count} missing areas through project work or explicit mentions to push past the 80% mark."
            )
        elif score >= 45:
            return (
                f"Moderate fit — you have a foundation but {g_count} important skills are missing. "
                f"Consider upskilling in the top gaps or targeting a slightly junior version of this role first."
            )
        else:
            return (
                f"Weak match — significant gaps exist between your profile and this role's requirements. "
                f"You matched {m_count} skills but are missing {g_count}. "
                f"Build targeted projects to close the gap before applying."
            )

    # ── Utility ───────────────────────────────────────────────────────────────
    @staticmethod
    def _chunk_text(text: str, max_chars: int) -> str:
        """Return a representative chunk — start + end for context."""
        if len(text) <= max_chars:
            return text
        half = max_chars // 2
        return text[:half] + " " + text[-half:]
