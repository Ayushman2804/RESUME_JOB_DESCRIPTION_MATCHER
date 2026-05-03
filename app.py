import streamlit as st
import json
from matcher import ResumeMatcher
from utils import extract_text_from_pdf, clean_text

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Resume · JD Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1100px; }

/* Hero */
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    color: #0f172a;
    line-height: 1.15;
    margin-bottom: 0.4rem;
}
.hero-sub {
    font-size: 1rem;
    color: #64748b;
    margin-bottom: 0;
}

/* Score ring */
.score-ring-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 1.5rem;
    background: #f8fafc;
    border-radius: 16px;
    border: 1px solid #e2e8f0;
}
.score-number {
    font-family: 'DM Serif Display', serif;
    font-size: 4rem;
    line-height: 1;
    margin: 0.5rem 0 0.25rem;
}
.score-label {
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* Metric cards */
.metric-row { display: flex; gap: 12px; margin-bottom: 1rem; }
.metric-card {
    flex: 1;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.85rem 1rem;
}
.metric-card .m-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    margin-bottom: 4px;
}
.metric-card .m-value {
    font-size: 1.5rem;
    font-weight: 600;
}

/* Tag pills */
.tag-wrap { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 6px; }
.tag {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 500;
}
.tag-match  { background: #dcfce7; color: #166534; }
.tag-gap    { background: #fee2e2; color: #991b1b; }
.tag-bonus  { background: #dbeafe; color: #1e40af; }

/* Suggestion list */
.suggestion-item {
    display: flex;
    gap: 10px;
    padding: 10px 14px;
    background: #f8fafc;
    border-left: 3px solid #6366f1;
    border-radius: 0 8px 8px 0;
    margin-bottom: 8px;
    font-size: 0.88rem;
    line-height: 1.55;
    color: #1e293b;
}

/* Section card */
.section-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 14px;
}
.section-card h4 {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 10px;
}

/* Progress bar custom */
.prog-wrap { margin-top: 6px; background: #e2e8f0; border-radius: 4px; height: 5px; overflow: hidden; }
.prog-fill  { height: 100%; border-radius: 4px; }

/* Verdict box */
.verdict-box {
    background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
    border: 1px solid #bae6fd;
    border-radius: 14px;
    padding: 1.1rem 1.4rem;
    font-size: 0.9rem;
    line-height: 1.65;
    color: #0c4a6e;
    margin-bottom: 14px;
}

/* Textarea tweaks */
textarea { font-size: 0.85rem !important; }

/* Analyze button */
div.stButton > button {
    background: #0f172a;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 2rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.9rem;
    font-weight: 500;
    width: 100%;
    transition: opacity 0.2s;
}
div.stButton > button:hover { opacity: 0.85; }

.stProgress > div > div { border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


# ── State ─────────────────────────────────────────────────────────────────────
if "result" not in st.session_state:
    st.session_state.result = None
if "analyzing" not in st.session_state:
    st.session_state.analyzing = False


# ── Helper renderers ──────────────────────────────────────────────────────────
def score_color(n: int) -> str:
    if n >= 75: return "#16a34a"
    if n >= 50: return "#d97706"
    return "#dc2626"

def score_label(n: int) -> str:
    if n >= 75: return "Strong match"
    if n >= 50: return "Moderate match"
    return "Weak match"

def progress_html(pct: int, color: str) -> str:
    return f"""
    <div class="prog-wrap">
      <div class="prog-fill" style="width:{pct}%;background:{color}"></div>
    </div>"""

def tags_html(items: list, cls: str) -> str:
    if not items:
        return '<span style="color:#94a3b8;font-size:0.82rem">None identified</span>'
    return '<div class="tag-wrap">' + "".join(
        f'<span class="tag {cls}">{t}</span>' for t in items
    ) + '</div>'


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">Resume · JD Matcher</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Score your resume against any job description — find skill gaps and get tailored improvement suggestions.</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)


# ── Input columns ─────────────────────────────────────────────────────────────
col_left, col_right = st.columns(2, gap="medium")

with col_left:
    st.markdown("**Your Resume**")
    resume_file = st.file_uploader("Upload PDF (optional)", type=["pdf"], key="resume_pdf", label_visibility="collapsed")
    resume_text_area = st.text_area(
        "Or paste resume text",
        height=280,
        placeholder="Paste your full resume here — skills, experience, education, projects...",
        label_visibility="collapsed",
    )
    resume_text = ""
    if resume_file:
        with st.spinner("Extracting PDF text…"):
            resume_text = extract_text_from_pdf(resume_file)
        st.success(f"PDF loaded — {len(resume_text.split())} words extracted")
    elif resume_text_area.strip():
        resume_text = resume_text_area

with col_right:
    st.markdown("**Job Description**")
    jd_file = st.file_uploader("Upload PDF (optional)", type=["pdf"], key="jd_pdf", label_visibility="collapsed")
    jd_text_area = st.text_area(
        "Or paste job description",
        height=280,
        placeholder="Paste the full job description — requirements, responsibilities, qualifications…",
        label_visibility="collapsed",
    )
    jd_text = ""
    if jd_file:
        with st.spinner("Extracting PDF text…"):
            jd_text = extract_text_from_pdf(jd_file)
        st.success(f"PDF loaded — {len(jd_text.split())} words extracted")
    elif jd_text_area.strip():
        jd_text = jd_text_area

st.markdown("<br>", unsafe_allow_html=True)

_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    analyze_clicked = st.button("🎯  Analyze Match", disabled=st.session_state.analyzing)


# ── Analysis ──────────────────────────────────────────────────────────────────
if analyze_clicked:
    if not resume_text.strip() or not jd_text.strip():
        st.warning("Please provide both a resume and a job description.")
    else:
        st.session_state.analyzing = True
        with st.spinner("Running NLP analysis… (this takes ~15–30 seconds on first run)"):
            matcher = ResumeMatcher()
            result = matcher.analyze(
                clean_text(resume_text),
                clean_text(jd_text)
            )
        st.session_state.result = result
        st.session_state.analyzing = False
        st.rerun()


# ── Results ───────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result
    st.markdown("---")
    st.markdown("### Analysis Results")
    st.markdown("<br>", unsafe_allow_html=True)

    res_left, res_right = st.columns([1, 2], gap="large")

    with res_left:
        color = score_color(r["overall_score"])
        label = score_label(r["overall_score"])
        st.markdown(f"""
        <div class="score-ring-wrap">
            <div style="color:#94a3b8;font-size:0.72rem;font-weight:600;letter-spacing:0.08em;text-transform:uppercase">Overall Match</div>
            <div class="score-number" style="color:{color}">{r['overall_score']}%</div>
            <div class="score-label" style="color:{color}">{label}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        for name, key in [("Skills", "skills_score"), ("Experience", "experience_score"), ("Keywords", "keywords_score")]:
            val = r[key]
            c = score_color(val)
            st.markdown(f"""
            <div class="metric-card">
              <div class="m-label">{name}</div>
              <div class="m-value" style="color:{c}">{val}%</div>
              {progress_html(val, c)}
            </div>""", unsafe_allow_html=True)

    with res_right:
        # Verdict
        st.markdown(f'<div class="verdict-box">💡 {r["verdict"]}</div>', unsafe_allow_html=True)

        # Matched skills
        st.markdown('<div class="section-card"><h4>✅ Matched skills & keywords</h4>' +
                    tags_html(r.get("matched_skills", []), "tag-match") + "</div>", unsafe_allow_html=True)

        # Gaps
        st.markdown('<div class="section-card"><h4>⚠️ Skill gaps — missing from resume</h4>' +
                    tags_html(r.get("missing_skills", []), "tag-gap") + "</div>", unsafe_allow_html=True)

        # Bonus
        st.markdown('<div class="section-card"><h4>⭐ Bonus skills you have (not required)</h4>' +
                    tags_html(r.get("bonus_skills", []), "tag-bonus") + "</div>", unsafe_allow_html=True)

        # Suggestions
        st.markdown('<div class="section-card"><h4>🔧 Improvement suggestions</h4>', unsafe_allow_html=True)
        for s in r.get("suggestions", []):
            st.markdown(f'<div class="suggestion-item">→ {s}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Download JSON report
    st.markdown("<br>", unsafe_allow_html=True)
    _, dl_col, _ = st.columns([1, 2, 1])
    with dl_col:
        st.download_button(
            "⬇️  Download full report (JSON)",
            data=json.dumps(r, indent=2),
            file_name="match_report.json",
            mime="application/json",
            use_container_width=True,
        )
