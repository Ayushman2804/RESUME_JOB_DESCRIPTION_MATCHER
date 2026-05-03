# 🎯 Resume · JD Matcher

> NLP-powered resume scoring app — paste a resume and job description, get a match score, skill gap analysis, and tailored improvement suggestions.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?logo=streamlit&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-3.7+-09A3D5?logo=spacy&logoColor=white)
![SentenceTransformers](https://img.shields.io/badge/SentenceTransformers-2.7+-orange)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![CI](https://github.com/your-username/resume-jd-matcher/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-green)

---

## What it does

| Feature | Details |
|---|---|
| **Overall match score** | Weighted blend of semantic + skill + keyword + experience scores |
| **Skill gap analysis** | Matched ✅ / Missing ⚠️ / Bonus ⭐ skills — color-coded tags |
| **Improvement suggestions** | Actionable, context-aware tips (not generic advice) |
| **PDF upload** | Drop your resume PDF directly — text extracted automatically |
| **JSON export** | Download the full analysis report |
| **4-axis scoring** | Overall · Skills · Experience · Keywords each scored 0–100% |

---

## Tech Stack

| Layer | Tool | Role |
|---|---|---|
| UI | `streamlit` | Web interface |
| Semantic similarity | `sentence-transformers` (`all-MiniLM-L6-v2`) | Deep meaning match |
| Skill extraction | `spaCy en_core_web_sm` | NER + noun chunks |
| Keyword overlap | `scikit-learn` TF-IDF | ATS-style keyword scoring |
| Experience gap | Regex heuristic | Year extraction from JD vs resume |
| PDF parsing | `pdfplumber` | Text extraction from uploaded PDFs |
| Containerization | `Docker` + `docker-compose` | One-command deployment |
| CI/CD | `GitHub Actions` | Lint → Test → Docker build |

---

## Architecture

```
Resume Text ──┐
              ├──► spaCy NER + noun chunks ──► Skill Sets ──► Skill Score  (30%)
JD Text ──────┘
              │
              ├──► SentenceTransformer encode ──► Cosine sim ──► Semantic Score (35%)
              │
              ├──► TF-IDF vectorize ──► Cosine sim ──► Keyword Score (20%)
              │
              └──► Regex year extraction ──► Gap heuristic ──► Experience Score (15%)
                                                                        │
                                                                        ▼
                                                               Weighted Overall Score
```

### Score weights

| Component | Model | Weight |
|---|---|---|
| Semantic match | `all-MiniLM-L6-v2` | **35%** |
| Skill overlap | spaCy + curated vocab | **30%** |
| Keyword coverage | TF-IDF cosine | **20%** |
| Experience alignment | Regex heuristic | **15%** |

### Match tiers

| Score | Label |
|---|---|
| ≥ 80% | 🟢 Strong match |
| 65–79% | 🟡 Good match |
| 45–64% | 🟠 Moderate match |
| < 45% | 🔴 Weak match |

---

## Project Structure

```
resume-jd-matcher/
├── app.py                        # Streamlit UI — layout, CSS, rendering
├── matcher.py                    # NLP engine — scoring pipeline
├── utils.py                      # PDF extraction, text cleaning, section splitter
│
├── tests/
│   ├── __init__.py
│   └── test_matcher.py           # Unit + integration tests (pytest)
│
├── .github/
│   └── workflows/
│       └── ci.yml                # CI: lint → test → docker build
│
├── .streamlit/
│   └── config.toml               # Theme + server config
│
├── Dockerfile                    # Production container
├── docker-compose.yml            # Local one-command run
├── requirements.txt              # Python dependencies
├── packages.txt                  # System deps for Streamlit Cloud
├── setup.cfg                     # pytest + ruff config
├── .gitignore
├── LICENSE
├── CONTRIBUTING.md
└── README.md
```

---

## Quick Start

### Option 1 — Local (no Docker)

```bash
# 1. Clone
git clone https://github.com/your-username/resume-jd-matcher
cd resume-jd-matcher

# 2. Virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download spaCy model
python -m spacy download en_core_web_sm

# 5. Run
streamlit run app.py
```

Open **http://localhost:8501**

> **First run:** `sentence-transformers` downloads `all-MiniLM-L6-v2` (~80 MB) and caches it locally. Subsequent runs are instant.

---

### Option 2 — Docker

```bash
docker compose up --build
```

Open **http://localhost:8501**

> The Docker image pre-downloads the SentenceTransformer model at build time for a fast cold start.

---

## Deploy to Streamlit Community Cloud (free)

1. Fork this repo
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Connect your GitHub repo
4. Set **Main file path** → `app.py`
5. Click **Deploy**

`packages.txt` handles system dependencies automatically. spaCy model is downloaded on first boot.

---

## Running Tests

```bash
pip install pytest ruff
pytest tests/ -v
```

Skip slow model-loading integration tests:

```bash
pytest tests/ -v -k "not Smoke"
```

Lint:

```bash
ruff check .
```

---

## Roadmap

- [ ] Section-level scoring (skills vs experience vs education separately)
- [ ] Multi-JD comparison — rank 5 job descriptions against one resume
- [ ] Resume rewriter — auto-rephrase bullet points to match JD language
- [ ] `@st.cache_resource` for shared model instances across Streamlit sessions
- [ ] PDF report export (beyond JSON)
- [ ] Cover letter generator based on gap analysis

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

[MIT](LICENSE)
