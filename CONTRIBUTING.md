# Contributing

## Setup

```bash
git clone https://github.com/your-username/resume-jd-matcher
cd resume-jd-matcher
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run locally

```bash
streamlit run app.py
```

## Run tests

```bash
pytest tests/ -v
```

## Lint

```bash
pip install ruff
ruff check .
```

## Pull Requests

- Branch off `main`
- Keep PRs focused — one feature or fix per PR
- Add/update tests for any logic changes in `matcher.py` or `utils.py`
- Run `pytest` and `ruff check .` before opening a PR
