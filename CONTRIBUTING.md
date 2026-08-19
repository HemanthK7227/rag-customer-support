# Contributing

Thanks for considering a contribution! This started as a learning project
so the bar is low — issues and PRs are welcome.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env   # fill in your own API keys
```

## Before opening a PR

```bash
ruff check .        # lint
pytest               # run tests (unit tests don't require API keys)
```

## Guidelines

- Keep functions small and single-purpose — most of this codebase follows
  a "one file, one responsibility" convention (see `src/`).
- Don't commit `.env`, `token.json`, `client_secret.json`, or anything
  under `chroma_db/` / `workspace/` — these are already in `.gitignore`.
- Add a test for new pure-logic functions where possible. Tests that need
  live API calls should be marked and skipped in CI (see
  `tests/test_basic.py` for the pattern).
- Open an issue first for larger design changes so we can discuss
  approach before you invest time in an implementation.
