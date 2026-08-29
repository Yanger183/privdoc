# Contributing to PrivDoc

Thanks for wanting to contribute 👋. This project is built in the open so people
can learn from and experiment with RAG. Every contribution — code, docs, ideas,
bug reports — is welcome.

## Ways to contribute

- 🐛 **Report bugs** — open an issue with a minimal repro and your environment.
- 💡 **Suggest features** — open an issue describing the problem you're solving.
- 🛠 **Fix / add code** — see the flow below.
- 📖 **Improve docs** — confusing README? Unclear comment? Fix it.

## Getting started

```bash
git clone <your-fork-url>
cd privdoc
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"   # includes store, cli, test, lint
.venv/Scripts/python -m pytest                    # run the tests
.venv/Scripts/python -m ruff check src tests      # lint
```

## Development flow

1. **Fork + branch.** Create a feature branch with a clear name:
   `feature/<short-name>` or `fix/<short-name>`.
2. **Make small, focused changes.** Keep each PR about one thing.
3. **Add/update tests.** A change that fixes a bug should include a regression
   test; a new feature should cover its happy path and its edge cases.
4. **Run the checks** locally until green:
   ```bash
   pytest
   ruff check src tests
   ```
5. **Open a pull request.** Describe *what* you changed and *why*.

## Code style

- Keep it readable; prefer explicit over clever.
- Add a module docstring to every new module.
- Follow the existing layout: each concern lives in its own module under
  `src/privdoc/`.
- New providers (embeddings, LLM, store) should implement the existing protocol
  classes so they're swappable.

## What makes a good PR

- One clear purpose and a short description explaining the intent.
- Tests that pass and lint that's clean.
- No unrelated whitespace or refactors mixed into your feature change.

## Community guidelines

Be respectful and constructive. Discussions should focus on the code and ideas.
This project has no politics beyond that.

Questions? Open an issue and we'll help you get unblocked.