# Final publish checklist

Follow this once; do not retrain the models or build a frontend as part of project completion.

## 1. Copy documentation

Copy the supplied `README.md`, `.gitignore`, and the `docs/` and `data/README.md` files into the repository. Review the dataset attribution note against the exact local source metadata.

## 2. Verify the project

From the repository root in an activated virtual environment:

```cmd
python -m pytest -q
```

If tests fail, fix only regressions that block the documented core functionality. Do not add features. Record the actual final test result; do not rely on the historical 64-test run.

Check the default backend checkpoint/tokenizer/metrics paths against the files actually present locally. If you do not intend to maintain the Flask API, describe it as optional and do not make it a completion blocker.

## 3. Check what Git will publish

```cmd
git status --short
git diff --check
```

Stage only source, tests, documentation, and selected small experiment result files. For example:

```cmd
git add README.md .gitignore models/ training/ backend/ tests/ docs/ data/README.md data/prepare_wikitext_data.py experiments/results/
```

Then inspect the staged file list and size:

```cmd
git status --short
git diff --cached --stat
git diff --cached --name-only
```

Before committing, confirm that the staged list contains **none** of the following:

- `.venv/`
- `checkpoints/` or any `.pt` / `.pth` model weights
- `data/wikitext2/downloads/`
- `data/wikitext2/processed/`
- `data/wikitext2_bpe/processed/`
- raw data files, personal documents, API keys, passwords, `.env` files, or machine-specific secrets

If any are staged, unstage them with `git restore --staged <path>`.

## 4. Commit and push

Only after reviewing the staged file list:

```cmd
git commit -m "Complete decoder-only Transformer research project"
git push
```

## 5. Final presentation

Use the research question, 21-run architecture screen, WikiText-2 sampled held-out evaluation, and the documented BPE limitation in your CV/SOP. Do not describe the model as a chatbot, claim fluent generation, call the BPE metrics directly comparable, or imply that the tested architecture is universally optimal.
