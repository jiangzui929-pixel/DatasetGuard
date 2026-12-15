# DatasetGuard

DatasetGuard is a local-first review tool for finding possible data leakage between AI training and evaluation datasets. It validates JSONL inputs, flags exact and character-level near matches, supports human review with undo and a persistent audit trail, and exports cleaned copies. Original input files are never modified.

> Similarity is a screening signal, not proof of semantic equivalence. A person must confirm a duplicate before its test record is omitted from an export.

## Features

- Compare training and test JSONL files using normalized exact matching and character TF-IDF cosine similarity.
- Highlight candidate pairs with changed numbers or selected condition/negation words.
- Review each pair as **duplicate** or **keep**, and undo the most recent review action.
- Persist decisions, undo history, and UTC audit events locally without storing sample text.
- Download cleaned JSONL files, a per-candidate change manifest, and an export summary as a ZIP archive.
- Preserve source records, IDs, and extra fields; never overwrite uploaded data.
- Run offline after installation. Dataset contents are not sent to external services.

## Technical architecture

```text
JSONL inputs
    |
    v
app.py (Streamlit UI) ---> guard.py (validation and detection)
    |                             |
    |                             +-- NFKC/case-folded exact matching
    |                             +-- character 1-3 gram TF-IDF cosine similarity
    |                             +-- critical-token risk flags
    |
    +-- private_data/reviews.json (local decisions and audit history)
    |
    +-- ZIP export: clean train/test JSONL + changes.jsonl + summary.json
```

- `app.py` provides the Streamlit upload, overview, review, undo, and export workflow.
- `guard.py` implements JSONL validation, candidate detection, risk flags, review persistence, metrics, and non-destructive export.
- Review state is keyed by a SHA-256 signature of the exact input contents and threshold. A changed input or threshold starts a separate review.
- Review persistence uses an atomic local file replacement. `private_data/` is Git-ignored; the review file contains sample IDs, decisions, and timestamps, not text.

## Requirements and installation

Python 3.10 or later is required. Python 3.11 is recommended.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Streamlit prints the local URL when the server starts (normally http://localhost:8501). The app opens with the bundled sample datasets. To use your own data, turn off **Use built-in acceptance samples** and upload one training JSONL and one test JSONL file.

## Input format

Each UTF-8 JSONL record must be a JSON object with a unique, non-empty string `id`, a non-empty string `text`, and a non-empty string `source`. Other fields are preserved in exported JSONL. Blank lines are ignored, and IDs must be unique within each split.

```json
{"id":"q1","text":"How do I sort a list?","source":"training.jsonl","language":"en"}
```

Invalid JSON, missing or blank required values, duplicate IDs, invalid UTF-8 uploads, and comparisons exceeding 2 million train/test pairs are rejected with an error.

## Sample data and acceptance cases

The bundled `samples/train.jsonl`, `samples/test.jsonl`, and `samples/labels.json` are synthetic examples (3 training records, 4 test records, and 12 cross-split pairs). At the default threshold of `0.35`, the scanner returns:

| Pair | Case | Detection | Review guidance |
| --- | --- | --- | --- |
| `tr1` / `te1` | Whitespace-only change | Normalized exact match, score 1.0 | Confirm duplicate |
| `tr2` / `te2` | Paraphrased wording | Character TF-IDF candidate, score 0.6964 | Human review |
| `tr3` / `te3` | Negation/condition reversal | Candidate, score 0.8666; risk flag raised | Keep; do not infer equivalence from similarity |
| `te4` | No labeled match | No candidate | No action |

The labeled duplicate pairs are `tr1/te1` and `tr2/te2`. On this 12-pair synthetic universe, the observed candidate metrics are **TP 2, FP 1, FN 0, TN 9** (precision 0.667, recall 1.0, accuracy 0.917). After confirming the two labeled duplicates and marking the condition-reversal candidate as keep, reviewed metrics are **TP 2, FP 0, FN 0, TN 10** (precision, recall, and accuracy 1.0). These are results on the bundled synthetic labels only; they are not a production accuracy guarantee.

The UI requires an explicit decision before removal. If any training/test pair for a test record is confirmed duplicate, that test record is omitted from the **exported copy**. The training split and original files remain untouched.

## Review persistence and privacy

The local `private_data/reviews.json` store persists decisions and the undo/audit history across app restarts. It is intentionally excluded from Git. Back it up separately if you need to retain local review records.

Before sharing data or publishing a repository, check that it contains no private datasets, credentials, Streamlit secrets, local review store, or user-generated exports. Never commit tokens or credentials. The app does not upload data to a remote service, but a deployed Streamlit app is publicly reachable unless access is otherwise restricted: do not upload sensitive data to an untrusted deployment.

## Tests and verification

Run the complete automated test suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

```bash
.venv/bin/python -m pytest -q
```

The project test suite covers input validation and malformed data, exact and near-match detection, critical-token risk flags, review decisions and undo, persistent audit history, export behavior, and labeled metrics.

**Latest recorded local run:** Python 3.11; `22 passed` (pytest 9.2.0). The bundled synthetic case metrics are reported above. The Streamlit interface can be smoke-tested locally; automated pytest does not simulate browser uploads or confirm a browser download.

GitHub Actions runs pytest on pushes and pull requests using Python 3.11.

## Known limitations

- Character n-gram similarity is heuristic: it can miss paraphrases and produce false positives. It is not a semantic embedding model.
- Risk flags inspect selected numeric, negation, and condition tokens; they are warnings, not a proof of changed meaning.
- Every candidate, including whitespace-insensitive exact matches, requires human review before removal.
- Comparisons are quadratic and limited to 2 million train/test pairs. The app is for local small-to-medium datasets, not distributed production-scale scanning.
- Synthetic labels are small and do not establish real-world precision or recall.
- Review persistence is a local JSON file, not a multi-user database. Concurrent writers are not coordinated.

## Repository layout

```text
.
├── .github/workflows/tests.yml
├── .streamlit/config.toml
├── app.py
├── guard.py
├── requirements.txt
├── samples/                 # synthetic data and labels
├── tests/
└── README.md
```

`examples/` contains a sample evaluation report and a generated sample ZIP. Confirm that these remain synthetic and appropriate for public release before publishing.

## GitHub release

1. Install Git and create an empty GitHub repository. Select an appropriate license if you intend to grant reuse rights; this project does not assume one.
2. From PowerShell in the project directory, inspect the files and create the initial commit:

   ```powershell
   git config user.name "Your Name"
   git config user.email "you@example.com"
   git status --short
   git add .gitignore AGENTS.md README.md app.py guard.py requirements.txt tests samples examples .github .streamlit/config.toml
   git status --short
   git diff --cached --stat
   git diff --cached
   git commit -m "Initial DatasetGuard release"
   git branch -M main
   git remote add origin https://github.com/<OWNER>/DatasetGuard.git
   git push -u origin main
   ```

3. Replace `<OWNER>` with your GitHub account or organization. Use Git Credential Manager or another secure Git credential flow. Never put an access token in the remote URL or source files.
4. Confirm the GitHub Actions test workflow passes before creating a release. To tag a release, run `git tag v0.1.0` and `git push origin v0.1.0`, then create a GitHub Release from that tag.

## Streamlit Community Cloud deployment

This repository includes `.streamlit/config.toml` for the public app theme. `requirements.txt` lists the runtime dependencies, and `app.py` is the entry point. No secrets are required.

1. Push the reviewed repository to GitHub and confirm the default branch and Actions checks are green.
2. Sign in to Streamlit Community Cloud, choose **Create app**, select the repository, branch, and `app.py`, then deploy.
3. Open the generated public URL and smoke-test the sample scan, review/undo, and ZIP export in the deployed app.
4. Treat the URL as public. Do not upload private datasets. Local review persistence is not a reliable shared or durable multi-user database on an ephemeral cloud runtime; use the local app for persistent local audit records.

**Deployment status:** Community Cloud deployment and public-network/browser verification have not been performed as part of this project handoff.
