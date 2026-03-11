# Copilot / AI Agent Instructions for ginet_mirna

Purpose
- Help contributors and AI agents quickly understand, run, and modify this small analysis repo.

Quick overview
- This repository contains a lightweight data-preprocessing script that converts MATLAB `.mat` data into tabular form.
- Raw data lives in `data/` (example: `data/GINETdata_forA3.mat`). Scripts live in `src/` (primary script: `src/preprocess.py`).

What to do first (developer workflow)
- Create a Python virtual environment and install runtime deps (this project uses `scipy` and `pandas`). Example:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install scipy pandas
```

- Run the preprocessing script after editing the top of `src/preprocess.py` to point to the actual file and variable name inside the `.mat`:

```bash
python src/preprocess.py
```

Key files and patterns (use these as anchors when changing behavior)
- `src/preprocess.py` — single-purpose script that calls `scipy.io.loadmat()` and converts a NumPy array to a `pandas.DataFrame`. The script expects you to set `mat_file_path` and the MATLAB variable key (inspect `mat_data.keys()` to find variable names).
- `data/GINETdata_forA3.mat` — canonical example data file included in the repo. Treat `data/` as the place for raw, committed small datasets.

Project-specific conventions and constraints
- Simple structure: one-off scripts in `src/` instead of a packaged Python project. Avoid introducing complex packaging unless requested.
- Relative paths: scripts expect relative paths (e.g., `data/...`). Keep paths relative so the repository is runnable out-of-the-box.
- Small repo — no test harness or CI present. Adding tests or CI is fine but ask/confirm before large structural changes.
- Do not commit large binary datasets. If you add new data, prefer external storage and document retrieval steps.

Patterns to follow when modifying code
- Keep functions small and focused. If you extract functionality from `src/preprocess.py`, place helpers in `src/` and add a simple CLI entry if needed.
- When reading a `.mat` file, first run `print(mat_data.keys())` to discover variable names; use that exact key when indexing (`mat_data['myVar']`).
- Preserve default behavior: scripts should produce an output CSV (`output_data.csv` by default) unless the change clearly improves UX and is documented.

Dependencies and external integrations
- Native Python libraries used: `scipy` (for `loadmat`) and `pandas`. There are no other external services or databases integrated.

Debugging tips for agents
- If a script fails on import, verify the virtual environment and installed versions of `scipy`/`pandas`.
- If `loadmat` loads but indexing fails, inspect `mat_data.keys()` to locate the correct variable name and shape.
- For shape mismatches, convert arrays carefully: ensure data is 2D (rows × columns) before constructing a `DataFrame`.

Pull request guidance for AI agents
- Keep changes minimal and focused; include a short PR description that explains why a change was made and how to test it (example: what `mat` file and variable name to use).
- If adding dependencies, update a `requirements.txt` and include a one-line install command in the PR description.

If anything is unclear
- Ask a human before performing large refactors, adding CI, or reorganizing the repository layout.

----
End of instructions — request feedback if any sections should be expanded.
