# Official IEEE Conference LaTeX Manuscript (`Paper/`)

This folder is **100% self-contained** and ready to upload directly to **Overleaf** (official IEEE Conference template `\documentclass[conference]{IEEEtran}`, `pdflatex` engine).

## Contents
- `main.tex` — Complete 6-page two-column IEEE conference manuscript (`pdflatex`-safe pure ASCII; Romanized Bangla linguistic examples with English glosses).
- `references.bib` — 21 verified peer-reviewed and official Hugging Face BibTeX citations (`IEEEtran.bst`).
- `figures/` — Vector PDF figures referenced via relative paths:
  - `figures/fig05_model_wer_cer_and_sdi.pdf`
  - `figures/fig06_speaker_model_heatmaps.pdf`
  - `figures/fig07_fertility_and_pareto.pdf`
  - `figures/fig08_error_profile_and_insertions.pdf`

## How to Compile on Overleaf (Takes 30 Seconds)
1. Zip the contents of this `Paper/` folder (`main.tex`, `references.bib`, and `figures/`).
2. In Overleaf, click **New Project → Upload Project** and select the ZIP (or create a new project from the official IEEE Conference Template and upload `main.tex`, `references.bib`, and `figures/`).
3. Ensure **Menu → Compiler** is set to **`pdfLaTeX`** and **Main document** is **`main.tex`**.
4. Click **Recompile** — produces a clean, 6-page two-column IEEE conference PDF (including all 21 references) with zero Overleaf warnings or column overflows.
