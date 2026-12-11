# Submission checklist
- Download the three source datasets linked in A3.md; verify headers, sample address and label counts with your coding agent (EDA only).
- Read the five harness references; confirm or revise the proposed decisions.
- Open a fresh coding-agent session in this folder; ask what to do for Assignment 3. Save actual response and fix one issue; update A3.md.
- Commit files to your public course GitHub repository. Do not commit raw datasets.
- Record <=10 minutes with screen, face and voice: show harness, actual walk test, framing, model choices, validation, features and verification evidence. Explain in your own words.

## A4 — reproduce locally (Python 3.13)
Place the three original files in `data/` (not committed). From repository root:

```powershell
python -m pip install -r requirements.txt
python build.py --raw data
python train.py configs/00_dummy.json
python train.py configs/01_logistic.json
python train.py configs/02_forest.json
python train.py configs/03_logistic_raw.json
python train.py configs/04_forest_reduced.json
python -m unittest -v test_pipeline
```
The final holdout has already been evaluated; do not rerun it for tuning. `finalize.py` refuses to overwrite existing holdout results. Saved results and final model are included. The raw data and labeled table are excluded from the upload package; rebuild them locally. The saved count and example files are also copied to results for evidence. Use only trusted joblib files.
