# Dark Fleet Round 2 — Team Code_WithAI

**Best recorded public macro-F1:0.4085.** Notebook and approach for organizer review.

- [Executed submission notebook](Dark_Fleet_Round2.ipynb)
- [Approach and validation](APPROACH.md)
- [Original winning CSV](submissions/submission_65M5c35_10O_25V_20261212.csv)
- [Original modelling source](training_source/)
- [Saved policy](inputs/decision_policy.json)

The notebook reconstructs all15,000 submitted labels from four frozen probability components and checks the exact CSV SHA-256:

`fa1f7906a8256eb7fbfda46ab338c4bc5fc2058684cb09920dee8f4e48abb9dc`

## Run locally

```bash
git clone https://github.com/Vipul-gujar311/dark-fleet-round2-submission.git
cd dark-fleet-round2-submission
python -m pip install -r requirements.txt
python reproduce_best_04085.py --rebuild-blend --out outputs/submission.csv
```

Open `Dark_Fleet_Round2.ipynb` in Jupyter or [Colab](https://colab.research.google.com/github/Vipul-gujar311/dark-fleet-round2-submission/blob/codex/submission/Dark_Fleet_Round2.ipynb). The notebook auto-clones this repository if its inputs are not present.

## Package contents

`inputs/`: 25,000-row training OOF and15,000-row test probabilities with explicit ship IDs and18class columns, component exports, class order, decision multipliers, evidence flags and fold metadata. `cat_stage2_models/`: five saved CatBoost graph models. `training_source/`: original scripts in their relative directory layout; the modelling source requires the official data and additional feature/cache artifacts.

**Reproducibility scope:** the notebook is a runnable, executed prediction-reproduction notebook. Full raw-ping retraining of every historical team component is not self-contained here. See [APPROACH.md](APPROACH.md) and [training instructions](training_source/README.md) for limitations and required assets. Final team blend validation is decision-layer meta-CV on cached OOF, not fully nested end-to-end validation.

Competition-provided data/derived features are synthetic. Raw multi-million-row ping files, credentials, private account details and unrelated workspace files are not published. Historical teammate components are credited as Ours and Vishwajeet rather than claimed as independently reimplemented.
