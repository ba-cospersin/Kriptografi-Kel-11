# ABC + CatBoost GPU — 8-bit S-box

## Method
Discrete ABC explores permutation S-boxes (CPU). Optuna Study A tunes ABC only.
Optuna Study B tunes CatBoost only. Final hybrid: ABC initial → CatBoost GPU proposal
→ ABC refinement. All candidate S-boxes are evaluated using the same six-metric evaluator.

## Google Colab experiment
Select Runtime → Change runtime type → GPU (A100 if available), then run all cells
from top to bottom. The notebook performs a CatBoost GPU smoke test. CatBoost uses
task_type=GPU and devices=0 with no CPU fallback. ABC and the Numba evaluator remain CPU-based.

## Streamlit deployment
Upload the contents of this project folder to the root of a GitHub repository.
Set app.py as the Main file path in Streamlit Community Cloud.

## Comparison table
Only ABC + CatBoost, S-box44 (Alamsyah et al.), and AES standard S-box are included.

## Research artifacts
The project contains the best and inverse S-box, metrics, Optuna trial CSV files,
five CatBoost GPU models and metadata, plots, AES module, and Word report.
