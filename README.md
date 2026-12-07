# ABC + CatBoost GPU S-box — Kaggle edition

## Method
Discrete ABC explores the 256! permutation search space (CPU). Optuna Study A tunes ABC only. Optuna Study B tunes CatBoost only. The final hybrid flow is ABC initial search -> CatBoost GPU proposal -> ABC refinement. All candidate S-boxes are re-evaluated with the same six cryptographic metrics and equal weights.

## Run in Kaggle
1. Create/open a Kaggle Notebook.
2. Settings > Accelerator > GPU; select an available NVIDIA GPU.
3. Enable Internet if package installation is needed.
4. Run every cell in order. The dependency guard checks NumPy/SciPy/Numba/CatBoost consistency. If it repairs the core stack, restart the Kaggle session and run again.
5. The notebook checks `nvidia-smi`, CatBoost GPU availability, and runs a GPU training smoke test. CatBoost uses `task_type='GPU'`, `devices='0'`; there is no CPU fallback.
6. ABC and Numba cryptographic evaluation remain on CPU.

## Outputs
All results are generated under `/kaggle/working/ABC_CatBoost_Refined_Project` and the ZIP is `/kaggle/working/ABC_CatBoost_Streamlit_GitHub.zip`. Download the ZIP from the Kaggle notebook Output panel after a successful run.

## Streamlit deployment
Extract the ZIP. Upload the contents of `ABC_CatBoost_Refined_Project` to the root of a GitHub repository, keeping `app.py` and `requirements.txt` at repository root. On Streamlit Community Cloud, select `app.py` as the main file.

## Contents
The ZIP includes `app.py`, AES module, requirements, README, best and inverse S-box JSON, result/config files, Optuna trial CSVs, five CatBoost `.cbm` models and metadata, charts, image demo artefacts, and the Word report.

## Comparison
The Streamlit comparison intentionally contains exactly three S-boxes: ABC + CatBoost, S-box44 (Alamsyah et al.), and AES standard S-box.

## Security note
CBC is shown only as an educational experiment. It does not provide authentication/integrity protection and must not be used for production secrets.
