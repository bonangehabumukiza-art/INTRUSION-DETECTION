# Network Intrusion Detection — Machine Learning Practical (Part II)

This notebook follows the supplied practical instructions and uses the 50-row dataset provided with the assignment.

**Goal:** predict `label` (0 = Normal, 1 = Attack) using `count`, `rerror_rate`, and `failed_logins`.

**Excluded from model inputs:** `conn_id` (record identifier) and `attack_type` (descriptive category).  
**Important:** missing predictor values are intentionally retained in the raw dataset and handled by `SimpleImputer` inside each model pipeline.

## How to use
1. Extract the ZIP file.
2. Open `Network_Intrusion_Detection_Practical.ipynb` in Jupyter Notebook or JupyterLab.
3. Keep the CSV in the same folder as the notebook (it is already included).
4. Select **Kernel → Restart Kernel and Run All Cells**.
5. Save the notebook after it finishes. Outputs should then be visible.

## Files
- `Network_Intrusion_Detection_Practical.ipynb` — complete practical notebook.
- `Network-intrusion-detection-dataset.csv` — the supplied 50-row dataset.
- `requirements.txt` — Python package requirements.
- `run_analysis.py` — optional script version of the same workflow.
- `README.md` — this guide.

## Notes for interpreting results
- This is a very small sample (50 records), so evaluation scores can change substantially with a different split.
- A high score on this sample does not prove the models will detect real-world telecom attacks reliably.
- Recall for class 1 (Attack) is especially important because false negatives mean attacks were missed.
- The confusion matrix uses rows = actual class and columns = predicted class.
