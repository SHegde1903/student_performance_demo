# Student Performance Analysis — Demo (Local)

This demo is a simplified, local implementation of the Student Performance Analysis project (Option 1).
It uses CSV files as input, trains simple RandomForest models (classification + regression), and provides a Streamlit dashboard for visualization and per-student predictions.

## Structure
- `data_students.csv` — sample student details
- `data_performance.csv` — sample performance metrics and scores
- `train_model.py` — script to train and save models into `./models/`
- `models/` — directory where trained models (`pass_clf.pkl`, `score_reg.pkl`) are stored
- `streamlit_app.py` — Streamlit dashboard (run with `streamlit run streamlit_app.py`)
- `requirements.txt` — Python dependencies

## How to run (local)
1. Create and activate a Python virtual environment (recommended):
   ```bash
   python3 -m venv venv
   source venv/bin/activate     # Linux/macOS
   venv\Scripts\activate      # Windows (PowerShell)
   ```
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Train models locally (this also runs automatically from the Streamlit UI):
   ```bash
   python train_model.py
   ```
4. Run the Streamlit app:
   ```bash
   streamlit run streamlit_app.py
   ```

## Notes
- This is intended as a demo to get started quickly. For larger datasets or production, integrate PySpark/HDFS/Kafka and deploy models using a model server.
- The demo uses a naive pass/fail threshold (final >= 50). Adjust as needed.
