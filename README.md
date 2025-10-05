## AI-Powered Financial Planning for Students

Goal: Predict student spending patterns and recommend monthly budgets.

### Features
- Synthetic data generation for student financial profiles and monthly expenses
- Preprocessing to clean and engineer features
- Model training and selection per expense category (Linear Regression, Random Forest)
- Evaluation with MAE and R² metrics and plots (importances, residuals, actual-vs-pred)
- Budget recommender that respects income and savings constraints
- Streamlit app for interactive inputs and recommendations
- FastAPI backend with `/train` and `/recommend` endpoints
- Simple HTML page under `web/` that calls the API
- End-to-end pipeline script

### Quickstart (CLI)

1) Create a virtual environment and install dependencies
```bash
python -m venv .venv
. .venv/Scripts/activate  # on Windows PowerShell: . .venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

2) Run the end-to-end pipeline (generate -> preprocess -> train -> evaluate)
```bash
python main.py --run-all
# for a faster demo
python main.py --run-all --quick
```

3) Launch the Streamlit app
```bash
streamlit run app.py
```

### Run API + Web Page

1) Start the API
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

2) Open the UI
- Open `web/index.html` in your browser, OR
- Serve the `web/` folder with any static server. Example (Python):
```bash
python -m http.server 5500 --directory web
```
Then visit `http://localhost:5500`.

3) Flow
- Click "Train" (Quick=true) to train demo models
- Fill inputs and click "Recommend" to see category budgets

### Project Structure

```
.
├─ requirements.txt
├─ README.md
├─ config.yaml
├─ main.py
├─ app.py
├─ api/
│  └─ main.py
├─ web/
│  └─ index.html
├─ data/
│  ├─ raw/
│  └─ processed/
├─ artifacts/
│  ├─ models/
│  └─ reports/
└─ src/
   ├─ utils/
   │  ├─ io.py
   │  ├─ config.py
   │  └─ logging.py
   ├─ data/
   │  ├─ generate_data.py
   │  └─ preprocess.py
   ├─ models/
   │  ├─ train.py
   │  └─ evaluate.py
   └─ recommender/
      └─ budget.py
```

### Notes
- All outputs are written to `data/` and `artifacts/`.
- You can retrain models anytime with `python main.py --train`.
- The app will automatically load the latest saved models from `artifacts/models`.
