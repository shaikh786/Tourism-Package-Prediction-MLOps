# Tourism Package Prediction - MLOps Pipeline

Predicts whether a customer will purchase the **Wellness Tourism Package** for "Visit with Us".

* `tourism_project/data` - raw dataset
* `tourism_project/model_building` - data registration (`data_register.py`), preparation (`prep.py`) and training (`train.py`, XGBoost + GridSearchCV + MLflow)
* `tourism_project/deployment` - Streamlit app (`app.py`), its `requirements.txt` and the trained model committed by the pipeline
* `.github/workflows/pipeline.yml` - CI/CD pipeline: register dataset -> prepare data -> train and commit model

The pipeline runs on every push to `main` and can be started manually from the Actions tab.
