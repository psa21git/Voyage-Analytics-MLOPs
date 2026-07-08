# Voyage Analytics MLOps - Execution Guide

This guide provides the step-by-step procedure to execute the Voyage Analytics MLOps project from ingestion through model building, validation, tracking, registry promotion, monitoring, and API serving.

---

## Phase 0: Prerequisites & Setup

First, set up your Python environment and install the required dependencies:

1. Ensure you have python installed. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate
   ```

2. Install all required dependencies from [requirements.txt](file:///d:/LABMENTIX%20-%20Internship/FINAL%20PROJECT/Voyage%20Analytics%20MLOPs/requirements.txt):
   ```bash
   pip install -r requirements.txt
   ```

3. Verify that the raw dataset files (`users.csv`, `hotels.csv`, `flights.csv`) exist in the [datasets](file:///d:/LABMENTIX%20-%20Internship/FINAL%20PROJECT/Voyage%20Analytics%20MLOPs/datasets) directory.

---

## Phase 1: Data Profiling & Feature Store Generation

Before training models, you need to ingest the raw data and build the features.

1. **Profile Raw Data**: Run the data loader to profile the CSV files and check relationships:
   ```bash
   python src/data/loader.py
   ```
   * *Output:* Basic dataset shapes and statistics printed to the console.

2. **Generate and Store Features**: Run the builder script to run the cleaning logic, compute rolling features, and create the feature store:
   ```bash
   python src/features/builder.py
   ```
   * *Output:* Creates `.parquet` files (such as `users_features.parquet` and `training_features.parquet`) in the `data/feature_store` folder.

3. **Validate Feature Store**: Run the validation script to verify schema conformity and check for null values:
   ```bash
   python src/features/validation.py
   ```
   * *Output:* Confirms features are valid or throws an assertion error if there are missing values in key columns.

---

## Phase 2: End-to-End ML Pipeline Orchestration

Rather than running individual model training files, you can run the entire ML pipeline from ingestion to deployment using the orchestrator:

```bash
python src/pipelines/orchestrator.py
```

**What this step does under the hood:**
1. Validates the raw data schema using [validation.py](file:///d:/LABMENTIX%20-%20Internship/FINAL%20PROJECT/Voyage%20Analytics%20MLOPs/src/features/validation.py).
2. Builds the feature store and runs validation on the Parquet tables.
3. Automatically runs all 3 model training scripts:
   * [models/train_flight_price.py](file:///d:/LABMENTIX%20-%20Internship/FINAL%20PROJECT/Voyage%20Analytics%20MLOPs/src/models/train_flight_price.py) (Flight price regressor)
   * [models/train_hotel_recommender.py](file:///d:/LABMENTIX%20-%20Internship/FINAL%20PROJECT/Voyage%20Analytics%20MLOPs/src/models/train_hotel_recommender.py) (Hotel recommender)
   * [models/train_churn.py](file:///d:/LABMENTIX%20-%20Internship/FINAL%20PROJECT/Voyage%20Analytics%20MLOPs/src/models/train_churn.py) (User churn classifier)
4. Uses MLflow to track parameters/metrics, register versions, and promote models to the `Production` stage if they outperform active ones (via [registry.py](file:///d:/LABMENTIX%20-%20Internship/FINAL%20PROJECT/Voyage%20Analytics%20MLOPs/src/pipelines/registry.py)).

---

## Phase 3: Serve Predictions via Web Server & Dashboard

Once the model binary files are saved in the `models` directory:

1. **Launch the API server**:
   ```bash
   python src/api/app.py
   ```
2. **Access the Dashboard**: Open your web browser and navigate to `http://localhost:5000` (or `http://127.0.0.1:5000`).
   * Here, you can test endpoints (like predictions or user feature lookups) interactively on the UI.
