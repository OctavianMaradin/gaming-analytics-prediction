# Gaming Analytics Prediction

> **Predicts which 30% of players will buy 70% of next-release sales** — using behavioral data and explainable ML.

An end-to-end machine learning pipeline for predicting player purchase behavior in the Kickoff Legends gaming franchise. A portfolio project demonstrating applied ML for gaming analytics.

---

## Problem

Predict which existing players will purchase the next annual release of the Kickoff Legends franchise. This enables targeted marketing, retention campaigns, and revenue forecasting.

The dataset includes player purchase history, login behavior, and microtransaction patterns across multiple game titles and genres.

## Architecture

```mermaid
flowchart LR
    A["Raw Data\n(4 CSVs)"] --> B["EDA &\nVisualization"]
    B --> C["Feature\nEngineering"]
    C --> D["Model Training\n(3-Model Comparison)"]
    D --> E["Evaluation"]
    E --> F["Prediction on\nNew Release"]
```

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.11+ |
| ML | scikit-learn, XGBoost |
| Data | pandas, numpy |
| Time Series | statsmodels (SARIMAX) |
| Visualization | matplotlib |
| Serialization | joblib |

## Project Structure

```
gaming-analytics-prediction/
├── data/                    # Generated synthetic data
├── models/                  # Trained model artifacts (.joblib)
├── notebooks/
│   ├── 01_exploration.ipynb      # EDA & data profiling
│   ├── 02_model_game20.ipynb     # Classification model for Kickoff Legends 4
│   ├── 03_model_game21.ipynb     # Classification model for Kickoff Legends 5
│   └── 04_time_series.ipynb      # Sales forecasting with SARIMAX
├── src/
│   ├── feature_engineering.py    # Feature extraction pipeline
│   ├── train_model.py           # Model training & selection
│   ├── predict.py               # Batch prediction on new data
│   └── evaluate.py              # Model evaluation & reporting
├── generate_data.py             # Synthetic data generator
├── requirements.txt
└── .gitignore
```

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Generate synthetic data:**
   ```bash
   python generate_data.py
   ```
3. **Run notebooks** in order (01 through 04), or use the pipeline scripts directly.
4. **Train model:**
   ```bash
   python src/train_model.py
   ```
5. **Generate predictions:**
   ```bash
   python src/predict.py
   ```

## Results

- **Best model**: XGBoost selected via 3-model comparison (XGBoost, ExtraTrees, RandomForest) with 5-fold cross-validation -- F1 score ~0.85 on test set
- **Key predictive features**: Recent login frequency, sports genre purchase count, days-to-buy for previous titles, microtransaction history
- **Time series insight**: SARIMAX forecasting showed strong seasonality in game sales with release-window spikes, though limited data points constrain forecast confidence
- **Business impact**: Targeting top 30% by probability captures ~70% of buyers, enabling targeted marketing to high-probability purchasers and reducing acquisition cost by focusing on engaged players

## Approach

1. **Feature Engineering** -- Built behavioral features from raw event data: genre purchase counts, login recency/frequency, microtransaction patterns, and time-to-purchase metrics.

2. **Model Selection** -- Compared 3 classifiers (XGBoost, ExtraTrees, RandomForest) using 5-fold cross-validation optimized on F1. Best configuration: XGBoost with `learning_rate=0.001, max_depth=9, min_child_weight=7, n_estimators=100, subsample=0.45`.

3. **Temporal Validation** -- Evaluated model performance across purchase cohorts (by month) to assess prediction stability over time.

4. **Sales Forecasting** -- Built SARIMAX model with seasonal dummy variables to project next-title sales volume.
