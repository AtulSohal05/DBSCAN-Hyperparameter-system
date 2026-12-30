# DBSCAN Hyperparameter Recommendation System

A beginner-friendly Streamlit application that tests DBSCAN `eps` and `min_samples` combinations and explains its recommendation.

## Features
- Load the included customer sample CSV or upload another CSV.
- Select numeric features; identifier columns such as `customer_id` should not be used.
- Median imputation for missing numeric values and standard scaling.
- K-distance plot to guide the candidate `eps` range.
- Automated DBSCAN grid search across multiple parameter combinations.
- Evaluation using cluster count, noise percentage, silhouette score (only when valid), and cluster sizes.
- Explainable ranking, cluster visualisation, comparison table, and CSV export.

## Run on Windows
1. Install Python 3.10 or newer.
2. Open Command Prompt in this project folder.
3. Create a virtual environment:
   ```bash
   py -m venv .venv
   ```
4. Activate it:
   ```bash
   .venv\Scripts\activate
   ```
5. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
6. Start the app:
   ```bash
   streamlit run app.py
   ```
7. Streamlit will open the dashboard in your browser. If it does not, open the local URL printed in the terminal (usually `http://localhost:8501`).

## Dataset
The included `DBSCAN_Customer_Data.csv` contains 270 synthetic customer behaviour records:
- `customer_id`: unique identifier; excluded from clustering features.
- `annual_spend`: approximate annual spending.
- `visits_per_year`: annual visit count.
- `average_basket_value`: average purchase value.

The sample data is synthetic and must not be treated as real customer research.

## How the recommendation works
1. Selected numeric columns are converted to numeric values; invalid values become missing.
2. Rows where every selected feature is missing are excluded. Remaining missing values are median-imputed.
3. Features are standardised with `StandardScaler`.
4. A sorted k-distance curve is generated using the largest selected `min_samples` value. Its bend can guide the `eps` search interval; it is not treated as a guaranteed optimum.
5. DBSCAN is run for every selected `eps` and `min_samples` combination.
6. Each trial records:
   - Cluster count, excluding label `-1`.
   - Noise percentage.
   - Silhouette score on non-noise points only, when at least two clusters and a valid score are available.
   - Smallest and largest cluster sizes.
7. A trial is eligible when it has at least two clusters, less than 85% noise, a smallest cluster of at least two records, and a valid silhouette score.
8. Eligible trials are ranked using:
   - 50%: silhouette score, linearly mapped from [-1, 1] to [0, 1].
   - 30%: non-noise coverage (`1 - noise percentage`).
   - 20%: smallest-cluster / largest-cluster size ratio.

The weights and eligibility thresholds are transparent demonstration choices, not universal DBSCAN standards. A high score alone does not prove that clusters are meaningful. Inspect the visualisation and comparison table and consider domain knowledge.

If no trial is eligible, the app displays a fallback trial for exploration but clearly labels it as **not a validated recommendation**.

## Project structure
```text
DBSCAN_Hyperparameter_Recommendation_System/
├── app.py
├── DBSCAN_Customer_Data.csv
├── requirements.txt
└── README.md
```

## Limitations
- The 2D cluster chart is a PCA projection; clustering itself uses all selected scaled features.
- The automatic `eps` range is a starting point. Users can enable advanced controls to widen or narrow it.
- DBSCAN can struggle when clusters have substantially different densities.
- The sample dataset is synthetic.
