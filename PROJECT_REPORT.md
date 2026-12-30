# Project Report: DBSCAN Hyperparameter Recommendation System

## 1. Aim
Build a tool that analyses a dataset, tests multiple DBSCAN parameter combinations, compares clustering results, and recommends a suitable configuration with an explanation.

## 2. Dataset
The supplied CSV contains 270 synthetic customer behaviour records and four columns: `customer_id`, `annual_spend`, `visits_per_year`, and `average_basket_value`. The identifier is not a clustering feature. The other three columns describe customer spending and visit behaviour. The data is synthetic and is not real customer research.

## 3. Workflow
1. Load the CSV and select numeric behaviour features.
2. Convert invalid numeric values to missing values, median-impute missing values, and standardise features.
3. Generate a k-distance curve to help choose a candidate `eps` range.
4. Run DBSCAN for a grid of `eps` and `min_samples` combinations.
5. Record cluster count, noise percentage, silhouette score where valid, and cluster sizes.
6. Rank eligible trials using the documented multi-metric rule.
7. Visualise the selected result using a two-component PCA projection and provide a parameter comparison table.

## 4. Evaluation and ranking
Noise is the percentage of records labelled `-1`. The silhouette score is computed only on non-noise records and only when at least two clusters exist and the score is mathematically valid. The ranking uses 50% silhouette quality, 30% non-noise coverage, and 20% smallest-to-largest cluster size ratio. Eligibility requires at least two clusters, less than 85% noise, a smallest cluster of at least two records, and a valid silhouette score.

These are documented project-specific choices rather than universal rules. The app warns when no trial meets the eligibility rules and does not present its fallback as a validated recommendation.

## 5. Deliverables
- `app.py`: Streamlit application.
- `DBSCAN_Customer_Data.csv`: supplied sample dataset.
- `requirements.txt`: Python dependencies.
- `README.md`: setup and usage guide.
- Dashboard outputs: k-distance plot, parameter comparison, recommended settings, and cluster visualisation.

## 6. Conclusion
The application makes DBSCAN parameter exploration more systematic and explainable. The recommended pair depends on feature selection, preprocessing, the candidate search range, and the evaluation criteria. Users should inspect the clusters and use domain knowledge rather than treating the ranking as an unquestionable answer.
