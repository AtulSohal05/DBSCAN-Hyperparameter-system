import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="DBSCAN Parameter Advisor", page_icon="🧭", layout="wide")
st.title("DBSCAN Hyperparameter Recommendation System")
st.caption("Explore DBSCAN settings, compare clustering quality, and receive an explainable recommendation.")

DEFAULT_FEATURES = ["annual_spend", "visits_per_year", "average_basket_value"]

def prepare_data(frame, features):
    numeric = frame[features].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    keep = numeric.notna().any(axis=1)
    numeric = numeric.loc[keep]
    if numeric.empty:
        raise ValueError("The selected columns do not contain usable numeric values.")
    imputer = SimpleImputer(strategy="median")
    values = imputer.fit_transform(numeric)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)
    return numeric.index.to_numpy(), scaled, imputer, scaler

def evaluate_grid(X, eps_values, min_samples_values):
    rows, labels_by_key = [], {}
    for m in min_samples_values:
        model = NearestNeighbors(n_neighbors=min(m, len(X)))
        model.fit(X)
        for eps in eps_values:
            labels = DBSCAN(eps=float(eps), min_samples=int(m)).fit_predict(X)
            clusters = sorted(set(labels) - {-1})
            mask = labels != -1
            noise_pct = float(np.mean(labels == -1) * 100)
            sizes = [int(np.sum(labels == c)) for c in clusters]
            silhouette = np.nan
            if len(clusters) >= 2 and mask.sum() > len(clusters):
                try:
                    silhouette = float(silhouette_score(X[mask], labels[mask]))
                except ValueError:
                    pass
            rows.append({
                "eps": float(eps),
                "min_samples": int(m),
                "clusters": len(clusters),
                "noise_pct": noise_pct,
                "silhouette": silhouette,
                "smallest_cluster": min(sizes) if sizes else 0,
                "largest_cluster": max(sizes) if sizes else 0,
                "cluster_sizes": ", ".join(map(str, sizes))
            })
            labels_by_key[(float(eps), int(m))] = labels
    results = pd.DataFrame(rows)
    # Eligibility and ranking are deliberately transparent and documented in the README.
    results["eligible"] = (
        (results["clusters"] >= 2) &
        (results["noise_pct"] < 85) &
        (results["smallest_cluster"] >= 2) &
        results["silhouette"].notna()
    )
    results["ranking_score"] = np.nan
    eligible = results["eligible"]
    if eligible.any():
        # Normalize silhouette from [-1, 1] to [0, 1].
        sil = ((results.loc[eligible, "silhouette"] + 1) / 2).clip(0, 1)
        # Prefer a moderate noise fraction; 0% is not penalized, >60% is penalized progressively.
        noise_quality = (1 - results.loc[eligible, "noise_pct"] / 100).clip(0, 1)
        # Reward solutions where the smallest cluster is not vanishingly small.
        size_quality = (results.loc[eligible, "smallest_cluster"] /
                        results.loc[eligible, "largest_cluster"]).clip(0, 1)
        results.loc[eligible, "ranking_score"] = (
            0.50 * sil + 0.30 * noise_quality + 0.20 * size_quality
        )
    return results, labels_by_key

with st.sidebar:
    st.header("1. Dataset")
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        data = pd.read_csv(uploaded)
    else:
        default_path = Path(__file__).with_name("DBSCAN_Customer_Data.csv")
        data = pd.read_csv(default_path) if default_path.exists() else pd.DataFrame()
        st.info("Using the project sample dataset." if not data.empty else "Upload a CSV to begin.")

if data.empty:
    st.warning("No dataset loaded. Upload a CSV file to continue.")
    st.stop()

st.subheader("Dataset preview")
st.write(f"**Rows:** {len(data):,}  |  **Columns:** {len(data.columns)}")
st.dataframe(data.head(10), use_container_width=True)

numeric_candidates = data.select_dtypes(include=np.number).columns.tolist()
suggested = [c for c in DEFAULT_FEATURES if c in numeric_candidates]
if not suggested:
    suggested = numeric_candidates
if not numeric_candidates:
    st.error("This CSV has no numeric columns to cluster.")
    st.stop()

st.sidebar.header("2. Feature selection")
features = st.sidebar.multiselect(
    "Choose numeric clustering features",
    options=numeric_candidates,
    default=suggested,
    help="Do not include identifier columns such as customer_id."
)
if not features:
    st.warning("Select at least one numeric feature.")
    st.stop()
if any(c.lower().endswith("_id") or c.lower() == "id" for c in features):
    st.sidebar.warning("An ID-like column is selected. Remove it because identifiers are not behaviour features.")

try:
    valid_index, X, imputer, scaler = prepare_data(data, features)
except Exception as exc:
    st.error(f"Preprocessing failed: {exc}")
    st.stop()

st.sidebar.header("3. Search settings")
max_m = max(2, min(20, len(X) - 1))
min_m_values = st.sidebar.multiselect(
    "min_samples candidates",
    options=list(range(2, max_m + 1)),
    default=[m for m in [3, 4, 5, 6, 8, 10] if m <= max_m] or [2]
)
if not min_m_values:
    st.warning("Select at least one min_samples value.")
    st.stop()

# k-distance values are computed using the largest selected min_samples.
k = min(max(min_m_values), len(X))
neighbors = NearestNeighbors(n_neighbors=k).fit(X)
distances, _ = neighbors.kneighbors(X)
k_distances = np.sort(distances[:, -1])
q_low = max(float(np.quantile(k_distances, 0.50)), 0.01)
q_high = max(float(np.quantile(k_distances, 0.98)), q_low * 1.1)
if q_high <= q_low:
    q_high = q_low + 0.1
eps_values = np.unique(np.round(np.linspace(q_low, q_high, 12), 4))
eps_values = [float(v) for v in eps_values if v > 0]

st.sidebar.caption(f"Automatically generated eps range: {eps_values[0]:.4f} to {eps_values[-1]:.4f}")
if st.sidebar.checkbox("Show advanced eps range controls", value=False):
    eps_low = st.sidebar.number_input("Minimum eps", min_value=0.0001, value=float(eps_values[0]), format="%.4f")
    eps_high = st.sidebar.number_input("Maximum eps", min_value=float(eps_low + 0.0001), value=float(max(eps_values[-1], eps_low + 0.0001)), format="%.4f")
    eps_count = st.sidebar.slider("Number of eps values", 5, 30, 12)
    eps_values = np.linspace(eps_low, eps_high, eps_count).round(4).tolist()

st.subheader("K-distance plot")
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(np.arange(1, len(k_distances) + 1), k_distances)
ax.set_xlabel("Points sorted by distance")
ax.set_ylabel(f"Distance to {k}-th nearest neighbour")
ax.set_title("K-distance curve (use the bend as a guide, not an automatic answer)")
ax.grid(alpha=0.25)
st.pyplot(fig)
plt.close(fig)

st.subheader("Hyperparameter search")
with st.spinner("Testing DBSCAN parameter combinations..."):
    results, labels_map = evaluate_grid(X, eps_values, sorted(set(min_m_values)))

eligible_results = results[results["eligible"]].sort_values("ranking_score", ascending=False)
if eligible_results.empty:
    st.error("No trial met the recommendation rules. Try expanding the eps range or changing min_samples. The comparison table is still available below.")
    chosen = results.sort_values(["clusters", "noise_pct"], ascending=[False, True]).iloc[0]
    chosen_key = (float(chosen["eps"]), int(chosen["min_samples"]))
    recommendation_is_eligible = False
else:
    chosen = eligible_results.iloc[0]
    chosen_key = (float(chosen["eps"]), int(chosen["min_samples"]))
    recommendation_is_eligible = True

labels = labels_map[chosen_key]
cluster_count = len(set(labels) - {-1})
noise_pct = float(np.mean(labels == -1) * 100)
sil = chosen["silhouette"]

st.subheader("Recommended configuration")
if recommendation_is_eligible:
    st.success("Recommended trial found using the documented multi-metric ranking rule.")
else:
    st.warning("No eligible trial was found. The displayed trial is only a fallback for inspection, not a validated recommendation.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("eps", f"{chosen['eps']:.4f}")
c2.metric("min_samples", int(chosen["min_samples"]))
c3.metric("Clusters", cluster_count)
c4.metric("Noise", f"{noise_pct:.1f}%")
st.write(f"**Silhouette score:** {sil:.4f}" if pd.notna(sil) else "**Silhouette score:** Not valid for this result.")
if recommendation_is_eligible:
    st.write(
        f"The selected trial produced **{cluster_count} clusters** with **{noise_pct:.1f}% noise**. "
        f"Its silhouette score on non-noise records is **{sil:.3f}**. "
        "It ranked highest among eligible trials using silhouette (50%), non-noise coverage (30%), "
        "and the smallest-to-largest cluster size ratio (20%). Inspect the plot and table before using "
        "the grouping for any real decision."
    )

st.subheader("Cluster visualisation")
if X.shape[1] >= 2:
    coords = PCA(n_components=2).fit_transform(X)
else:
    coords = np.column_stack([X[:, 0], np.zeros(len(X))])
fig, ax = plt.subplots(figsize=(8, 5))
for label in sorted(set(labels)):
    mask = labels == label
    name = "Noise (-1)" if label == -1 else f"Cluster {label}"
    ax.scatter(coords[mask, 0], coords[mask, 1], s=30, alpha=0.75, label=name)
ax.set_xlabel("Principal component 1")
ax.set_ylabel("Principal component 2")
ax.set_title("DBSCAN clusters (PCA projection; 2D view)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
ax.grid(alpha=0.2)
st.pyplot(fig)
plt.close(fig)
st.caption("PCA is used only to display the selected clustering in two dimensions; DBSCAN is fitted on all selected scaled features.")

st.subheader("Parameter comparison")
display_cols = ["eps", "min_samples", "clusters", "noise_pct", "silhouette", "smallest_cluster", "largest_cluster", "eligible", "ranking_score"]
st.dataframe(results[display_cols].sort_values(["eligible", "ranking_score"], ascending=[False, False]), use_container_width=True)
csv_bytes = results.to_csv(index=False).encode("utf-8")
st.download_button("Download comparison results (CSV)", csv_bytes, "dbscan_parameter_comparison.csv", "text/csv")

st.subheader("Preprocessing summary")
st.write(f"- Rows used: **{len(X)}** (rows with all selected features missing were excluded).")
st.write(f"- Missing numeric values were imputed using the **median**.")
st.write("- Selected features were standardised with **StandardScaler**.")
st.write(f"- Features used: **{', '.join(features)}**.")
st.info("This is a demonstration tool. DBSCAN recommendations depend on the dataset, selected features, scaling, and search range. The supplied customer data is synthetic and is not real customer research.")
