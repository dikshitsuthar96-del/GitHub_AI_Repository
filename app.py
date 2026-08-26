import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA

try:
    import hdbscan
except:
    hdbscan = None


st.set_page_config(
    page_title="GitHub AI Repository Clustering",
    layout="wide"
)

st.title("GitHub AI Repository Clustering")


# =====================================================
# SESSION STATE
# =====================================================

if "results" not in st.session_state:
    st.session_state.results = {}

if "X" not in st.session_state:
    st.session_state.X = None

if "best_k" not in st.session_state:
    st.session_state.best_k = None

if "k_scores" not in st.session_state:
    st.session_state.k_scores = None


# =====================================================
# 1. UPLOAD DATASET
# =====================================================

st.subheader("1. Upload Dataset")

file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if file is None:
    st.info("Please upload the CSV file.")
    st.stop()

# Load new dataset
df = pd.read_csv(file)

st.success("Dataset loaded successfully.")


# Reset results when a different dataset is uploaded
file_id = file.name + str(file.size)

if st.session_state.get("file_id") != file_id:

    st.session_state.file_id = file_id
    st.session_state.results = {}
    st.session_state.X = None
    st.session_state.best_k = None
    st.session_state.k_scores = None


# =====================================================
# 2. DATASET INFORMATION
# =====================================================

st.subheader("2. Dataset Information")

c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])

c3.metric(
    "Numeric Columns",
    len(df.select_dtypes(include="number").columns)
)

c4.metric(
    "Categorical Columns",
    len(df.select_dtypes(
        include=["object", "category"]
    ).columns)
)

c5.metric(
    "Missing Values",
    int(df.isnull().sum().sum())
)


if st.button("Show Dataset"):

    st.dataframe(
        df.head(),
        use_container_width=True
    )

    info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str),
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.subheader("Column Information")

    st.dataframe(
        info,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 3. CLUSTERING FEATURES
# =====================================================

st.subheader("3. Clustering Features")

features = [
    "stars",
    "forks",
    "open_issues",
    "size_kb"
]

st.write(
    "Features used:",
    ", ".join(features)
)

X_original = df[features].copy()


if st.button("Show Feature Statistics"):

    st.dataframe(
        X_original.describe().round(2),
        use_container_width=True
    )

    st.write("Missing values:")

    st.dataframe(
        X_original.isnull().sum().to_frame(
            "Missing Values"
        ),
        use_container_width=True
    )


# =====================================================
# 4. PREPROCESSING
# =====================================================

st.subheader("4. Preprocessing")

if st.button("Prepare Data"):

    if X_original.isnull().sum().sum() > 0:

        st.error(
            "Missing values are present in clustering features."
        )

    else:

        # Same notebook preprocessing
        X_log = np.log1p(X_original)

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(X_log)

        st.session_state.X = X_scaled

        # New preprocessing means old model results are removed
        st.session_state.results = {}
        st.session_state.best_k = None
        st.session_state.k_scores = None

        st.success(
            "Data prepared using log1p and StandardScaler."
        )


if st.session_state.X is None:
    st.stop()

X = st.session_state.X


# =====================================================
# 5. FIND BEST K
# =====================================================

st.subheader("5. Find Best K")

if st.button("Run Silhouette Analysis"):

    k_values = range(2, 11)

    scores = []

    for k in k_values:

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X)

        score = silhouette_score(
            X,
            labels
        )

        scores.append(score)

    best_k = list(k_values)[
        np.argmax(scores)
    ]

    st.session_state.best_k = best_k
    st.session_state.k_scores = scores

    st.write("Best K:", best_k)

    st.write(
        "Best Silhouette Score:",
        round(max(scores), 4)
    )

    result = pd.DataFrame({
        "K": list(k_values),
        "Silhouette Score": scores
    })

    st.dataframe(
        result.round(4),
        use_container_width=True,
        hide_index=True
    )


if st.button("Show Silhouette Graph"):

    if st.session_state.k_scores is None:

        st.warning(
            "Run Silhouette Analysis first."
        )

    else:

        k_values = list(range(2, 11))
        scores = st.session_state.k_scores
        best_k = st.session_state.best_k

        fig, ax = plt.subplots(
            figsize=(7, 4)
        )

        ax.plot(
            k_values,
            scores,
            marker="o"
        )

        ax.axvline(
            best_k,
            linestyle="--",
            label=f"Best K = {best_k}"
        )

        ax.set_xlabel(
            "Number of Clusters"
        )

        ax.set_ylabel(
            "Silhouette Score"
        )

        ax.set_title(
            "Silhouette Score Analysis"
        )

        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        ax.legend()

        plt.tight_layout()

        st.pyplot(fig)


# =====================================================
# 6. K-MEANS
# =====================================================

st.subheader("6. K-Means")

if st.button("Run K-Means"):

    if st.session_state.best_k is None:

        st.warning(
            "Run Silhouette Analysis first."
        )

    else:

        k = st.session_state.best_k

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X)

        sil = silhouette_score(
            X,
            labels
        )

        db = davies_bouldin_score(
            X,
            labels
        )

        st.session_state.results["K-Means"] = {
            "labels": labels,
            "silhouette": sil,
            "db": db,
            "noise": 0
        }


if "K-Means" in st.session_state.results:

    result = st.session_state.results["K-Means"]

    c1, c2 = st.columns(2)

    c1.metric(
        "Silhouette Score",
        f"{result['silhouette']:.4f}"
    )

    c2.metric(
        "Davies-Bouldin Score",
        f"{result['db']:.4f}"
    )


if st.button("Show K-Means Graph"):

    if "K-Means" not in st.session_state.results:

        st.warning("Run K-Means first.")

    else:

        labels = st.session_state.results[
            "K-Means"
        ]["labels"]

        pca = PCA(
            n_components=2,
            random_state=42
        )

        points = pca.fit_transform(X)

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.scatter(
            points[:, 0],
            points[:, 1],
            c=labels,
            cmap="tab10",
            s=15
        )

        ax.set_title("K-Means Clusters")
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")

        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        plt.tight_layout()

        st.pyplot(fig)


# =====================================================
# 7. AGGLOMERATIVE
# =====================================================

st.subheader("7. Agglomerative Clustering")

if st.button("Run Agglomerative"):

    if st.session_state.best_k is None:

        st.warning(
            "Run Silhouette Analysis first."
        )

    else:

        model = AgglomerativeClustering(
            n_clusters=st.session_state.best_k
        )

        labels = model.fit_predict(X)

        sil = silhouette_score(
            X,
            labels
        )

        db = davies_bouldin_score(
            X,
            labels
        )

        st.session_state.results[
            "Agglomerative"
        ] = {
            "labels": labels,
            "silhouette": sil,
            "db": db,
            "noise": 0
        }


if "Agglomerative" in st.session_state.results:

    result = st.session_state.results[
        "Agglomerative"
    ]

    c1, c2 = st.columns(2)

    c1.metric(
        "Silhouette Score",
        f"{result['silhouette']:.4f}"
    )

    c2.metric(
        "Davies-Bouldin Score",
        f"{result['db']:.4f}"
    )


if st.button("Show Agglomerative Graph"):

    if "Agglomerative" not in st.session_state.results:

        st.warning(
            "Run Agglomerative first."
        )

    else:

        labels = st.session_state.results[
            "Agglomerative"
        ]["labels"]

        pca = PCA(
            n_components=2,
            random_state=42
        )

        points = pca.fit_transform(X)

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.scatter(
            points[:, 0],
            points[:, 1],
            c=labels,
            cmap="tab10",
            s=15
        )

        ax.set_title(
            "Agglomerative Clusters"
        )

        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")

        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        plt.tight_layout()

        st.pyplot(fig)


# =====================================================
# 8. DBSCAN
# =====================================================

st.subheader("8. DBSCAN")

if st.button("Run DBSCAN"):

    model = DBSCAN(
        eps=0.7,
        min_samples=10
    )

    labels = model.fit_predict(X)

    clusters = len(
        set(labels)
    ) - (
        1 if -1 in labels else 0
    )

    noise = int(
        (labels == -1).sum()
    )

    mask = labels != -1

    if clusters >= 2:

        sil = silhouette_score(
            X[mask],
            labels[mask]
        )

        db = davies_bouldin_score(
            X[mask],
            labels[mask]
        )

    else:

        sil = np.nan
        db = np.nan

    st.session_state.results[
        "DBSCAN"
    ] = {
        "labels": labels,
        "silhouette": sil,
        "db": db,
        "noise": noise
    }


if "DBSCAN" in st.session_state.results:

    result = st.session_state.results["DBSCAN"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Silhouette Score",
        f"{result['silhouette']:.4f}"
        if not np.isnan(result["silhouette"])
        else "N/A"
    )

    c2.metric(
        "Davies-Bouldin Score",
        f"{result['db']:.4f}"
        if not np.isnan(result["db"])
        else "N/A"
    )

    c3.metric(
        "Noise Points",
        result["noise"]
    )

    st.write(
        "Parameters: eps = 0.7, min_samples = 10"
    )


if st.button("Show DBSCAN Graph"):

    if "DBSCAN" not in st.session_state.results:

        st.warning(
            "Run DBSCAN first."
        )

    else:

        labels = st.session_state.results[
            "DBSCAN"
        ]["labels"]

        pca = PCA(
            n_components=2,
            random_state=42
        )

        points = pca.fit_transform(X)

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.scatter(
            points[:, 0],
            points[:, 1],
            c=labels,
            cmap="tab10",
            s=15
        )

        ax.set_title("DBSCAN Clusters")
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")

        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        plt.tight_layout()

        st.pyplot(fig)


# =====================================================
# 9. HDBSCAN
# =====================================================

st.subheader("9. HDBSCAN")

if st.button("Run HDBSCAN"):

    if hdbscan is None:

        st.error(
            "Install HDBSCAN using: pip install hdbscan"
        )

    else:

        model = hdbscan.HDBSCAN(
            min_cluster_size=20,
            min_samples=5
        )

        labels = model.fit_predict(X)

        clusters = len(
            set(labels)
        ) - (
            1 if -1 in labels else 0
        )

        noise = int(
            (labels == -1).sum()
        )

        mask = labels != -1

        if clusters >= 2:

            sil = silhouette_score(
                X[mask],
                labels[mask]
            )

            db = davies_bouldin_score(
                X[mask],
                labels[mask]
            )

        else:

            sil = np.nan
            db = np.nan

        st.session_state.results[
            "HDBSCAN"
        ] = {
            "labels": labels,
            "silhouette": sil,
            "db": db,
            "noise": noise
        }


if "HDBSCAN" in st.session_state.results:

    result = st.session_state.results[
        "HDBSCAN"
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Silhouette Score",
        f"{result['silhouette']:.4f}"
        if not np.isnan(result["silhouette"])
        else "N/A"
    )

    c2.metric(
        "Davies-Bouldin Score",
        f"{result['db']:.4f}"
        if not np.isnan(result["db"])
        else "N/A"
    )

    c3.metric(
        "Noise Points",
        result["noise"]
    )


if st.button("Show HDBSCAN Graph"):

    if "HDBSCAN" not in st.session_state.results:

        st.warning(
            "Run HDBSCAN first."
        )

    else:

        labels = st.session_state.results[
            "HDBSCAN"
        ]["labels"]

        pca = PCA(
            n_components=2,
            random_state=42
        )

        points = pca.fit_transform(X)

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.scatter(
            points[:, 0],
            points[:, 1],
            c=labels,
            cmap="tab10",
            s=15
        )

        ax.set_title(
            "HDBSCAN Clusters"
        )

        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")

        ax.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        plt.tight_layout()

        st.pyplot(fig)


# =====================================================
# 10. FINAL COMPARISON
# =====================================================

st.subheader("10. Final Model Comparison")

if st.button("Compare Models"):

    rows = []

    for name, result in st.session_state.results.items():

        rows.append([
            name,
            result["silhouette"],
            result["db"],
            result["noise"]
        ])

    if len(rows) == 0:

        st.warning(
            "Run at least one clustering algorithm first."
        )

    else:

        comparison = pd.DataFrame(
            rows,
            columns=[
                "Algorithm",
                "Silhouette Score",
                "Davies-Bouldin Score",
                "Noise Points"
            ]
        )

        st.dataframe(
            comparison.round(4),
            use_container_width=True,
            hide_index=True
        )

        valid = comparison.dropna(
            subset=["Silhouette Score"]
        )

        if len(valid) > 0:

            best = valid.loc[
                valid["Silhouette Score"].idxmax()
            ]

            st.write(
                "Best Model:",
                best["Algorithm"]
            )

            st.write(
                "Best Silhouette Score:",
                round(
                    best["Silhouette Score"],
                    4
                )
            )

            fig, ax = plt.subplots(
                figsize=(7, 4)
            )

            ax.bar(
                comparison["Algorithm"],
                comparison["Silhouette Score"]
            )

            ax.set_title(
                "Silhouette Score Comparison"
            )

            ax.set_ylabel(
                "Silhouette Score"
            )

            ax.grid(
                axis="y",
                linestyle="--",
                alpha=0.4
            )

            plt.xticks(rotation=15)

            plt.tight_layout()

            st.pyplot(fig)