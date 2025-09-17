
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_T = ROOT / "outputs" / "tables"
OUT_F = ROOT / "outputs" / "figures"
OUT_T.mkdir(parents=True, exist_ok=True)
OUT_F.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(DATA / "Mall_Customers.csv")


X = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


wcss = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_scaled)
    wcss.append(km.inertia_)
pd.DataFrame({"Clusters": range(1, 11), "WCSS": wcss}).to_csv(OUT_T / "elbow_wcss.csv", index=False)

plt.figure(figsize=(8, 6))
plt.plot(range(1, 11), wcss, marker="o")
plt.xlabel("Number of clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.savefig(OUT_F / "elbow_curve.png", bbox_inches="tight")
plt.close()


sil_rows = []
for k in range(2, 10):
    km = KMeans(n_clusters=k, random_state=42).fit(X_scaled)
    sil = silhouette_score(X_scaled, km.labels_)
    sil_rows.append((k, sil))
sil_df = pd.DataFrame(sil_rows, columns=["k", "silhouette"])
sil_df.to_csv(OUT_T / "silhouette_scores.csv", index=False)


k_best = int(sil_df.loc[sil_df["silhouette"].idxmax(), "k"]) if not sil_df.empty else 5


kmeans = KMeans(n_clusters=k_best, random_state=42).fit(X_scaled)
df["Cluster"] = kmeans.labels_


df.to_csv(OUT_T / "customer_segments.csv", index=False)


profile = (
    df.groupby("Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]
    .mean()
    .round(1)
)
counts = df["Cluster"].value_counts().sort_index()
profile = profile.assign(Count=counts.values)
profile.to_csv(OUT_T / "segment_profile.csv")



plt.figure(figsize=(8, 6))
plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="viridis",
)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title(f"Customer Segments (k={k_best})")
plt.savefig(OUT_F / "customer_clusters.png", bbox_inches="tight")
plt.close()


for c in sorted(df["Cluster"].unique()):
    sub = df[df["Cluster"] == c]
    plt.figure(figsize=(6, 5))
    plt.scatter(sub["Annual Income (k$)"], sub["Spending Score (1-100)"])
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")
    plt.title(f"Customer Segment {c}")
    plt.savefig(OUT_F / f"segment_{c}.png", bbox_inches="tight")
    plt.close()

print(f"Done. Saved tables to {OUT_T} and figures to {OUT_F}. Best k = {k_best}.")
