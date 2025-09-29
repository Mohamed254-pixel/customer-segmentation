# Customer Segmentation — K-Means on Mall Customers

Clusters customers using **Age**, **Annual Income (k$)**, and **Spending Score (1–100)**.  
Saves optimal-k diagnostics (Elbow + Silhouette), labeled data, segment profiles, and charts.

---

## Results (Plain English)

- **Best k** is chosen by **silhouette score** (saved to `silhouette_scores.csv`).  
- **Segment profiles** show avg Age, Income, Spending Score, and **Count** per cluster.  
- Scatter plots reveal **income vs. spending** by cluster to guide targeting.

📂 **Outputs**
- `outputs/tables/elbow_wcss.csv` — inertia (WCSS) for k=1..10  
- `outputs/tables/silhouette_scores.csv` — silhouette for k=2..9  
- `outputs/tables/customer_segments.csv` — original rows + `Cluster`  
- `outputs/tables/segment_profile.csv` — per-cluster means + size  
- `outputs/figures/elbow_curve.png` — elbow method  
- `outputs/figures/customer_clusters.png` — colored clusters (income vs. spending)  
- `outputs/figures/segment_<k>.png` — one plot per segment

---

## Tech Stack

- **Python**: pandas, matplotlib, scikit-learn  
- **Pathlib** for folders, CSV in/out

---

## Repo Structure
customer-segmentation/
├─ data/
│ └─ Mall_Customers.csv
├─ outputs/
│ ├─ tables/
│ │ ├─ elbow_wcss.csv
│ │ ├─ silhouette_scores.csv
│ │ ├─ customer_segments.csv
│ │ └─ segment_profile.csv
│ └─ figures/
│ ├─ elbow_curve.png
│ ├─ customer_clusters.png
│ └─ segment_0.png … segment_N.png
├─ src/
│ └─ main.py
├─ requirements.txt
└─ README.md


---

## Quick Start

```bash
# 1) Clone
git clone https://github.com/Mohamed254-pixel/customer-segmentation.git
cd customer-segmentation
# 2) Install deps
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# 3) Run
python src/main.py
Input: data/Mall_Customers.csv
Outputs: CSVs in outputs/tables/, charts in outputs/figures/

How It Works (matches code)
Load Mall_Customers.csv → select Age, Annual Income (k$), Spending Score (1-100).
Scale features with StandardScaler.
Elbow: loop k=1..10, store WCSS → elbow_wcss.csv + elbow_curve.png.
Silhouette: loop k=2..9, store silhouette → silhouette_scores.csv.
Choose k = argmax(silhouette).
Fit KMeans(k) → assign Cluster to each customer → save customer_segments.csv.
Profile clusters (means + count) → segment_profile.csv.
Plot overall colored scatter + one PNG per segment.

Business Use
Identify high-value or promo-sensitive segments.
Tailor offers by income/spending behavior.
Size each group to plan budget and reach.

Notes / Tips

scikit-learn may warn about default n_init; you can set:
KMeans(n_clusters=k, random_state=42, n_init=10)
If your CSV has different column names, update the three feature columns in main.py.

FAQ
Can I use my own data? Yes — replace data/Mall_Customers.csv.
Do I need SQL? No. All processing is in pandas/scikit-learn.
How many clusters do I get? Automatically chosen via silhouette (k=2..9).
License? MIT recommended.
