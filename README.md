# Customer Segmentation Project  

This project applies **K-Means clustering** on mall customer data to segment shoppers by behavior.  
It demonstrates the use of **unsupervised machine learning** and provides business insights for retail strategy.  

---

## 📂 Project Structure
customer-segmentation/
│── data/ # Input dataset (Mall_Customers.csv)
│── outputs/
│ ├── tables/ # Cluster outputs (e.g., customer_segments.csv, elbow_wcss.csv, segment_profile.csv)
│ └── figures/ # Plots (e.g., customer_clusters.png, elbow_curve.png, etc.)
│── src/
│ ├── customer_segmentation.py
│── requirements.txt
│── README.md
│── .gitignore


## 🚀 Features
- Cleaned and scaled customer data  
- Applied **K-Means clustering**  
- Found the best number of clusters (Elbow + Silhouette)  
- Saved tables with cluster info  
- Saved plots of clusters and elbow curve

- Install everything with:
bash
pip install -r requirements.txt

Run the project with:
python src/customer_segmentation.py


📊 Outputs
Tables: customer segments, WCSS values, silhouette scores, segment profiles
Figures: elbow curve, customer cluster scatter plots

📌 Business Insights
From the clustering, we can see different types of shoppers:
High income, high spending → premium customers who respond well to luxury offers.
High income, low spending → potential customers to target with promotions.
Low income, high spending → deal-driven shoppers who may like discounts.
Low income, low spending → budget-conscious customers with limited spend.
👉 These insights help businesses design better marketing campaigns and improve customer retention.
