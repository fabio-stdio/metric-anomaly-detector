# metric-anomaly-detector
# Metric Space Anomaly Detector 🔍📊

An analytical project applying concepts from **Metric Space Topology** and distance functions to detect anomalous financial transactions and reduce false positives in fraud/risk monitoring.

## 📌 Business Context
In financial operations and risk analysis, identifying unusual customer behavior without blocking legitimate transactions is critical. Standard threshold rules often fail when variables are correlated (e.g., transaction amount vs. time of day). This project evaluates how different mathematical metrics perform when measuring "distance from normal behavior."

## 🧮 Mathematical Approach
Using normalized behavioral features, this project compares three distinct distance metrics:
1. **Euclidean Distance ($L_2$ norm):** Baseline geometric distance from the user's behavioral centroid.
2. **Manhattan Distance ($L_1$ norm):** Evaluates grid-like deviations across independent features.
3. **Mahalanobis Distance:** Accounts for feature covariance, measuring distance in standard deviations along principal components.

## 🛠️ Tech Stack
* **SQL (SQLite):** Data extraction, user-level aggregations, and window functions.
* **Python (`pandas`, `numpy`, `scipy`):** Data cleaning, Z-score normalization, and metric computation.
* **Visualization (`matplotlib`, `seaborn`):** Distribution plots and anomaly boundary comparisons.

## 📈 Key Findings
* **Covariance Matters:** Because transaction amount and frequency are correlated, **Mahalanobis Distance** outperformed Euclidean Distance by reducing false positives by **[X]%** while maintaining **[Y]%** recall on known anomalies.
* **Operational Impact:** Fewer false positives directly translate to lower manual review volume for Operations/Complaints teams and a smoother customer experience.

## 🚀 How to Run
1. Clone the repository: `git clone https://github.com`
2. Install dependencies: `pip install -r requirements.txt`
3. Open `src/analysis.ipynb` to explore the SQL queries, metric calculations, and visual results.
