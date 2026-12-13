# Metric Space Anomaly Detector 🔍📊

![Metric Boundaries](assets/metric_boundaries.png)

An analytical project applying concepts from **Metric Space Topology** and distance functions to detect anomalous financial transactions and reduce false positives in risk and fraud monitoring.

## 📌 Business Context
In financial operations and risk analysis, identifying unusual customer behavior without blocking legitimate transactions is critical. Standard static threshold rules often fail when behavioral variables are correlated (e.g., transaction amount vs. geographic distance from the previous purchase). This project evaluates how different mathematical distance functions perform when measuring deviation from normal user behavior.

## 🧮 Mathematical & Topological Approach
Using normalized behavioral features ($Z$-score and Min-Max scaling), this project compares four distinct distance/dissimilarity measures in $\mathbb{R}^n$:

1. **Euclidean Distance ($L_2$ Norm):** Defines spherical open balls $B(c, r)$ around the user's behavioral centroid. Sensitive to overall magnitude across all dimensions.
2. **Manhattan Distance ($L_1$ Norm):** Defines diamond-shaped regions, offering higher robustness against isolated single-feature spikes.
3. **Mahalanobis Distance:** Accounts for feature covariance ($\Sigma^{-1}$), defining elliptical boundaries aligned with the natural correlation of the data.
4. **Cosine Dissimilarity ($1 - \cos\theta$):** Measures angular deviation (feature proportions) rather than raw magnitude. *(Topological note: Strictly a semimetric/dissimilarity measure rather than a true metric, as it violates the identity of indiscernibles for collinear vectors of different magnitudes).*

## 🛠️ Tech Stack & Architecture
* **SQL (`SQLite`):** Behavioral feature engineering using CTEs, aggregations (`GROUP BY`), and Window Functions (`AVG() OVER PARTITION BY`) in `sql/01_feature_extraction.sql`.
* **Python (`numpy`, `pandas`):** Synthetic correlated dataset generation (`src/generate_data.py`) and vectorized metric implementations (`src/metrics.py`).
* **Visualization (`matplotlib`):** Contour plotting of topological decision boundaries (`src/visualize.py`).

## 📈 Key Findings (97th Percentile Cutoff)
* **Covariance Matters:** Because transaction amount and travel distance are positively correlated in normal behavior, **Mahalanobis Distance** captured correlation-breaking anomalies much more effectively than Euclidean or Manhattan distances, achieving **[X]% Precision** and **[Y]% Recall**.
* **Scale vs. Orientation Trade-off:** **Cosine Dissimilarity** successfully flagged proportional anomalies (e.g., high spend at zero distance late at night) but remained invariant to pure magnitude scaling, highlighting why combining magnitude-aware and angle-aware metrics is valuable in production pipelines.

## 🚀 How to Run
```bash
# 1. Clone the repository
git clone https://github.com
cd metric-anomaly-detector

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic data, evaluate metrics, and plot boundaries
python src/generate_data.py
python src/metrics.py
python src/visualize.py
