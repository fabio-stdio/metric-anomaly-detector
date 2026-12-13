import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from metric import (
    standardize_features,
    euclidean_distance,
    manhattan_distance,
    mahalanobis_distance,
    cossine_distance
)

def load_data_from_sql(db_path: str, sql_path: str) -> pd.DataFrame:
    """Executa a query SQL no SQLite e retorna um DataFrame."""
    query = Path(sql_path).read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn)

def plot_metric_boundaries(df: pd.DataFrame, output_path: str):
    """Plota as regiões de decisão (bolas métricas) no plano Valor x Distância."""
    # Usamos 2 dimensões principais para visualização clara das fronteiras geométricas
    cols = ["amount", "distance_km"]
    X_raw = df[cols].to_numpy()
    y_true = df["is_anomaly"].to_numpy()

    # Normalização Z-score (para L2, L1, Mahalanobis) e Min-Max (para Cosseno)
    X_norm, mean_z, std_z = standardize_features(X_raw)
    center_z = np.mean(X_norm, axis=0)
    cov_z = np.cov(X_norm, rowvar=False)

    min_val, max_val = X_raw.min(axis=0), X_raw.max(axis=0)
    X_mm = (X_raw - min_val) / (max_val - min_val)
    center_mm = np.mean(X_mm, axis=0)

    # Criando grade (mesh) para desenhar as curvas de nível (fronteiras de corte)
    x_min, x_max = X_raw[:, 0].min() - 20, X_raw[:, 0].max() + 20
    y_min, y_max = max(0, X_raw[:, 1].min() - 2), X_raw[:, 1].max() + 5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    grid_raw = np.c_[xx.ravel(), yy.ravel()]

    grid_norm = (grid_raw - mean_z) / std_z
    grid_mm = (grid_raw - min_val) / (max_val - min_val)

    # Calculando distâncias nos dados e na grade (percentil 97 como corte)
    metrics_config = [
        ("Euclidean Distance (L2 Circle)",
         euclidean_distance(X_norm, center_z),
         euclidean_distance(grid_norm, center_z)),
        ("Manhattan Distance (L1 Diamond)",
         manhattan_distance(X_norm, center_z),
         manhattan_distance(grid_norm, center_z)),
        ("Mahalanobis Distance (Covariance Ellipse)",
         mahalanobis_distance(X_norm, center_z, cov_z),
         mahalanobis_distance(grid_norm, center_z, cov_z)),
        ("Cosine Dissimilarity (Angular Cone)",
         cossine_distance(X_mm, center_mm),
         cossine_distance(grid_mm, center_mm))
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    axes = axes.ravel()

    normal_mask = y_true == 0
    anom_mask = y_true == 1

    for ax, (title, dist_data, dist_grid) in zip(axes, metrics_config):
        cutoff = np.percentile(dist_data, 97.0)
        Z = dist_grid.reshape(xx.shape)

        # Preenchimento suave da região normal vs anômala
        ax.contourf(xx, yy, Z, levels=[0, cutoff, Z.max()], colors=["#e8f4f8", "#fde8e8"], alpha=0.6)
        # Linha exata da fronteira topológica (bola métrica)
        ax.contour(xx, yy, Z, levels=[cutoff], colors=["#d9534f"], linewidths=2, linestyles="--")

        # Pontos de transações normais e anômalas
        ax.scatter(X_raw[normal_mask, 0], X_raw[normal_mask, 1],
                   c="#2b5c8f", alpha=0.35, s=14, label="Normal Transaction")
        ax.scatter(X_raw[anom_mask, 0], X_raw[anom_mask, 1],
                   c="#d9534f", edgecolors="black", linewidth=0.5, s=32, label="Injected Anomaly")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Transaction Amount (BRL)")
        ax.set_ylabel("Distance from Last Purchase (km)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.5)

    plt.suptitle("Topological Comparison of Anomaly Detection Boundaries (97th Percentile Cutoff)",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    print(f"Gráfico salvo com sucesso em: {output_path}")

if __name__ == "__main__":
    df_sql = load_data_from_sql("data/transactions.db", "sql/01_feature_extraction.sql")
    plot_metric_boundaries(df_sql, "assets/metric_boundaries.png")
