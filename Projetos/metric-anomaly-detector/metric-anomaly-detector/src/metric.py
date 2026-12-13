import numpy as np
import pandas as pd

def standardize_features(X: np.ndarray):
    """Normaliza as variáveis (Z-score) para que R$, km e horas tenham o mesmo peso."""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    return (X - mean) / std, mean, std

def euclidean_distance(X: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Métrica L2: d(x, c) = sqrt(sum((x_i - c_i)^2))"""
    return np.sqrt(np.sum((X - center) ** 2, axis=1))

def manhattan_distance(X: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Métrica L1: d(x, c) = sum(|x_i - c_i|)"""
    return np.sum(np.abs(X - center), axis=1)

def cossine_distance(X: np.darray, reference_vector: np.darray) -> np.darray:
    """ Dissimilaridade do Cosseno: d_cos(x, r) = 1 - (x . r) / (||x|| * ||r||)
    Nota topológica: Mede o desvio angular (proporção entre features), ignorando magnitude pura.
    Requer vetor de referência não-nulo (ex: média em escala Min-Max [0, 1]). """
    dot_product = np.dot(X, reference_vector)
    norm_X = np.linalg.norm(X, axis=1)
    norm_ref = np.linalg.norm(reference_vector)

    # Evita divisão por zero caso algum vetor seja nulo
    denom = np.maximum(norm_X * norm_ref, 1e-12)
    cosine_sim = np.clip(dot_product / denom, -1.0, 1.0)
    return 1.0 - cosine_sim


def mahalanobis_distance(X: np.ndarray, center: np.ndarray, cov_matrix: np.ndarray) -> np.ndarray:
    """
    Métrica de Mahalanobis: d_M(x, c) = sqrt((x - c)^T * Sigma^-1 * (x - c))
    Leva em conta a covariância e a escala entre as dimensões do espaço.
    """
    diff = X - center
    inv_cov = np.linalg.inv(cov_matrix)
    # Produto matricial vetorizado para todas as linhas
    left_term = np.dot(diff, inv_cov)
    mahal_sq = np.sum(left_term * diff, axis=1)
    return np.sqrt(np.maximum(mahal_sq, 0.0))

def evaluate_metrics(df: pd.DataFrame, feature_cols: list, threshold_percentile=97.0):
    """Calcula as distâncias e compara Precision e Recall de cada métrica."""
    X_raw = df[feature_cols].to_numpy()
    X_norm, _, _ = standardize_features(X_raw)

    center = np.mean(X_norm, axis=0)
    cov_matrix = np.cov(X_norm, rowvar=False)

    distances = {
        "Euclidean (L2)": euclidean_distance(X_norm, center),
        "Manhattan (L1)": manhattan_distance(X_norm, center),
        "Mahalanobis": mahalanobis_distance(X_norm, center, cov_matrix)
    }
    X_minmax = (X_raw - X_raw.min(axis=0)) / (X_raw.max(axis=0) - X_raw.min(axis=0))
    ref_minmax = np.mean(X_minmax, axis=0)
    distances["Cossine Dissimilarity"] = cossine_distance(X_minmax, ref_minmax)


    y_true = df['is_anomaly'].to_numpy()
    results = []

    for name, dists in distances.items():
        cutoff = np.percentile(dists, threshold_percentile)
        y_pred = (dists >= cutoff).astype(int)

        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        results.append({
            "Metric": name,
            "True Positives": tp,
            "False Positives": fp,
            "Precision (%)": round(precision * 100, 2),
            "Recall (%)": round(recall * 100, 2)
        })

    return pd.DataFrame(results)

if __name__ == "__main__":
    df = pd.read_csv("data/transactions.csv")
    features = ["amount", "distance_km", "hour"]
    summary = evaluate_metrics(df, features, threshold_percentile=97.0)
    print("\n--- Comparação de Desempenho por Métrica ---")
    print(summary.to_string(index=False))
