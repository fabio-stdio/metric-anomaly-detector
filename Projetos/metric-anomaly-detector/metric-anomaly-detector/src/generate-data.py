import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path

def generate_synthetic_transactions(n_normal=4850, n_anomalies=150, seed=42):
    rng = np.random.default_rng(seed)

    # --- 1. COMPORTAMENTO NORMAL (Correlacionado) ---
    # Variáveis: [valor_transacao (R$), distancia_ultima_compra (km), hora_do_dia (0-24)]
    mean_normal = [150.0, 5.0, 14.0]

    # Matriz de covariância: valor e distância têm correlação positiva
    cov_normal = [
        [2500.0,  180.0,   15.0],  # Variância valor = 2500 (desvio ~ R$ 50)
        [ 180.0,   25.0,    2.0],  # Variância distância = 25 (desvio ~ 5 km)
        [  15.0,    2.0,   12.0]   # Variância hora = 12 (concentrado durante o dia)
    ]

    normal_data = rng.multivariate_normal(mean_normal, cov_normal, size=n_normal)

    # Garantindo limites físicos realistas (valores > 5, distância >= 0, hora entre 0 e 23.99)
    normal_data[:, 0] = np.clip(normal_data[:, 0], 5.0, None)
    normal_data[:, 1] = np.clip(normal_data[:, 1], 0.0, None)
    normal_data[:, 2] = np.mod(normal_data[:, 2], 24.0)

    df_normal = pd.DataFrame(normal_data, columns=['amount', 'distance_km', 'hour'])
    df_normal['is_anomaly'] = 0

    # --- 2. COMPORTAMENTO ANÔMALO (Outliers e quebra de correlação) ---
    # Tipo A: Valor alto sem deslocamento (ex: fraude online / clonagem)
    anom_a = np.column_stack([
        rng.normal(420.0, 60.0, size=n_anomalies // 2),
        rng.uniform(0.0, 3.0, size=n_anomalies // 2),
        rng.uniform(1.0, 5.0, size=n_anomalies // 2)  # Madrugada
    ])

    # Tipo B: Deslocamento absurdo com valor moderado
    anom_b = np.column_stack([
        rng.normal(220.0, 40.0, size=n_anomalies - (n_anomalies // 2)),
        rng.normal(35.0, 8.0, size=n_anomalies - (n_anomalies // 2)),
        rng.uniform(0.0, 23.9, size=n_anomalies - (n_anomalies // 2))
    ])

    anom_data = np.vstack([anom_a, anom_b])
    df_anom = pd.DataFrame(anom_data, columns=['amount', 'distance_km', 'hour'])
    df_anom['is_anomaly'] = 1

    # --- 3. CONSOLIDANDO E EMBARALHANDO ---
    df = pd.concat([df_normal, df_anom], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    df['transaction_id'] = [f"TX_{i:05d}" for i in range(1, len(df) + 1)]
    df['user_id'] = rng.integers(1001, 1051, size=len(df))  # 50 clientes simulados

    # Reordenando colunas
    cols = ['transaction_id', 'user_id', 'amount', 'distance_km', 'hour', 'is_anomaly']
    return df[cols]

if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    df = generate_synthetic_transactions()

    # Salva em CSV
    csv_path = Path("data/transactions.csv")
    df.to_csv(csv_path, index=False)

    # Salva em SQLite para permitir consultas SQL reais
    db_path = Path("data/transactions.db")
    with sqlite3.connect(db_path) as conn:
        df.to_sql("transactions", conn, if_exists="replace", index=False)

    print(f"Dataset gerado com sucesso: {len(df)} transações ({df['is_anomaly'].sum()} anomalias).")
    print(f"Arquivos salvos em: {csv_path} e {db_path}")
