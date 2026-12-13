-- ============================================================================
-- 01_feature_extraction.sql
-- Extração e engenharia de atributos comportamentais por cliente (SQLite)
-- ============================================================================

WITH user_stats AS (
    -- 1. Calcula o perfil histórico médio e volume de transações de cada cliente
    SELECT
        user_id,
        COUNT(transaction_id) AS total_tx_count,
        ROUND(AVG(amount), 2) AS avg_user_amount,
        ROUND(AVG(distance_km), 2) AS avg_user_distance
    FROM transactions
    GROUP BY user_id
    HAVING COUNT(transaction_id) >= 5  -- Filtra usuários com histórico mínimo relevante
),

enriched_transactions AS (
    -- 2. Combina cada transação com o histórico do cliente usando Window Functions
    SELECT
        t.transaction_id,
        t.user_id,
        t.amount,
        t.distance_km,
        t.hour,
        t.is_anomaly,
        u.total_tx_count,
        u.avg_user_amount,
        -- Desvio absoluto em relação à média do próprio cliente
        ROUND(t.amount - AVG(t.amount) OVER (PARTITION BY t.user_id), 2) AS amount_diff_from_user_avg,
        -- Razão entre o valor atual e a média histórica do cliente
        ROUND(t.amount / NULLIF(AVG(t.amount) OVER (PARTITION BY t.user_id), 0), 2) AS amount_to_avg_ratio,
        -- Flag de horário atípico (madrugada: 00h às 05h)
        CASE
            WHEN t.hour >= 0.0 AND t.hour < 5.0 THEN 1
            ELSE 0
        END AS is_late_night
    FROM transactions t
    INNER JOIN user_stats u
        ON t.user_id = u.user_id
)

-- 3. Seleção final ordenada para consumo pelo pipeline analítico em Python
SELECT
    transaction_id,
    user_id,
    amount,
    distance_km,
    hour,
    amount_diff_from_user_avg,
    amount_to_avg_ratio,
    is_late_night,
    is_anomaly
FROM enriched_transactions
ORDER BY transaction_id ASC;
