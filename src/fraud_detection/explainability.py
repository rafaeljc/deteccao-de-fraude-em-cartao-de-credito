"""Explicação do modelo com SHAP: o que pesou em cada decisão."""

import numpy as np
import pandas as pd
import shap
from joblib import Memory
from xgboost import XGBClassifier

from fraud_detection.config import FRAUD_CLASS
from fraud_detection.evaluation import ModelResult


def compute_shap_values(model: XGBClassifier, X: pd.DataFrame) -> shap.Explanation:
    """Calcula a contribuição de cada variável em cada decisão do modelo.

    O ``TreeExplainer`` calcula os valores de forma exata para modelos de
    árvores. Os valores estão na escala de log-odds, a saída bruta do XGBoost:
    somados ao valor base, dão o log-odds de fraude da transação.

    Args:
        model: XGBoost treinado.
        X: Transações a explicar.

    Returns:
        Explicação com um valor SHAP por transação e por variável.
    """
    return shap.TreeExplainer(model)(X)


def compute_shap_values_cached(
    model: XGBClassifier, X: pd.DataFrame, memory: Memory
) -> shap.Explanation:
    """Igual a ``compute_shap_values``, mas guarda o resultado no cache em disco.

    Args:
        model: XGBoost treinado.
        X: Transações a explicar.
        memory: Cache do joblib.

    Returns:
        Explicação com um valor SHAP por transação e por variável.
    """
    return memory.cache(compute_shap_values)(model, X)


def pick_detected_fraud(result: ModelResult) -> int:
    """Escolhe a primeira fraude detectada, na ordem das transações avaliadas.

    Args:
        result: Resultado do modelo no conjunto explicado.

    Returns:
        Posição da transação no conjunto.
    """
    detected = (result.y_true == FRAUD_CLASS) & (result.y_proba >= result.threshold)
    return int(np.flatnonzero(np.asarray(detected))[0])


def probability_to_log_odds(probability: float) -> float:
    """Converte uma probabilidade para a escala de log-odds dos valores SHAP.

    Args:
        probability: Valor entre 0 e 1, exclusivo.

    Returns:
        Log-odds correspondente.
    """
    return float(np.log(probability / (1 - probability)))
