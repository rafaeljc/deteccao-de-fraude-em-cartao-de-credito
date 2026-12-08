"""Métricas de avaliação com foco na classe fraude."""

import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from fraud_detection.config import FRAUD_CLASS


def compute_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> pd.Series:
    """Calcula a acurácia geral e a precisão, o recall e o F1 da classe fraude.

    Quando o modelo não aponta nenhuma fraude, a precisão e o F1 valem zero em
    vez de gerar um aviso de divisão por zero.

    Args:
        y_true: Classes reais.
        y_pred: Classes previstas pelo modelo.

    Returns:
        Série com as métricas, cada uma entre 0 e 1.
    """
    return pd.Series(
        {
            "Acurácia": accuracy_score(y_true, y_pred),
            "Precisão": precision_score(
                y_true, y_pred, pos_label=FRAUD_CLASS, zero_division=0
            ),
            "Recall": recall_score(
                y_true, y_pred, pos_label=FRAUD_CLASS, zero_division=0
            ),
            "F1": f1_score(y_true, y_pred, pos_label=FRAUD_CLASS, zero_division=0),
        },
        name="Valor",
    )
