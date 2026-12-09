"""Construção dos modelos de classificação."""

from typing import Final, Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

from fraud_detection.config import RANDOM_STATE

# Com 32 variáveis e mais de 200 mil transações, o padrão de 100 iterações
# pode não bastar para o otimizador convergir
LOGISTIC_MAX_ITER: Final = 1000


def build_logistic_regression(
    class_weight: Literal["balanced"] | None = None,
) -> LogisticRegression:
    """Cria a regressão logística usada como baseline.

    Args:
        class_weight: ``"balanced"`` dá a cada classe um peso inversamente
            proporcional à sua frequência no treino; ``None`` trata todas as
            transações com o mesmo peso.

    Returns:
        Modelo ainda não treinado.
    """
    return LogisticRegression(
        class_weight=class_weight,
        max_iter=LOGISTIC_MAX_ITER,
        random_state=RANDOM_STATE,
    )


def compute_balanced_weights(y: pd.Series) -> pd.Series:
    """Calcula o peso de cada classe na opção ``class_weight="balanced"``.

    O peso de uma classe é o total de transações dividido por duas vezes a
    quantidade de transações daquela classe.

    Args:
        y: Classe de cada transação do treino.

    Returns:
        Série indexada pela classe, com o peso de cada uma.
    """
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return pd.Series(weights, index=pd.Index(classes, name=y.name), name="Peso")
