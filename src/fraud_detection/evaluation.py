"""Avaliação dos modelos com foco na classe fraude.

Todo modelo passa pelas mesmas funções: as probabilidades previstas viram um
``ModelResult``, e os resultados viram uma tabela comparativa.
"""

from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraud_detection.config import DEFAULT_THRESHOLD, FRAUD_CLASS, NORMAL_CLASS

# Nomes das métricas na tabela comparativa, na ordem das colunas
METRIC_LABELS: Final = {
    "threshold": "Limiar",
    "recall": "Recall",
    "precision": "Precisão",
    "f1": "F1",
    "average_precision": "Precisão média",
    "roc_auc": "ROC-AUC",
    "accuracy": "Acurácia",
    "tp": "VP",
    "fn": "FN",
    "fp": "FP",
    "tn": "VN",
}


class ProbabilisticClassifier(Protocol):
    """Qualquer classificador do scikit-learn que estima probabilidades."""

    classes_: NDArray

    def predict_proba(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Devolve a probabilidade de cada classe para cada transação."""
        ...


@dataclass(frozen=True)
class ModelResult:
    """Resultado de um modelo num conjunto de dados.

    Attributes:
        name: Nome do modelo, o mesmo usado nas cores dos gráficos.
        y_true: Classes reais.
        y_proba: Probabilidade prevista de fraude para cada transação.
        threshold: Limiar a partir do qual a transação é marcada como fraude.
        metrics: Métricas calculadas com esse limiar.
    """

    name: str
    y_true: NDArray[np.int64]
    y_proba: NDArray[np.float64]
    threshold: float
    metrics: dict[str, float]


def predict_fraud_proba(
    model: ProbabilisticClassifier, X: pd.DataFrame
) -> NDArray[np.float64]:
    """Devolve a probabilidade de fraude prevista para cada transação.

    Args:
        model: Classificador já treinado.
        X: Variáveis das transações.

    Returns:
        Probabilidade da classe fraude, entre 0 e 1.
    """
    fraud_column = list(model.classes_).index(FRAUD_CLASS)
    return model.predict_proba(X)[:, fraud_column]


def compute_metrics(
    y_true: ArrayLike, y_proba: ArrayLike, threshold: float = DEFAULT_THRESHOLD
) -> dict[str, float]:
    """Calcula as métricas da classe fraude para um limiar de decisão.

    Recall, precisão, F1, acurácia e a matriz de confusão dependem do limiar.
    ROC-AUC e precisão média usam as probabilidades e valem para todos os
    limiares. Quando o modelo não aponta nenhuma fraude, a precisão e o F1
    valem zero em vez de gerar um aviso de divisão por zero.

    Args:
        y_true: Classes reais.
        y_proba: Probabilidade prevista de fraude.
        threshold: Limiar a partir do qual a transação é marcada como fraude.

    Returns:
        Dicionário com as métricas, nas chaves de ``METRIC_LABELS``.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = np.where(y_proba >= threshold, FRAUD_CLASS, NORMAL_CLASS)
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[NORMAL_CLASS, FRAUD_CLASS]
    ).ravel()
    return {
        "threshold": threshold,
        "recall": recall_score(y_true, y_pred, pos_label=FRAUD_CLASS, zero_division=0),
        "precision": precision_score(
            y_true, y_pred, pos_label=FRAUD_CLASS, zero_division=0
        ),
        "f1": f1_score(y_true, y_pred, pos_label=FRAUD_CLASS, zero_division=0),
        "average_precision": average_precision_score(
            y_true, y_proba, pos_label=FRAUD_CLASS
        ),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "tp": int(tp),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
    }


def evaluate(
    name: str,
    y_true: ArrayLike,
    y_proba: ArrayLike,
    threshold: float = DEFAULT_THRESHOLD,
) -> ModelResult:
    """Reúne as probabilidades e as métricas de um modelo num ``ModelResult``.

    Args:
        name: Nome do modelo.
        y_true: Classes reais.
        y_proba: Probabilidade prevista de fraude.
        threshold: Limiar a partir do qual a transação é marcada como fraude.

    Returns:
        Resultado pronto para a tabela comparativa e os gráficos.
    """
    return ModelResult(
        name=name,
        y_true=np.asarray(y_true),
        y_proba=np.asarray(y_proba, dtype=np.float64),
        threshold=threshold,
        metrics=compute_metrics(y_true, y_proba, threshold),
    )


def results_to_frame(results: list[ModelResult]) -> pd.DataFrame:
    """Monta a tabela comparativa, com uma linha por modelo.

    Args:
        results: Resultados dos modelos.

    Returns:
        Tabela indexada pelo nome do modelo, com as métricas em português.
    """
    frame = pd.DataFrame(
        [result.metrics for result in results],
        index=pd.Index([result.name for result in results], name="Modelo"),
    )
    return frame[list(METRIC_LABELS)].rename(columns=METRIC_LABELS)
