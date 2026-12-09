"""Avaliação dos modelos com foco na classe fraude.

Todo modelo passa pelas mesmas funções: as probabilidades previstas viram um
``ModelResult``, e os resultados viram uma tabela comparativa.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np
import pandas as pd
from joblib import Memory
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from fraud_detection.config import (
    CV_FOLDS,
    DEFAULT_THRESHOLD,
    FRAUD_CLASS,
    NORMAL_CLASS,
    RANDOM_STATE,
)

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

# Métricas da comparação entre modelos: em todas, maior é melhor
COMPARISON_METRICS: Final = (
    "recall",
    "precision",
    "f1",
    "average_precision",
    "roc_auc",
)


# Colunas da tabela que compara limiares: o limiar, as métricas e os erros
THRESHOLD_METRICS: Final = ("threshold", "recall", "precision", "f1", "tp", "fn", "fp")


# Relatório de classificação: nomes das classes, das linhas de média e das colunas
REPORT_CLASS_NAMES: Final = {NORMAL_CLASS: "Normal", FRAUD_CLASS: "Fraude"}
REPORT_ROWS: Final = {"macro avg": "Média simples", "weighted avg": "Média ponderada"}
REPORT_COLUMNS: Final = {
    "precision": "Precisão",
    "recall": "Recall",
    "f1-score": "F1",
    "support": "Transações",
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


def cross_validate_proba(
    model: BaseEstimator, X: pd.DataFrame, y: pd.Series
) -> NDArray[np.float64]:
    """Estima a probabilidade de fraude de cada transação por validação cruzada.

    O treino é dividido em ``CV_FOLDS`` partes estratificadas. Cada parte
    recebe as probabilidades de um modelo treinado nas outras, então nenhuma
    transação é avaliada por um modelo que a viu no treino.

    Args:
        model: Modelo ainda não treinado; é copiado em cada fold.
        X: Variáveis do treino.
        y: Classe de cada transação do treino.

    Returns:
        Probabilidade de fraude de cada transação, na ordem de ``X``.
    """
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    proba = cross_val_predict(model, X, y, cv=folds, method="predict_proba")
    fraud_column = list(np.unique(y)).index(FRAUD_CLASS)
    return proba[:, fraud_column]


def cross_validate_proba_cached(
    model: BaseEstimator, X: pd.DataFrame, y: pd.Series, memory: Memory
) -> NDArray[np.float64]:
    """Faz o mesmo que ``cross_validate_proba``, com cache em disco.

    Numa nova execução com o mesmo modelo, os mesmos hiperparâmetros e os
    mesmos dados, as probabilidades são lidas do disco em vez de recalculadas.

    Args:
        model: Modelo ainda não treinado; é copiado em cada fold.
        X: Variáveis do treino.
        y: Classe de cada transação do treino.
        memory: Cache em disco do ``joblib``.

    Returns:
        Probabilidade de fraude de cada transação, na ordem de ``X``.
    """
    return memory.cache(cross_validate_proba)(model, X, y)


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


def results_to_frame(
    results: list[ModelResult], metrics: Sequence[str] = tuple(METRIC_LABELS)
) -> pd.DataFrame:
    """Monta a tabela comparativa, com uma linha por modelo.

    Args:
        results: Resultados dos modelos.
        metrics: Métricas exibidas, nas chaves de ``METRIC_LABELS``; por
            padrão, todas.

    Returns:
        Tabela indexada pelo nome do modelo, com as métricas em português.
    """
    frame = pd.DataFrame(
        [result.metrics for result in results],
        index=pd.Index([result.name for result in results], name="Modelo"),
    )
    return frame[list(metrics)].rename(columns=METRIC_LABELS)


def with_threshold(result: ModelResult, threshold: float) -> ModelResult:
    """Reavalia o mesmo modelo com outro limiar de decisão.

    Args:
        result: Resultado do modelo.
        threshold: Novo limiar a partir do qual a transação é marcada como fraude.

    Returns:
        Resultado com as mesmas probabilidades e as métricas do novo limiar.
    """
    return evaluate(result.name, result.y_true, result.y_proba, threshold)


def select_best(results: list[ModelResult], min_recall: float) -> ModelResult:
    """Escolhe o resultado de maior F1 entre os que atingem o recall mínimo.

    Args:
        results: Resultados dos modelos.
        min_recall: Fração mínima das fraudes que precisa ser encontrada.

    Returns:
        Resultado vencedor.

    Raises:
        ValueError: Se nenhum resultado atinge o recall mínimo.
    """
    allowed = [result for result in results if result.metrics["recall"] >= min_recall]
    if not allowed:
        raise ValueError(f"Nenhum modelo atinge o recall mínimo de {min_recall}")
    return max(allowed, key=lambda result: result.metrics["f1"])


def classification_report_frame(result: ModelResult) -> pd.DataFrame:
    """Monta o relatório de classificação do scikit-learn como tabela.

    Traz precisão, recall e F1 das duas classes, com o limiar do resultado, e
    as médias simples e ponderada entre elas. A acurácia fica de fora: ela já
    aparece na tabela de métricas.

    Args:
        result: Resultado do modelo.

    Returns:
        Tabela com uma linha por classe e por média.
    """
    y_pred = np.where(result.y_proba >= result.threshold, FRAUD_CLASS, NORMAL_CLASS)
    report = classification_report(
        result.y_true,
        y_pred,
        labels=list(REPORT_CLASS_NAMES),
        target_names=list(REPORT_CLASS_NAMES.values()),
        output_dict=True,
        zero_division=0,
    )
    rows = [*REPORT_CLASS_NAMES.values(), *REPORT_ROWS]
    frame = pd.DataFrame([report[row] for row in rows], index=rows)
    frame = frame.rename(index=REPORT_ROWS, columns=REPORT_COLUMNS)
    frame[REPORT_COLUMNS["support"]] = frame[REPORT_COLUMNS["support"]].astype(int)
    return frame
