"""Busca de hiperparâmetros com validação cruzada, escolhendo pelo recall.

O modelo é avaliado já com o limiar de decisão em que será usado, e a
combinação vencedora segue a regra do projeto: entre as que atingem o recall
mínimo, a de maior F1.
"""

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any, Final

import numpy as np
import pandas as pd
from joblib import Memory
from sklearn.base import BaseEstimator
from sklearn.model_selection import (
    FixedThresholdClassifier,
    GridSearchCV,
    StratifiedKFold,
)

from fraud_detection.config import CV_FOLDS, FRAUD_CLASS, RANDOM_STATE
from fraud_detection.evaluation import METRIC_LABELS

# Métricas calculadas em cada combinação, nas chaves de ``METRIC_LABELS``
SEARCH_METRICS: Final = ("recall", "precision", "f1", "average_precision")

# Prefixo dos hiperparâmetros do modelo dentro do ``FixedThresholdClassifier``
ESTIMATOR_PREFIX: Final = "estimator__"

# Nomes dos hiperparâmetros nas tabelas e nos gráficos
PARAM_LABELS: Final = {
    "max_depth": "Profundidade",
    "learning_rate": "Taxa de aprendizado",
    "n_estimators": "Árvores",
}

RECALL_STD_COLUMN: Final = "Desvio do recall"


def select_by_min_recall(cv_results: Mapping[str, Any], min_recall: float) -> int:
    """Escolhe a combinação de maior F1 entre as que atingem o recall mínimo.

    Usa as médias entre os folds. Se nenhuma combinação atinge o mínimo,
    escolhe a de maior recall.

    Args:
        cv_results: Resultados do ``GridSearchCV``, no formato de ``cv_results_``.
        min_recall: Fração mínima das fraudes que precisa ser encontrada.

    Returns:
        Posição da combinação escolhida em ``cv_results``.
    """
    recall = np.asarray(cv_results["mean_test_recall"])
    f1 = np.asarray(cv_results["mean_test_f1"])
    allowed = recall >= min_recall
    if not allowed.any():
        return int(np.argmax(recall))
    return int(np.argmax(np.where(allowed, f1, -np.inf)))


def run_grid_search(
    model: BaseEstimator,
    param_grid: Mapping[str, Sequence[Any]],
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
    min_recall: float,
) -> GridSearchCV:
    """Testa as combinações de hiperparâmetros com validação cruzada estratificada.

    O modelo é envolvido num ``FixedThresholdClassifier``, então recall,
    precisão e F1 de cada combinação são medidos com ``threshold``, o limiar
    em que o modelo será usado. A precisão média não depende do limiar.

    Args:
        model: Modelo ainda não treinado.
        param_grid: Valores de cada hiperparâmetro do modelo, sem prefixo.
        X: Variáveis do treino.
        y: Classe de cada transação do treino.
        threshold: Limiar de decisão usado nas métricas.
        min_recall: Recall mínimo da regra de escolha.

    Returns:
        Busca já executada; ``best_estimator_`` é o modelo vencedor treinado
        em todo o treino, com o limiar fixado.
    """
    search = GridSearchCV(
        FixedThresholdClassifier(
            model,
            threshold=threshold,
            pos_label=FRAUD_CLASS,
            response_method="predict_proba",
        ),
        {
            f"{ESTIMATOR_PREFIX}{name}": list(values)
            for name, values in param_grid.items()
        },
        scoring=list(SEARCH_METRICS),
        refit=partial(select_by_min_recall, min_recall=min_recall),
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
    )
    return search.fit(X, y)


def run_grid_search_cached(
    model: BaseEstimator,
    param_grid: Mapping[str, Sequence[Any]],
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float,
    min_recall: float,
    memory: Memory,
) -> GridSearchCV:
    """Faz o mesmo que ``run_grid_search``, com cache em disco.

    Numa nova execução com o mesmo modelo, a mesma grade, os mesmos dados,
    o mesmo limiar e o mesmo recall mínimo, a busca é lida do disco.

    Args:
        model: Modelo ainda não treinado.
        param_grid: Valores de cada hiperparâmetro do modelo, sem prefixo.
        X: Variáveis do treino.
        y: Classe de cada transação do treino.
        threshold: Limiar de decisão usado nas métricas.
        min_recall: Recall mínimo da regra de escolha.
        memory: Cache em disco do ``joblib``.

    Returns:
        Busca já executada.
    """
    return memory.cache(run_grid_search)(model, param_grid, X, y, threshold, min_recall)


def summarize_search(search: GridSearchCV, min_recall: float) -> pd.DataFrame:
    """Monta a tabela das combinações, na ordem da regra de escolha.

    Primeiro vêm as combinações que atingem o recall mínimo, da maior para a
    menor F1; depois, as demais, do maior para o menor recall. A primeira
    linha é a combinação escolhida.

    Args:
        search: Busca já executada por ``run_grid_search``.
        min_recall: Recall mínimo da regra de escolha.

    Returns:
        Tabela com os hiperparâmetros, a média de cada métrica entre os
        folds e o desvio do recall.
    """
    results = search.cv_results_
    frame = pd.DataFrame(
        {
            label: results[f"param_{ESTIMATOR_PREFIX}{name}"]
            for name, label in PARAM_LABELS.items()
        }
    )
    for metric in SEARCH_METRICS:
        frame[METRIC_LABELS[metric]] = results[f"mean_test_{metric}"]
    frame[RECALL_STD_COLUMN] = results["std_test_recall"]

    recall = frame[METRIC_LABELS["recall"]]
    allowed = recall >= min_recall
    order = np.lexsort(
        (
            -recall.to_numpy(),
            -frame[METRIC_LABELS["f1"]].where(allowed, -1).to_numpy(),
            ~allowed.to_numpy(),
        )
    )
    return frame.iloc[order].reset_index(drop=True)
