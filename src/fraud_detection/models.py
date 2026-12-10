"""Construção dos modelos de classificação."""

from typing import Final, Literal

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as make_resampling_pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud_detection.config import FRAUD_CLASS, NORMAL_CLASS, RANDOM_STATE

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


def build_baseline() -> DummyClassifier:
    """Cria o modelo de referência, que responde "normal" para toda transação.

    Returns:
        Modelo ainda não treinado.
    """
    return DummyClassifier(strategy="most_frequent")


def build_scaled_logistic_regression(
    class_weight: Literal["balanced"] | None = None,
) -> Pipeline:
    """Junta a padronização e a regressão logística num ``Pipeline``.

    Na validação cruzada, a média e o desvio da padronização são recalculados
    em cada fold, só com as transações de treino daquele fold.

    Args:
        class_weight: Mesmo significado de ``build_logistic_regression``.

    Returns:
        Pipeline ainda não treinado.
    """
    return make_pipeline(StandardScaler(), build_logistic_regression(class_weight))


def build_candidates(scale_pos_weight: float) -> dict[str, BaseEstimator]:
    """Reúne os modelos comparados na validação cruzada, ainda não treinados.

    Args:
        scale_pos_weight: Peso da fraude no XGBoost.

    Returns:
        Modelos indexados pelo nome usado nas tabelas e nos gráficos.
    """
    return {
        "Sempre normal": build_baseline(),
        "Regressão Logística": build_scaled_logistic_regression(),
        "Regressão Logística balanceada": build_scaled_logistic_regression(
            class_weight="balanced"
        ),
        "Random Forest": build_random_forest(),
        "XGBoost": build_xgboost(scale_pos_weight),
    }


def build_random_forest() -> RandomForestClassifier:
    """Cria o Random Forest com peso maior na classe fraude.

    Os demais hiperparâmetros, como o número de árvores e a profundidade,
    ficam no padrão do scikit-learn.

    Returns:
        Modelo ainda não treinado, que usa todos os núcleos da máquina.
    """
    return RandomForestClassifier(
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def compute_scale_pos_weight(y: pd.Series) -> float:
    """Calcula o peso da fraude para o ``scale_pos_weight`` do XGBoost.

    O peso é a quantidade de transações normais dividida pela de fraudes,
    e as transações normais mantêm peso 1.

    Args:
        y: Classe de cada transação do treino.

    Returns:
        Quantas vezes cada fraude pesa mais que uma transação normal.
    """
    return float((y == NORMAL_CLASS).sum() / (y == FRAUD_CLASS).sum())


def build_xgboost(scale_pos_weight: float) -> XGBClassifier:
    """Cria o XGBoost com peso maior na classe fraude.

    Os demais hiperparâmetros ficam no padrão da biblioteca até a busca de
    hiperparâmetros.

    Args:
        scale_pos_weight: Peso de cada fraude no treino, em relação a uma
            transação normal.

    Returns:
        Modelo ainda não treinado, que usa todos os núcleos da máquina.
    """
    return XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def build_sampling_candidates(model: XGBClassifier) -> dict[str, BaseEstimator]:
    """Monta variantes do modelo com formas diferentes de tratar o desbalanceamento.

    Todas mantêm os hiperparâmetros do modelo recebido. As variantes com
    reamostragem tiram o peso da fraude, para não compensar o desbalanceamento
    duas vezes. A reamostragem fica num ``Pipeline`` do imbalanced-learn, que a
    aplica só no treino: na validação cruzada, cada fold de avaliação segue
    com as transações reais.

    Args:
        model: XGBoost com os hiperparâmetros escolhidos e peso na fraude.

    Returns:
        Variantes ainda não treinadas, pelo nome usado nas tabelas.
    """
    unweighted = clone(model).set_params(scale_pos_weight=1)
    return {
        "Peso na fraude": clone(model),
        "Sem compensação": unweighted,
        "Undersampling": make_resampling_pipeline(
            RandomUnderSampler(random_state=RANDOM_STATE), clone(unweighted)
        ),
        "SMOTE": make_resampling_pipeline(
            SMOTE(random_state=RANDOM_STATE), clone(unweighted)
        ),
    }
