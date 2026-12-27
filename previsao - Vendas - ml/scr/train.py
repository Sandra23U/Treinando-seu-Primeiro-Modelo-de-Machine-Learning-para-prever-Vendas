
from pathlib import Path
import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "vendas.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_FILE = MODEL_DIR / "modelo_vendas.pkl"
METRICS_FILE = REPORT_DIR / "metricas.json"

FEATURES_NUMERICAS = [
    "temperatura",
    "investimento"
]

FEATURES_CATEGORICAS = [
    "dia_semana"
]

TARGET = "vendas"


def main():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Execute primeiro: python src/gerar_dados.py"
        )

    df = pd.read_csv(DATA_FILE)

    colunas = (
        FEATURES_NUMERICAS
        + FEATURES_CATEGORICAS
        + [TARGET]
    )

    df = df.dropna(subset=colunas)

    X = df[
        FEATURES_NUMERICAS
        + FEATURES_CATEGORICAS
    ]

    y = df[TARGET]

    X_treino, X_teste, y_treino, y_teste = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42
        )
    )

    pre_processamento = ColumnTransformer(
        transformers=[
            (
                "numericas",
                StandardScaler(),
                FEATURES_NUMERICAS
            ),
            (
                "categoricas",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                FEATURES_CATEGORICAS
            )
        ]
    )

    modelo = Pipeline(
        steps=[
            (
                "pre_processamento",
                pre_processamento
            ),
            (
                "regressao_linear",
                LinearRegression()
            )
        ]
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    mlflow.set_experiment(
        "previsao-vendas-ml"
    )

    with mlflow.start_run():

        modelo.fit(X_treino, y_treino)

        previsoes = modelo.predict(X_teste)

        metricas = {
            "mae": float(
                mean_absolute_error(
                    y_teste, previsoes
                )
            ),

            "mse": float(
                mean_squared_error(
                    y_teste, previsoes
                )
            ),

            "rmse": float(
                mean_squared_error(
                    y_teste, previsoes
                ) ** 0.5
            ),

            "r2": float(
                r2_score(
                    y_teste, previsoes
                )
            )
        }

        joblib.dump(
            modelo,
            MODEL_FILE
        )

        with open(
            METRICS_FILE,
            "w",
            encoding="utf-8"
        ) as arquivo:

            json.dump(
                metricas,
                arquivo,
                indent=4,
                ensure_ascii=False
            )

        mlflow.log_param(
            "algoritmo",
            "LinearRegression"
        )

        mlflow.log_metrics(metricas)

        mlflow.sklearn.log_model(
            modelo,
            artifact_path="modelo"
        )

        print("Treinamento concluído!")

        print("\nMétricas do modelo:")

        for nome, valor in metricas.items():
            print(f"{nome}: {valor:.4f}")

        print(
            f"\nModelo salvo em: {MODEL_FILE}"
        )


if __name__ == "__main__":
    main()
