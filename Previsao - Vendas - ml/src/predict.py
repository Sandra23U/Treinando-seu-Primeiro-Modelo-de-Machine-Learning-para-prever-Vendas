
from pathlib import Path
import argparse

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = (
    ROOT / "models" / "modelo_vendas.pkl"
)


def prever(
    temperatura,
    investimento,
    dia_semana
):

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Modelo não encontrado. "
            "Execute primeiro: python src/train.py"
        )

    modelo = joblib.load(MODEL_FILE)

    entrada = pd.DataFrame([{
        "temperatura": temperatura,
        "investimento": investimento,
        "dia_semana": dia_semana
    }])

    resultado = modelo.predict(entrada)[0]

    return max(0, resultado)


def main():

    parser = argparse.ArgumentParser(
        description="Previsão de vendas de sorvetes"
    )

    parser.add_argument(
        "--temperatura",
        type=float,
        required=True
    )

    parser.add_argument(
        "--investimento",
        type=float,
        required=True
    )

    parser.add_argument(
        "--dia",
        type=str,
        required=True,
        choices=[
            "Segunda",
            "Terca",
            "Quarta",
            "Quinta",
            "Sexta",
            "Sabado",
            "Domingo"
        ]
    )

    args = parser.parse_args()

    estimativa = prever(
        args.temperatura,
        args.investimento,
        args.dia
    )

    print("\nResultado da previsão")
    print("----------------------")

    print(
        f"Temperatura: {args.temperatura} °C"
    )

    print(
        f"Investimento: R$ {args.investimento:.2f}"
    )

    print(
        f"Dia: {args.dia}"
    )

    print(
        f"Vendas estimadas: {estimativa:.0f} sorvetes"
    )


if __name__ == "__main__":
    main()
