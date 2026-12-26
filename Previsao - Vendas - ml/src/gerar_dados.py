
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_FILE = DATA_DIR / "vendas.csv"


def gerar_dados(quantidade=1000, seed=42):

    rng = np.random.default_rng(seed)

    datas = pd.date_range(
        start="2023-01-01",
        periods=quantidade,
        freq="D"
    )

    dias_ano = np.arange(quantidade) % 365

    temperatura = (
        25
        + 7 * np.sin(2 * np.pi * (dias_ano - 80) / 365)
        + rng.normal(0, 3, quantidade)
    )

    temperatura = np.clip(
        temperatura, 10, 40
    ).round(1)

    investimento = rng.uniform(
        50, 500, quantidade
    ).round(2)

    dia_semana = pd.Series(
        datas.dayofweek
    ).map({
        0: "Segunda",
        1: "Terca",
        2: "Quarta",
        3: "Quinta",
        4: "Sexta",
        5: "Sabado",
        6: "Domingo"
    }).to_numpy()

    efeito_fim_semana = (
        np.isin(datas.dayofweek, [5, 6]) * 35
    )

    ruido = rng.normal(0, 18, quantidade)

    vendas = (
        35
        + 7.2 * temperatura
        + 0.42 * investimento
        + efeito_fim_semana
        + ruido
    )

    vendas = np.maximum(
        0, np.rint(vendas)
    ).astype(int)

    df = pd.DataFrame({
        "data": datas.strftime("%Y-%m-%d"),
        "temperatura": temperatura,
        "investimento": investimento,
        "dia_semana": dia_semana,
        "vendas": vendas
    })

    return df


def main():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = gerar_dados()

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    print("Base de dados criada!")
    print(f"Arquivo: {OUTPUT_FILE}")
    print(f"Total de registros: {len(df)}")

    print(df.head())


if __name__ == "__main__":
    main()
