"""EDA real da EDA — confirma empiricamente (nao assume) as colunas,
tipos e pegadinhas conhecidas do dataset de churn, antes de qualquer
pre-processamento. Ver temp/prd.md secoes 3 e 12.
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from churn_telecom.data import load_raw

pd.set_option("display.width", 120)


def main():
    df = load_raw(ROOT / "data")
    print("=" * 70)
    print(f"shape: {df.shape}")
    print("\ncolunas e dtypes (como o pandas infere, sem forcar nada):")
    print(df.dtypes)

    # --- duplicatas e identificador ---
    print("\n" + "=" * 70)
    print("customerID: unico?", df["customerID"].is_unique, "| nulos:", df["customerID"].isna().sum())
    print("linhas duplicadas (todas as colunas):", df.duplicated().sum())

    # --- TotalCharges: a pegadinha conhecida ---
    print("\n" + "=" * 70)
    print("TotalCharges — valores nao numericos (apos strip):")
    tc_stripped = df["TotalCharges"].astype(str).str.strip()
    nao_numerico = df[~tc_stripped.str.match(r"^\d+\.?\d*$")]
    print(f"{len(nao_numerico)} linhas com TotalCharges nao-numerico")
    if len(nao_numerico):
        print(nao_numerico[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]].to_string(index=False))

    # --- valores ausentes reais (NaN explicito, != string vazia) ---
    print("\n" + "=" * 70)
    print("NaN explicito por coluna (pandas .isna(), ANTES de qualquer conversao):")
    nulos = df.isna().sum()
    print(nulos[nulos > 0] if nulos.sum() > 0 else "nenhum NaN explicito (mas ver TotalCharges acima — sao strings em branco, nao NaN)")

    # --- proporcao da classe alvo ---
    print("\n" + "=" * 70)
    prop = df["Churn"].value_counts(normalize=True)
    contagem = df["Churn"].value_counts()
    print("Churn — contagem:")
    print(contagem)
    print("Churn — proporcao:")
    print(prop.round(4))

    # --- consistencia TotalCharges ~= MonthlyCharges * tenure ---
    print("\n" + "=" * 70)
    df_num = df.copy()
    df_num["TotalCharges_num"] = pd.to_numeric(tc_stripped, errors="coerce")
    valido = df_num.dropna(subset=["TotalCharges_num"])
    esperado = valido["MonthlyCharges"] * valido["tenure"]
    desvio = (valido["TotalCharges_num"] - esperado).abs()
    print("Checagem TotalCharges ~ MonthlyCharges * tenure (so linhas validas):")
    print(f"  desvio absoluto medio: {desvio.mean():.2f}")
    print(f"  desvio absoluto mediano: {desvio.median():.2f}")
    print(f"  % de linhas com desvio > 50: {(desvio > 50).mean() * 100:.2f}%")

    # --- cardinalidade das categoricas ---
    print("\n" + "=" * 70)
    print("Cardinalidade das colunas categoricas (object):")
    cat_cols = df.select_dtypes(include="object").columns.drop("customerID")
    for c in cat_cols:
        print(f"  {c}: {df[c].nunique()} valores unicos -> {sorted(df[c].unique().tolist())}")

    # --- numericas: describe ---
    print("\n" + "=" * 70)
    print("Describe das numericas nativas (tenure, SeniorCitizen, MonthlyCharges):")
    print(df[["tenure", "SeniorCitizen", "MonthlyCharges"]].describe().round(2))

    # --- tenure == 0 e a relacao com TotalCharges em branco ---
    print("\n" + "=" * 70)
    tenure0 = df[df["tenure"] == 0]
    print(f"clientes com tenure=0: {len(tenure0)}")
    if len(tenure0):
        print(tenure0[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]].to_string(index=False))

    # --- salvar tabela resumo ---
    resumo = pd.DataFrame({
        "coluna": df.columns,
        "dtype_pandas": df.dtypes.astype(str).values,
        "n_nulos_explicitos": df.isna().sum().values,
        "n_unicos": [df[c].nunique() for c in df.columns],
    })
    out_tables = ROOT / "reports" / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    resumo.to_csv(out_tables / "eda_resumo_colunas.csv", index=False)

    prop_churn = contagem.to_frame("contagem")
    prop_churn["proporcao"] = prop
    prop_churn.to_csv(out_tables / "eda_proporcao_churn.csv")

    print("\n" + "=" * 70)
    print(f"Salvo: {out_tables / 'eda_resumo_colunas.csv'}")
    print(f"Salvo: {out_tables / 'eda_proporcao_churn.csv'}")


if __name__ == "__main__":
    main()
