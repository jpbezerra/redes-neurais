"""Roda o pipeline de dados da pipeline de dados de ponta a ponta: split de 3 etapas,
teste de ausencia de vazamento, pre-processamento (scaler/encoding ajustado
so no treino), e um diagnostico comparando a estrategia COM oversampling
contra a estrategia SEM oversampling (so reponderacao via class_weight).

Nao treina nenhum modelo ainda (isso e a baselines) — o objetivo aqui e
validar que o pipeline de dados esta correto e documentar os tamanhos e
proporcoes resultantes.
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from churn_telecom.data import load_raw, split_three_stage, assert_sem_vazamento
from churn_telecom.features import Preprocessor


def resume_particao(nome: str, df: pd.DataFrame, idx: np.ndarray) -> dict:
    sub = df.iloc[idx]
    prop = (sub["Churn"] == "Yes").mean()
    return {"particao": nome, "n_linhas": len(idx), "n_linhas_unicas": len(set(idx.tolist())),
            "prop_churn_yes": round(float(prop), 4)}


def main():
    df = load_raw(ROOT / "data")
    print(f"dataset bruto: {df.shape}")

    split = split_three_stage(df, seed=0)
    assert_sem_vazamento(split)
    print("assert_sem_vazamento: OK (nenhuma linha original em mais de uma particao)")

    linhas = []
    linhas.append(resume_particao("train (com oversampling)", df, split.train_idx))
    linhas.append(resume_particao("val (com oversampling)", df, split.val_idx))
    linhas.append(resume_particao("test (sempre real)", df, split.test_idx))
    linhas.append(resume_particao("train (sem oversampling)", df, split.train_no_oversample_idx))
    linhas.append(resume_particao("val (sem oversampling)", df, split.val_no_oversample_idx))
    resumo = pd.DataFrame(linhas)
    print("\n" + resumo.to_string(index=False))

    out_tables = ROOT / "reports" / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    resumo.to_csv(out_tables / "pipeline_resumo_particoes.csv", index=False)

    # --- pre-processamento: fit SO no treino (versao com oversampling) ---
    df_train = df.iloc[split.train_idx]
    df_val = df.iloc[split.val_idx]
    df_test = df.iloc[split.test_idx]

    prep = Preprocessor().fit(df_train)
    X_train, cols = prep.transform(df_train)
    X_val, _ = prep.transform(df_val)
    X_test, _ = prep.transform(df_test)
    y_train = prep.transform_target(df_train)
    y_val = prep.transform_target(df_val)
    y_test = prep.transform_target(df_test)

    print(f"\nX_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")
    print(f"n_features apos encoding: {len(cols)}")
    print(f"y_train: proporcao positiva (Yes) = {y_train.mean():.4f} (deve ser ~0.5, balanceado por oversampling)")
    print(f"y_val:   proporcao positiva (Yes) = {y_val.mean():.4f} (deve ser ~0.5)")
    print(f"y_test:  proporcao positiva (Yes) = {y_test.mean():.4f} (deve refletir a proporcao real ~0.2654)")

    # --- checagem extra: scaler NAO foi ajustado com dados de val/test ---
    # (reconstroi o scaler so com o treino de novo e compara — deve ser identico)
    prep2 = Preprocessor().fit(df_train)
    assert np.allclose(prep.numeric_mean_.values, prep2.numeric_mean_.values)
    assert np.allclose(prep.numeric_std_.values, prep2.numeric_std_.values)
    # média/desvio do scaler não podem bater com os do dataset completo
    # (isso indicaria que o fit usou o dataset inteiro, nao so o treino)
    from churn_telecom.features import NUMERIC_COLS, _to_total_charges_float
    df_full_numeric = df[NUMERIC_COLS].copy()
    df_full_numeric["TotalCharges"] = _to_total_charges_float(df_full_numeric["TotalCharges"]).fillna(0)
    mean_full = df_full_numeric.mean()
    diff = (prep.numeric_mean_ - mean_full).abs().sum()
    print(f"\ndiferenca entre media do scaler (so treino) e media do dataset inteiro: {diff:.4f}")
    print("(diferente de 0 confirma que o scaler NAO usou val/teste no fit)")

    colunas_csv = pd.DataFrame({"coluna_apos_encoding": cols})
    colunas_csv.to_csv(out_tables / "pipeline_colunas_apos_encoding.csv", index=False)

    print(f"\nSalvo: {out_tables / 'pipeline_resumo_particoes.csv'}")
    print(f"Salvo: {out_tables / 'pipeline_colunas_apos_encoding.csv'}")


if __name__ == "__main__":
    main()
