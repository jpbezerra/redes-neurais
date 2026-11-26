"""Duas auditorias que rodam local (CPU), so com predicoes ja salvas:

1. KS sem artefato de empates: recalcula o KS de teste de TODAS as configuracoes
   salvas (rodadas 1-7 usaram a versao antiga de `ks_statistic`) e compara com o
   valor registrado. Saida: reports/tables/ks_recalculado_empates.csv.
2. Equidade: desempenho do modelo campeao por grupo (gender, SeniorCitizen,
   Partner, Dependents) no teste das 5 particoes, no limiar escolhido na validacao.
   Saida: reports/tables/equidade_por_grupo.csv.

Uso: python -m churn_telecom.auditorias
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import rodada8 as r8
from .metrics import auroc, ks_statistic

GRUPOS = ["gender", "SeniorCitizen", "Partner", "Dependents"]
CAMPEAO = ("rodada9", "mlp_busca_ampla")


def recalcular_ks(df: pd.DataFrame, results: Path) -> pd.DataFrame:
    y_teste = {s: r8.preparar_particao(df, s).y["test"] for s in range(5)}
    linhas = []
    for meta in sorted((results / "avaliacao_5_particoes").glob("*/*/metadata.json")):
        pred = meta.parent / "predicoes.npz"
        m = json.loads(meta.read_text(encoding="utf-8"))
        if "particao" not in meta.parent.name or not pred.exists():
            continue
        s = int(meta.parent.name.rsplit("particao", 1)[1])
        if s not in y_teste or len(np.load(pred)["p_test"]) != len(y_teste[s]):
            continue
        novo = ks_statistic(y_teste[s], np.load(pred)["p_test"])["ks"]
        linhas.append({"rodada": meta.parent.parent.name, "modelo": meta.parent.name, "particao": s,
                       "ks_registrado": m["metrics"]["ks"], "ks_recalculado": novo,
                       "diferenca": novo - m["metrics"]["ks"]})
    return pd.DataFrame(linhas)


def equidade(df: pd.DataFrame, results: Path, rodada: str = CAMPEAO[0], nome: str = CAMPEAO[1]) -> pd.DataFrame:
    linhas = []
    for s in range(5):
        part = r8.preparar_particao(df, s)
        pasta = r8.pasta_de(results, nome, s, rodada)
        p = np.load(pasta / "predicoes.npz")["p_test"]
        limiar = json.loads((pasta / "metadata.json").read_text(encoding="utf-8"))["metrics"]["limiar_validacao"]
        teste, y = part._dfs["test"].reset_index(drop=True), part.y["test"]
        for g in GRUPOS:
            for valor, idx in teste.groupby(g).groups.items():
                yg, pg = y[idx], p[idx]
                pred = pg >= limiar
                linhas.append({"particao": s, "grupo": g, "valor": str(valor), "n": len(idx),
                               "taxa_churn": yg.mean(), "taxa_alerta": pred.mean(),
                               "recall": pred[yg == 1].mean(), "fpr": pred[yg == 0].mean(),
                               "auroc": auroc(yg, pg)})
    d = pd.DataFrame(linhas)
    return d.groupby(["grupo", "valor"]).agg(n=("n", "sum"), taxa_churn=("taxa_churn", "mean"),
                                             taxa_alerta=("taxa_alerta", "mean"), recall=("recall", "mean"),
                                             fpr=("fpr", "mean"), auroc=("auroc", "mean")).reset_index()


if __name__ == "__main__":
    from .data import load_raw
    raiz = Path(__file__).resolve().parents[2]
    df = load_raw(raiz / "data")
    ks = recalcular_ks(df, raiz / "results")
    ks.to_csv(raiz / "reports" / "tables" / "ks_recalculado_empates.csv", index=False)
    print(f"{len(ks)} predicoes; |dif| max = {ks.diferenca.abs().max():.4f}; "
          f"com dif > 0.001: {(ks.diferenca.abs() > 0.001).sum()}")
    print(ks.loc[ks.diferenca.abs().sort_values(ascending=False).index[:8]].to_string())
    eq = equidade(df, raiz / "results")
    eq.to_csv(raiz / "reports" / "tables" / "equidade_por_grupo.csv", index=False)
    print(eq.round(3).to_string())
