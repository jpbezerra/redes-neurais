"""Gera notebooks/03_hyperparam_search.ipynb — leva 1 de busca Optuna para
MLP e Gradient Boosting, otimizando KS na validacao e reportando o teste
so uma vez no final, com analise honesta do gap val->teste.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03_hyperparam_search.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


CELLS = [
    md("""# busca de hiperparâmetros — busca de hiperparâmetros (Optuna), leva 1

Busca via Optuna em MLP e Gradient Boosting — os dois baselines que já
deram resultado estável na baselines. Cada trial otimiza **KS na validação**;
o teste só é tocado uma vez no final, para reportar a métrica honesta do
modelo vencedor de cada leva (nunca usado para escolher hiperparâmetro).

Nota de ambiente: o storage SQLite nativo do Optuna falha com erro de I/O
de disco quando o arquivo `.db` fica num drive de rede montado (é o caso
da pasta do usuário aqui) — SQLite precisa de locking de arquivo que esse
tipo de mount não garante. Cada estudo roda em memória e os trials são
exportados para CSV (`reports/tables/busca_hiperparametros_trials_*.csv`) — suficiente
para inspecionar e comparar levas sem depender de retomar via SQLite.
"""),
    code("""import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from churn_telecom.checkpointing import load_all_metadata

sns.set_theme(style="whitegrid")
"""),
    md("## 1. Trials da leva 1 — MLP"),
    code("""trials_mlp = pd.read_csv(ROOT / "reports/tables/busca_hiperparametros_trials_mlp_leva1.csv")
trials_mlp[["number", "value", "params_n_camadas", "params_n_unidades", "params_activation",
            "params_solver", "params_learning_rate_init", "params_alpha", "params_loss_metric"]].sort_values("value", ascending=False).head(10)
"""),
    code("""fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(trials_mlp["number"], trials_mlp["value"], marker="o", ms=4)
ax.axhline(trials_mlp["value"].cummax().iloc[-1], ls="--", color="gray", lw=1)
ax.set_xlabel("trial")
ax.set_ylabel("KS (validação)")
ax.set_title("Histórico de otimização — MLP (leva 1)")
plt.tight_layout()
fig.savefig(ROOT / "reports/figures/busca_hiperparametros_mlp_historico_otimizacao.png", dpi=120)
plt.show()
"""),
    md("## 2. Trials da leva 1 — Gradient Boosting"),
    code("""trials_gb = pd.read_csv(ROOT / "reports/tables/busca_hiperparametros_trials_gb_leva1.csv")
trials_gb[["number", "value", "params_learning_rate", "params_n_estimators",
           "params_subsample", "params_min_samples_leaf", "params_max_depth"]].sort_values("value", ascending=False).head(10)
"""),
    code("""fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(trials_gb["number"], trials_gb["value"], marker="o", ms=4, color="#C44E52")
ax.set_xlabel("trial")
ax.set_ylabel("KS (validação)")
ax.set_title("Histórico de otimização — Gradient Boosting (leva 1)")
plt.tight_layout()
fig.savefig(ROOT / "reports/figures/busca_hiperparametros_gb_historico_otimizacao.png", dpi=120)
plt.show()
"""),
    md("""## 3. Comparação com os baselines da baselines

Resultado honesto no **teste** (nunca usado na busca) — compara os modelos
otimizados contra os baselines de hiperparâmetros padrão."""),
    code("""resumo = load_all_metadata(ROOT / "results")
cols_mostrar = ["model_id", "metrics.ks", "metrics.auroc", "metrics.recall", "metrics.precision"]
cols_existentes = [c for c in cols_mostrar if c in resumo.columns]
tabela = resumo[cols_existentes].sort_values("metrics.ks", ascending=False).reset_index(drop=True)
tabela
"""),
    md("""## 4. Achado honesto: o gap entre validação e teste

O melhor trial de Gradient Boosting chegou a **KS=0.571 na validação**, bem
acima dos ~0.52 dos baselines — mas, retreinado e avaliado no teste, caiu
para **KS≈0.510**, ficando basicamente empatado com o baseline simples. O
mesmo padrão (mais discreto) aparece no MLP: KS=0.5495 na validação vira
KS≈0.511 no teste.

Isso é overfitting de hiperparâmetro — com poucos trials (20) e um único
split fixo de validação, o Optuna pode encontrar uma combinação que
"acerta" ruído específico da validação, sem generalizar. É exatamente o
tipo de resultado bom demais que a disciplina deste projeto pede para
auditar antes de aceitar — e, auditado, a conclusão honesta é que **a
busca de hiperparâmetros desta leva não trouxe ganho real sobre os
baselines da baselines** no conjunto de teste."""),
    code("""comparacao_val_teste = pd.DataFrame([
    {"modelo": "MLP", "melhor_ks_validacao": float(trials_mlp["value"].max()),
     "ks_teste_do_vencedor": float(resumo.loc[resumo["model_id"] == "mlp_churn_optuna_20trials_ks_validacao", "metrics.ks"].iloc[0])},
    {"modelo": "Gradient Boosting", "melhor_ks_validacao": float(trials_gb["value"].max()),
     "ks_teste_do_vencedor": float(resumo.loc[resumo["model_id"] == "gb_churn_optuna_20trials_ks_validacao", "metrics.ks"].iloc[0])},
])
comparacao_val_teste["gap"] = comparacao_val_teste["melhor_ks_validacao"] - comparacao_val_teste["ks_teste_do_vencedor"]
comparacao_val_teste
"""),
    md("""## 5. Resumo e próximos passos

- Leva 1 de busca Optuna (20 trials cada) não superou os baselines de
  hiperparâmetros padrão da baselines no teste — o ganho visto na validação
  não generalizou.
- Isso sugere que, para esta leva, o espaço de busca já estava próximo do
  ótimo acessível com a reponderação/oversampling atual, ou que o ruído de
  um único split de validação é grande demais para 20 trials distinguirem
  configurações de fato melhores.
- Possíveis próximos passos para uma leva 2 (não executados aqui): usar
  validação cruzada em vez de um único split fixo para a métrica do
  Optuna, ou ampliar o número de trials — mas o ganho esperado é
  incerto dado o resultado desta leva.
- Seguindo para a engenharia de features (engenharia de features) com o entendimento de
  que os baselines da baselines continuam sendo a referência mais honesta até
  agora (KS≈0.51–0.52 no teste).
"""),
]


def merge_outputs(new_nb: dict, old_path: Path) -> dict:
    if not old_path.exists():
        return new_nb
    try:
        old_nb = json.loads(old_path.read_text(encoding="utf-8"))
    except Exception:
        return new_nb
    old_by_source = {}
    for c in old_nb.get("cells", []):
        if c.get("cell_type") == "code":
            key = "".join(c.get("source", []))
            old_by_source[key] = c
    for c in new_nb["cells"]:
        if c["cell_type"] != "code":
            continue
        key = "".join(c["source"])
        old = old_by_source.get(key)
        if old is not None:
            c["outputs"] = old.get("outputs", [])
            c["execution_count"] = old.get("execution_count")
    return new_nb


def build_notebook() -> dict:
    return {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    nb = build_notebook()
    nb = merge_outputs(nb, OUT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Notebook gerado: {OUT} ({len(CELLS)} células)")


if __name__ == "__main__":
    main()
