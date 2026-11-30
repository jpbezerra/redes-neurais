"""Gera notebooks/04_feature_engineering.ipynb — efeito isolado de cada
feature derivada candidata, decisao documentada, e resultado honesto no
teste (comparado ao baseline puro da baselines).
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "04_feature_engineering.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


CELLS = [
    md("""# engenharia de features — engenharia de features

Três features derivadas candidatas (identificadas na EDA da EDA),
testadas **isoladamente** (nunca em lote) contra o baseline de Gradient
Boosting da baselines, medindo o efeito na validação antes de qualquer
decisão:

- `charges_per_tenure` = `TotalCharges / (tenure + 1)` — gasto médio
  mensal implícito.
- `n_servicos_adicionais` = contagem de serviços extras contratados
  (OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
  StreamingTV, StreamingMovies).
- `tenure_bucket` = faixas de tenure (0-12, 12-24, 24-48, 48-73 meses),
  mantendo a versão numérica de `tenure` também.

Os hiperparâmetros do Gradient Boosting ficam **fixos** (os mesmos do
baseline da baselines) para isolar o efeito das features — misturar tuning de
hiperparâmetro com engenharia de features tornaria impossível saber qual
dos dois está causando qualquer mudança observada.
"""),
    code("""import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from churn_telecom.checkpointing import load_all_metadata

sns.set_theme(style="whitegrid")
"""),
    md("## 1. Efeito isolado de cada feature (validação)"),
    code("""efeito = pd.read_csv(ROOT / "reports/tables/engenharia_features_efeito.csv")
efeito
"""),
    code("""fig, ax = plt.subplots(figsize=(8, 4))
cores = ["#4C72B0" if g >= 0 else "#C44E52" for g in efeito["ganho_sobre_baseline"]]
sns.barplot(data=efeito, x="variante", y="ganho_sobre_baseline", ax=ax, palette=cores)
ax.axhline(0, color="black", lw=1)
ax.set_ylabel("ganho de KS sobre o baseline (validação)")
ax.set_title("Efeito isolado de cada feature derivada")
ax.tick_params(axis="x", rotation=30, labelsize=8)
plt.tight_layout()
fig.savefig(ROOT / "reports/figures/engenharia_features_efeito.png", dpi=120)
plt.show()
"""),
    md("""## 2. Decisão e resultado honesto no teste

Só `charges_per_tenure` teve ganho positivo isolado na validação
(+0.0046) — `n_servicos_adicionais` piorou e `tenure_bucket` não mudou
nada (a informação de faixa já está implícita em `tenure` numérico para um
modelo de árvore). A combinação testada foi só a feature vencedora.

**Mas o ganho não se confirmou no teste**: o modelo com `charges_per_tenure`
teve KS=0.516 no teste, **abaixo** do baseline puro da baselines (KS=0.524).
Isso é o mesmo padrão de ruído de validação já visto na busca de hiperparâmetros — um ganho
pequeno (+0.0046) numa única validação não é confiável o suficiente para
garantir melhora real fora dela."""),
    code("""resumo = load_all_metadata(ROOT / "results")
cols_mostrar = ["model_id", "metrics.ks", "metrics.auroc", "metrics.recall", "metrics.precision"]
cols_existentes = [c for c in cols_mostrar if c in resumo.columns]
tabela = resumo[cols_existentes].sort_values("metrics.ks", ascending=False).reset_index(drop=True)
tabela
"""),
    md("""## 3. Resumo e próximos passos

- Nenhuma das três features derivadas trouxe ganho real e confiável sobre
  o baseline da baselines — resultado negativo, documentado honestamente em
  vez de forçar uma narrativa de melhoria.
- O baseline `gb_churn_baseline_oversample` da baselines (KS=0.524 no teste)
  continua sendo a melhor referência do projeto até aqui.
- Padrão que se repete entre busca de hiperparâmetros (hiperparâmetros) e engenharia de features (features):
  pequenos ganhos vistos na validação não generalizam para o teste — sinal
  de que o espaço de melhoria incremental neste dataset, com esta
  arquitetura, pode já estar perto do limite para ajustes finos.
- Próximo passo: investigar os modelos avançados (STab, TabPFNv2, KAN,
  TabKAN, Mitra), já que MLP e Gradient Boosting deram resultado estável e
  as duas levas de refinamento (busca de hiperparâmetros e engenharia de features) não encontraram mais
  ganho incremental fácil.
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
