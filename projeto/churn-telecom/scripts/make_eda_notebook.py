"""Gera notebooks/00_eda.ipynb — EDA real da EDA do projeto de churn.

Segue o mesmo padrao de geracao usada nos mini-projetos (celulas definidas
em codigo, nao editadas a mao no notebook). O notebook consome o pacote
`churn_telecom` (so `load_raw`, sem nenhuma transformacao) e reproduz as
mesmas checagens do script `eda.py`, mas com narrativa e graficos.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "00_eda.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


CELLS = [
    md("""# EDA — EDA real: previsão de churn em telecom

Objetivo desta etapa: confirmar empiricamente (nunca assumir) as colunas,
tipos e pegadinhas do dataset antes de qualquer pré-processamento, e deixar
registrada a proporção real da classe-alvo que vai guiar a estratégia de
split/oversampling da pipeline de dados.

Dataset: mesmo schema do dataset Kaggle `customers-churned-in-telecom-services`
citado no enunciado da disciplina (7.043 clientes, 19 variáveis
independentes + `customerID` + `Churn`).
"""),
    code("""import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from churn_telecom.data import load_raw

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 120)

df = load_raw(ROOT / "data")
df.shape
"""),
    md("## 1. Schema bruto\n\nNenhum dtype forçado, nenhuma conversão — exatamente como o pandas infere do CSV."),
    code("""df.dtypes
"""),
    code("""df.head()
"""),
    md("""## 2. Identificador e duplicatas

`customerID` deve ser único — é a única coluna que pode ser removida antes
do primeiro modelo, por regra do enunciado."""),
    code("""print("customerID único?", df["customerID"].is_unique, "| nulos:", df["customerID"].isna().sum())
print("linhas duplicadas (todas as colunas):", df.duplicated().sum())
"""),
    md("""## 3. A pegadinha do `TotalCharges`

Vem como string. Checamos quantas linhas não são numéricas após `strip()` —
isso é diferente de checar `NaN`, porque não são `NaN`, são strings em branco."""),
    code("""tc_stripped = df["TotalCharges"].astype(str).str.strip()
nao_numerico = df[~tc_stripped.str.match(r"^\\d+\\.?\\d*$")]
print(f"{len(nao_numerico)} linhas com TotalCharges não-numérico")
nao_numerico[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]]
"""),
    md("Todas essas linhas têm `tenure=0` — clientes novíssimos que ainda não foram cobrados. A decisão de pré-processamento (pipeline de dados) é imputar `TotalCharges=0` para esses casos, não descartar as linhas."),
    code("""nulos = df.isna().sum()
print("NaN explícito por coluna (antes de qualquer conversão):")
nulos[nulos > 0] if nulos.sum() > 0 else print("nenhum NaN explícito do pandas em nenhuma coluna")
"""),
    md("## 4. Proporção da classe-alvo\n\nBase para a estratégia de split + oversampling da pipeline de dados."),
    code("""contagem = df["Churn"].value_counts()
prop = df["Churn"].value_counts(normalize=True)
print(contagem)
print(prop.round(4))

fig, ax = plt.subplots(figsize=(5, 4))
sns.barplot(x=contagem.index, y=contagem.values, ax=ax, palette=["#4C72B0", "#C44E52"])
ax.set_title("Distribuição da classe-alvo (Churn)")
ax.set_ylabel("nº de clientes")
for i, v in enumerate(contagem.values):
    ax.text(i, v + 50, f"{v}\\n({prop.values[i]*100:.1f}%)", ha="center")
plt.tight_layout()
fig.savefig(ROOT / "reports/figures/eda_proporcao_churn.png", dpi=120)
plt.show()
"""),
    md("""## 5. Consistência `TotalCharges ≈ MonthlyCharges × tenure`

Teste de sanidade: se o desvio for sistematicamente alto, `TotalCharges`
carrega informação própria (mudanças de plano, promoções) e não deve ser
tratado como redundante."""),
    code("""df_num = df.copy()
df_num["TotalCharges_num"] = pd.to_numeric(tc_stripped, errors="coerce")
valido = df_num.dropna(subset=["TotalCharges_num"])
esperado = valido["MonthlyCharges"] * valido["tenure"]
desvio = (valido["TotalCharges_num"] - esperado).abs()

print(f"desvio absoluto médio: {desvio.mean():.2f}")
print(f"desvio absoluto mediano: {desvio.median():.2f}")
print(f"% de linhas com desvio > 50: {(desvio > 50).mean()*100:.2f}%")

fig, ax = plt.subplots(figsize=(5, 4))
sns.histplot(desvio, bins=50, ax=ax)
ax.set_title("Desvio |TotalCharges - MonthlyCharges*tenure|")
ax.set_xlabel("desvio absoluto")
plt.tight_layout()
fig.savefig(ROOT / "reports/figures/eda_desvio_totalcharges.png", dpi=120)
plt.show()
"""),
    md("## 6. Cardinalidade das variáveis categóricas"),
    code("""cat_cols = df.select_dtypes(include="object").columns.drop("customerID")
cardinalidade = pd.DataFrame({
    "coluna": cat_cols,
    "n_valores_unicos": [df[c].nunique() for c in cat_cols],
})
cardinalidade
"""),
    code("""fig, axes = plt.subplots(4, 4, figsize=(16, 14))
for ax, col in zip(axes.flat, cat_cols):
    order = df[col].value_counts().index
    sns.countplot(data=df, x=col, hue="Churn", order=order, ax=ax)
    ax.set_title(col, fontsize=10)
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.legend(fontsize=7)
for ax in axes.flat[len(cat_cols):]:
    ax.axis("off")
plt.tight_layout()
fig.savefig(ROOT / "reports/figures/eda_categoricas_vs_churn.png", dpi=120)
plt.show()
"""),
    md("## 7. Variáveis numéricas"),
    code("""df[["tenure", "SeniorCitizen", "MonthlyCharges"]].describe().round(2)
"""),
    code("""fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ["tenure", "MonthlyCharges"]):
    sns.histplot(data=df, x=col, hue="Churn", bins=40, ax=ax, element="step", stat="density", common_norm=False)
    ax.set_title(f"{col} por Churn")
sns.boxplot(data=df, x="Churn", y="tenure", ax=axes[2])
axes[2].set_title("tenure por Churn (boxplot)")
plt.tight_layout()
fig.savefig(ROOT / "reports/figures/eda_numericas_vs_churn.png", dpi=120)
plt.show()
"""),
    md("## 8. Clientes com `tenure=0`"),
    code("""tenure0 = df[df["tenure"] == 0]
print(f"clientes com tenure=0: {len(tenure0)}")
tenure0[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]]
"""),
    md("""## 9. Resumo e próximos passos

- Dataset confere com o esperado: 7.043 linhas, 19 variáveis independentes,
  `customerID` como único identificador, `Churn` desbalanceado (~73.5%/26.5%).
- `TotalCharges` precisa de conversão para `float64` + imputação por 0 nas
  11 linhas de `tenure=0` (decisão documentada em `reports/tables/eda_achados.md`).
- Nenhuma outra variável mostrou necessidade óbvia de tratamento de outlier
  nesta primeira passada.
- Próximo passo: implementar o split em 3 etapas (por classe, 50/25/25 com
  reamostragem) e o teste de ausência de vazamento, em `src/churn_telecom/data.py`.
"""),
    code("""resumo = pd.DataFrame({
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
print("tabelas salvas em reports/tables/")
"""),
]


def merge_outputs(new_nb: dict, old_path: Path) -> dict:
    """Preserva outputs/execution_count de celulas de codigo cujo source nao mudou,
    ao regenerar o notebook (mesmo padrao usado em make_report_notebook.py)."""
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
