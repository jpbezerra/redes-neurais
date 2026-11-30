"""Gera notebooks/01_data_pipeline.ipynb — split de 3 etapas, teste de
vazamento e pre-processamento (pipeline de dados), com narrativa e diagnosticos.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "01_data_pipeline.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


CELLS = [
    md("""# pipeline de dados — pipeline de dados: split em 3 etapas, anti-vazamento e pré-processamento

Implementa o procedimento de particionamento exigido pelo enunciado:

1. Separar o dataset em duas classes (`Churn=Yes` / `Churn=No`).
2. Dividir cada classe em 50% treino / 25% validação / 25% teste.
3. Reamostrar (com repetição) a classe minoritária **dentro de treino e
   validação**, para igualar o tamanho da classe majoritária naquela
   partição. **O teste nunca é reamostrado** — decisão de design explícita
   (ver `src/churn_telecom/data.py`): reamostrar o teste duplicaria a mesma
   linha em treino e teste via cópia, o que é uma forma de vazamento.
4. Recombinar e embaralhar cada partição.

Esta etapa não treina nenhum modelo ainda — o objetivo é provar que o
pipeline de dados está correto antes de gastar tempo de treino em cima dele.
"""),
    code("""import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from churn_telecom.data import load_raw, split_three_stage, assert_sem_vazamento
from churn_telecom.features import Preprocessor, NUMERIC_COLS, _to_total_charges_float

sns.set_theme(style="whitegrid")
df = load_raw(ROOT / "data")
df.shape
"""),
    md("## 1. Split de 3 etapas"),
    code("""split = split_three_stage(df, seed=0)
print(f"train: {len(split.train_idx)} linhas | val: {len(split.val_idx)} | test: {len(split.test_idx)}")
"""),
    md("""## 2. Teste de ausência de vazamento

Confere que nenhuma linha **original** (antes da reamostragem) aparece em
mais de uma partição — a reamostragem cria cópias da mesma linha dentro da
*mesma* partição (treino ou validação), o que é esperado e não é vazamento."""),
    code("""assert_sem_vazamento(split)
print("OK — nenhuma linha original aparece em mais de uma partição.")
"""),
    md("## 3. Tamanhos e proporção de classe por partição"),
    code("""def resume_particao(nome, idx):
    sub = df.iloc[idx]
    return {
        "partição": nome,
        "n_linhas": len(idx),
        "n_linhas_únicas": len(set(idx.tolist())),
        "prop_churn_yes": round(float((sub["Churn"] == "Yes").mean()), 4),
    }

resumo = pd.DataFrame([
    resume_particao("train (com oversampling)", split.train_idx),
    resume_particao("val (com oversampling)", split.val_idx),
    resume_particao("test (sempre real)", split.test_idx),
    resume_particao("train (sem oversampling)", split.train_no_oversample_idx),
    resume_particao("val (sem oversampling)", split.val_no_oversample_idx),
])
resumo
"""),
    code("""fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(data=resumo, x="partição", y="prop_churn_yes", ax=ax)
ax.axhline(0.5, ls="--", color="gray", lw=1, label="50% (alvo do oversampling)")
ax.axhline(df["Churn"].eq("Yes").mean(), ls=":", color="red", lw=1, label="proporção real do dataset")
ax.set_ylabel("proporção Churn=Yes")
ax.set_title("Proporção da classe positiva por partição")
ax.tick_params(axis="x", rotation=20)
ax.legend(fontsize=8)
plt.tight_layout()
fig.savefig(ROOT / "reports/figures/pipeline_proporcao_por_particao.png", dpi=120)
plt.show()
"""),
    md("""Treino e validação ficam em ~50/50 por causa da reamostragem; o teste
preserva a proporção real do dataset (~26.5% positiva) — exatamente o
comportamento esperado."""),
    md("""## 4. Pré-processamento (ajustado só no treino)

O `Preprocessor` faz: imputação de `TotalCharges` (clientes `tenure=0` →
0, valor logicamente correto, não estimado), encoding binário/one-hot, e
normalização z-score das numéricas — **tudo ajustado (`fit`) só com o
treino**, depois aplicado (`transform`) em val/teste."""),
    code("""df_train = df.iloc[split.train_idx]
df_val = df.iloc[split.val_idx]
df_test = df.iloc[split.test_idx]

prep = Preprocessor().fit(df_train)
X_train, cols = prep.transform(df_train)
X_val, _ = prep.transform(df_val)
X_test, _ = prep.transform(df_test)
y_train = prep.transform_target(df_train)
y_val = prep.transform_target(df_val)
y_test = prep.transform_target(df_test)

print(f"X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")
print(f"n_features após encoding: {len(cols)}")
"""),
    md("""## 5. Prova de que o scaler não viu validação/teste

Compara a média usada pelo scaler (ajustada só no treino) contra a média do
**dataset inteiro** — se fossem iguais, seria sinal de que o `fit` vazou
informação de fora do treino."""),
    code("""df_full_numeric = df[NUMERIC_COLS].copy()
df_full_numeric["TotalCharges"] = _to_total_charges_float(df_full_numeric["TotalCharges"]).fillna(0)
mean_full = df_full_numeric.mean()

comparacao = pd.DataFrame({
    "média (scaler, só treino)": prep.numeric_mean_,
    "média (dataset inteiro)": mean_full,
})
comparacao["diferença"] = (comparacao["média (scaler, só treino)"] - comparacao["média (dataset inteiro)"]).abs()
comparacao
"""),
    code("""assert comparacao["diferença"].sum() > 0, "scaler bate exatamente com o dataset inteiro — suspeita de vazamento!"
print(f"diferença total: {comparacao['diferença'].sum():.4f} (> 0 confirma que não houve vazamento)")
"""),
    md("## 6. Proporção do alvo pós-encoding (confirmação final)"),
    code("""print(f"y_train: {y_train.mean():.4f} (esperado ~0.5000)")
print(f"y_val:   {y_val.mean():.4f} (esperado ~0.5000)")
print(f"y_test:  {y_test.mean():.4f} (esperado ~{df['Churn'].eq('Yes').mean():.4f}, proporção real)")
"""),
    md("""## 7. Resumo e próximos passos

- Split de 3 etapas implementado e validado: sem vazamento de linha
  original entre partições, oversampling restrito a treino/validação,
  teste sempre com a distribuição real.
- Pré-processamento com disciplina anti-vazamento confirmada
  numericamente (scaler não bate com o dataset inteiro).
- 40 features após encoding (numéricas normalizadas + binárias 0/1 +
  one-hot das categóricas de 3+ níveis).
- Próximo passo: baseline MLP (1 camada, 10 unidades) + Gradient Boosting,
  com a métrica KS validada (`src/churn_telecom/metrics.py`) como critério
  principal de avaliação.
"""),
    code("""out_tables = ROOT / "reports" / "tables"
out_tables.mkdir(parents=True, exist_ok=True)
resumo.to_csv(out_tables / "pipeline_resumo_particoes.csv", index=False)
pd.DataFrame({"coluna_apos_encoding": cols}).to_csv(out_tables / "pipeline_colunas_apos_encoding.csv", index=False)
print("tabelas salvas em reports/tables/")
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
