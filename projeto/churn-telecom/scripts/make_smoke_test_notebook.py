"""Gera notebooks/05_modelos_avancados_smoke_test.ipynb — resultado do
smoke test de instalacao dos 5 modelos avancados pedidos no enunciado.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "05_modelos_avancados_smoke_test.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


CELLS = [
    md("""# modelos avançados — modelos avançados: smoke test de instalação

Com MLP e Gradient Boosting já estáveis (baselines e engenharia de features, KS≈0,52 no teste, sem
ganho incremental fácil restando), a regra de avanço do enunciado libera a
investigação dos modelos avançados: STab, TabPFN v2, KAN, TabKAN, Mitra.

Este notebook não treina nenhum modelo — documenta o **smoke test de
instalação**, que é o passo exigido antes de investir tempo de treino em
cada um. Resultado: **nenhum é viável neste ambiente de execução**, por uma
causa raiz comum (PyTorch). Detalhes abaixo.
"""),
    code("""import sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

tabela = pd.read_csv(ROOT / "reports/tables/modelos_avancados_smoke_test_pacotes.csv")
tabela
"""),
    md("""## 1. Causa raiz: PyTorch não instala neste ambiente

O wheel `torch` do PyPI (sem GPU explícita, mas com CUDA embutido por
padrão) tem **554,6 MB**. Em 3 tentativas de 170s cada — sem contar o tempo
gasto resolvendo a árvore de dependências CUDA antes de isolar o problema
com `--no-deps` — o download nunca completou, e **não é retomado** entre
tentativas (cada execução recomeça do zero).

O índice CPU-only oficial do PyTorch (`download.pytorch.org`, que serve um
wheel bem mais leve) está fora da allowlist de rede deste ambiente —
tentativa de uso resultou em `403 Forbidden` do proxy.

## 2. STab e Mitra: colisão de nome no PyPI

Os pacotes `stab` (v1.2.1) e `mitra` (v1.0.4) existem no PyPI, mas **não
são os modelos do enunciado**:
- `stab`: gerador de sites estáticos.
- `mitra`: biblioteca de álgebra linear (resolução de sistemas lineares).

O Mitra real (foundation model tabular da Amazon) só está disponível via
`autogluon.tabular[mitra]`, que também depende de PyTorch — e carrega uma
árvore de dependências ainda maior (LightGBM, CatBoost, dezenas de
pacotes).

## 3. TabPFN v2, KAN, TabKAN: dependem de PyTorch

Todos os três (`tabpfn`, `pykan`, `tabkan`) existem no PyPI e são de fato
os modelos esperados — mas todos dependem de PyTorch (`torch>=2.0` ou
superior), então ficam bloqueados pelo item 1."""),
    code("""tabela_torch = tabela[tabela["existe_no_pypi"]][["pacote", "papel_esperado", "versao", "depende_de_torch", "resumo"]]
tabela_torch
"""),
    md("""## 4. Recomendação: Kaggle Notebook

Já prevista no planejamento do projeto: o Kaggle Notebook vem com PyTorch
+ GPU gratuita pré-instalados, eliminando o problema de instalação. O
pacote `src/churn_telecom/` é importável diretamente lá — basta subir
`data/telco_customer_churn.csv` como dataset do Kaggle.

**Checklist para quando for rodar lá** (cada item precisa ser
reconferido no próprio Kaggle, já que só a causa raiz local foi isolada
aqui, não a viabilidade completa de cada pacote):
- `pip install tabpfn pykan tabkan` — devem instalar sem problema (GPU já
  disponível).
- Para STab: buscar a implementação de referência real do enunciado (não
  o pacote `stab` do PyPI) — provavelmente um repositório específico, a
  confirmar.
- Para Mitra: testar `pip install "autogluon.tabular[mitra]"` — instalação
  pesada, mas o Kaggle tem mais tempo/recursos disponíveis que este
  ambiente.
"""),
    md("""## 5. Resumo e próximos passos

- Smoke test de instalação concluído para os 5 modelos avançados —
  resultado honesto: nenhum viável aqui, causa raiz documentada e
  reproduzível (`scripts/smoke_test_modelos_avancados.py`).
- Isso não é uma falha de implementação, é uma limitação estrutural do
  ambiente de execução local — a mesma distinção que o enunciado já prevê
  ao sugerir o Kaggle como alternativa para compute pesado.
- Próximo passo real: migrar para o Kaggle Notebook para esta etapa
  específica, usando o pacote `src/churn_telecom/` já pronto e testado
  (etapas anteriores), e trazer os resultados de volta para `results/` quando
  prontos (mesmo padrão model-saver, para o notebook de consolidação final
  — consolidação final — poder comparar tudo sem retreinar).
- Até lá, a melhor referência do projeto continua sendo
  `gb_churn_baseline_oversample` (KS=0,524 no teste, baselines).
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
