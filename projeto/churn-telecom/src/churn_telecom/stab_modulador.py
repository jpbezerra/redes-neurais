"""STab da aula (Modulador Espacial de Canais, sem [CLS]) nas 5 particoes.

Treina duas configuracoes por particao, com o mesmo protocolo da rodada 9
(treino sem copias, log1p, paciencia 30-60 pelo AUROC de validacao):
  - `stab_modulador_espacial`: hiperparametros da melhor busca do STab com [CLS]
    (reports/tables/rodada9_optuna_stab_melhor.json);
  - `stab_modulador_espacial_padrao`: dim=32, depth=2, heads=4 (sem busca).
Resultados em results/avaliacao_5_particoes/rodada9/ (retomavel: pula o que ja existe).

Uso (Kaggle/GPU ou local): python -m churn_telecom.stab_modulador
"""
from __future__ import annotations

import json
from pathlib import Path

from . import rodada8 as r8

RODADA = "rodada9"


def configuracoes(raiz: Path) -> dict[str, dict]:
    melhor = json.loads((raiz / "reports" / "tables" / "rodada9_optuna_stab_melhor.json").read_text(encoding="utf-8"))
    return {"stab_modulador_espacial": {**melhor["params"], "modulador_espacial": True},
            "stab_modulador_espacial_padrao": {"treino": "nat", "transformacao": "log", "patience": 30,
                                               "early_stop_metric": "val_auroc", "modulador_espacial": True}}


def rodar(df, raiz: Path, device: str, seeds=range(5), saida: Path | None = None) -> None:
    """Grava em `saida` (padrao raiz/results); le tambem de raiz/results (retomada)."""
    saida = saida or raiz / "results"
    alg = r8.ALGORITMOS["stab"]
    for s in seeds:
        part = r8.preparar_particao(df, s)
        for nome, hp in configuracoes(raiz).items():
            m = r8.treinar_e_avaliar(nome, alg, hp, part, results_dirs=[saida, raiz / "results"], device=device,
                                     rodada=RODADA, extra={"etapa": "J_stab_modulador_espacial"})
            print(f"[J] {nome} p{s} KS teste={m['metrics']['ks']:.4f}")


if __name__ == "__main__":
    import torch
    from .data import load_raw
    raiz = Path(__file__).resolve().parents[2]
    rodar(load_raw(raiz / "data"), raiz, "cuda" if torch.cuda.is_available() else "cpu")
