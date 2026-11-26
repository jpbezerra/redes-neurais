"""Mitra (Amazon, via AutoGluon) nas 5 particoes, contexto SEM duplicatas.

Ate agora o Mitra so tinha a particao 0 (KS 0,5332 sem duplicatas). Aqui roda
as 5, com o protocolo dos demais modelos (mesmas particoes, teste usado uma vez),
gravando `mitra_sem_copias` em results/avaliacao_5_particoes/rodada9/. O KS nao
depende do prior, entao nao ha correcao de prior. O preditor nao e salvo (~290 MB).
Precisa de GPU e `pip install "autogluon.tabular[mitra]"` (Kaggle). Retomavel.

Uso: python -m churn_telecom.mitra_particoes
"""
from __future__ import annotations

from pathlib import Path

from . import rodada8 as r8

RODADA, NOME = "rodada9", "mitra_sem_copias"


def rodar(df, raiz: Path, device: str, seeds=range(5), saida: Path | None = None, segundos: int = 900) -> None:
    from .models.mitra import MitraHyperparams, prever_mitra, treinar_mitra
    saida = saida or raiz / "results"
    for s in seeds:
        if (r8.pasta_de(saida, NOME, s, RODADA) / "metadata.json").exists() or \
                (r8.pasta_de(raiz / "results", NOME, s, RODADA) / "metadata.json").exists():
            continue
        part = r8.preparar_particao(df, s)
        X, cols = part.dados("neural", "nenhuma"), part.colunas[("neural", "nenhuma")]
        hp = MitraHyperparams(time_limit_segundos=segundos, num_gpus=1 if device == "cuda" else 0, seed=s)
        pred = treinar_mitra(X["nat"], part.y["nat"], cols, hp, path=f"/tmp/ag_{NOME}_{s}")
        pv, pt = prever_mitra(pred, X["val"], cols), prever_mitra(pred, X["test"], cols)
        m = r8.registrar(NOME, part, pv, pt, saida, hp={"treino": "nat", "transformacao": "nenhuma", **hp.__dict__},
                         dataset={"algoritmo": "mitra", "familia": "Mitra", "codificacao": "neural",
                                  "transformacao": "nenhuma", "treino": "nat",
                                  "n_linhas_treino": int(len(part.y["nat"]))},
                         paciencia={"sem_epocas": "AutoGluon/Mitra (fine-tuning interno)"},
                         extra={"etapa": "K_mitra_5_particoes"}, rodada=RODADA)
        print(f"[K] {NOME} p{s} KS teste={m['metrics']['ks']:.4f}", flush=True)


if __name__ == "__main__":
    import torch
    from .data import load_raw
    raiz = Path(__file__).resolve().parents[2]
    rodar(load_raw(raiz / "data"), raiz, "cuda" if torch.cuda.is_available() else "cpu")
