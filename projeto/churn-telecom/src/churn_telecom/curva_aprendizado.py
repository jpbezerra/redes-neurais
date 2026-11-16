"""Curva de aprendizado e metricas de uso pratico (lift), nas 5 particoes.

1. Curva de aprendizado: regressao logistica e o MLP vencedor da busca ampla treinados
   com 20%..100% do treino (sem copias) de cada particao; validacao e teste fixos.
   Se o KS ainda sobe com mais dados, mais dados ajudariam; se fica plano, e teto.
2. Lift: a partir das predicoes ja salvas dos modelos oficiais (nao retreina), quantos
   churns cada faixa dos clientes de maior risco captura, contra uma escolha aleatoria.

Uso: python -m churn_telecom.curva_aprendizado   (local, CPU)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import rodada8 as r8
from .metrics import auroc, ks_statistic

FRACOES = (0.2, 0.4, 0.6, 0.8, 1.0)
HP_MLP = dict(n_camadas=2, largura=443, activation="tanh", alpha=0.007871523990905186,
              learning_rate_init=3.79960613836817e-05, batch_size=128)   # rodada9_optuna_mlp_melhor.json
GRADE_C = (0.01, 0.03, 0.1, 0.3, 1.0)
MODELOS_LIFT = {"MLP (busca ampla)": "mlp_busca_ampla", "Regressão logística": "logistica_referencia",
                "KAN (5 sementes)": "kan_busca_ampla_bagging5", "XGBoost (busca ampla)": "xgb_busca_ampla"}
TOPOS = (0.05, 0.10, 0.20, 0.30)


def _logistica(Xtr, ytr, Xva, yva):
    from sklearn.linear_model import LogisticRegression
    melhor = None
    for C in GRADE_C:
        m = LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr)
        a = auroc(yva, m.predict_proba(Xva)[:, 1])
        if melhor is None or a > melhor[0]:
            melhor = (a, m)
    return lambda X: melhor[1].predict_proba(X)[:, 1]


def _mlp(Xtr, ytr, Xva, yva, seed):
    prever, _, _ = r8._mlp(HP_MLP, Xtr, ytr, Xva, yva, seed, None)
    return prever


def curva(df: pd.DataFrame, seeds=range(5)) -> pd.DataFrame:
    linhas = []
    for s in seeds:
        part = r8.preparar_particao(df, s)
        X, y = part.dados("neural", "log"), part.y
        rng = np.random.default_rng(s)
        for frac in FRACOES:
            # amostra estratificada do treino; as fracoes menores sao subconjuntos das maiores
            idx = np.concatenate([np.sort(rng.permutation(np.flatnonzero(y["nat"] == c))[: int(round(frac * np.sum(y["nat"] == c)))])
                                  for c in (0, 1)]) if frac < 1 else np.arange(len(y["nat"]))
            for nome, treinar in (("Regressão logística", lambda a, b, c, d: _logistica(a, b, c, d)),
                                  ("MLP (busca ampla)", lambda a, b, c, d: _mlp(a, b, c, d, s))):
                prever = treinar(X["nat"][idx], y["nat"][idx], X["val"], y["val"])
                p = prever(X["test"])
                linhas.append({"modelo": nome, "particao": s, "fracao_treino": frac, "n_treino": len(idx),
                               "ks": ks_statistic(y["test"], p)["ks"], "auroc": auroc(y["test"], p)})
                print(f"p{s} {frac:.0%} {nome:20s} ks={linhas[-1]['ks']:.4f}", flush=True)
    return pd.DataFrame(linhas)


def lift(df: pd.DataFrame, base: Path, seeds=range(5)) -> pd.DataFrame:
    linhas = []
    for s in seeds:
        yt = r8.preparar_particao(df, s).y["test"]
        for rotulo, nome in MODELOS_LIFT.items():
            pt = np.load(base / "avaliacao_5_particoes" / "rodada9" / f"{nome}_particao{s}" / "predicoes.npz")["p_test"]
            assert len(pt) == len(yt)
            ordem = np.argsort(-pt, kind="stable")
            for topo in TOPOS:
                k = int(round(topo * len(yt)))
                achados = yt[ordem[:k]].sum()
                linhas.append({"modelo": rotulo, "particao": s, "topo": topo, "clientes_contatados": k,
                               "churns_achados": int(achados), "precisao": achados / k,
                               "recall": achados / yt.sum(), "lift": (achados / k) / yt.mean(),
                               "ks": ks_statistic(yt, pt)["ks"]})
    return pd.DataFrame(linhas)


def figuras(cur: pd.DataFrame, lf: pd.DataFrame, destino: Path) -> None:
    import matplotlib.pyplot as plt
    tinta, cores = "#444444", {"MLP (busca ampla)": "#2F6FDE", "Regressão logística": "#9AA3AF"}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for nome, g in cur.groupby("modelo"):
        r = g.groupby("fracao_treino").ks.agg(["mean", "std"])
        n = g.groupby("fracao_treino").n_treino.mean()
        ax.errorbar(n.values, r["mean"].values, yerr=r["std"].values / np.sqrt(5), marker="o", capsize=3,
                    color=cores[nome], label=nome, linewidth=2)
    ax.set_xlabel("clientes no treino (sem cópias)")
    ax.set_ylabel("KS de teste (média de 5 partições)")
    ax.set_title("Curva de aprendizado: KS com mais dados de treino (barras = erro padrão)", fontsize=10)
    ax.legend(frameon=False)
    for e in ("top", "right"):
        ax.spines[e].set_visible(False)
    fig.tight_layout()
    fig.savefig(destino / "curva_aprendizado_ks.png", dpi=150)
    plt.close(fig)

    m = lf[lf.modelo == "MLP (busca ampla)"].groupby("topo")[["recall", "lift"]].mean()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(m))
    ax.bar(x, m.recall * 100, color="#2F6FDE", width=0.55, label="churns achados pelo modelo")
    ax.bar(x, np.array(TOPOS) * 100, color="#9AA3AF", width=0.25, label="escolha aleatória")
    for i, (r, l) in enumerate(zip(m.recall, m.lift)):
        ax.text(i, r * 100 + 1.5, f"{r:.0%}\n(lift {l:.1f}×)", ha="center", fontsize=9, color=tinta)
    ax.set_xticks(x, [f"top {t:.0%}" for t in TOPOS])
    ax.set_ylabel("% dos churns do teste")
    ax.set_ylim(0, 100)
    ax.set_title("MLP: % dos churns encontrados contatando só os clientes de maior risco", fontsize=10)
    ax.legend(frameon=False, loc="upper left")
    for e in ("top", "right"):
        ax.spines[e].set_visible(False)
    fig.tight_layout()
    fig.savefig(destino / "lift_por_faixa_de_risco.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    from .data import load_raw
    raiz = Path(__file__).resolve().parents[2]
    df = load_raw(raiz / "data")
    tab, fig = raiz / "reports" / "tables", raiz / "reports" / "figures"

    lf = lift(df, raiz / "results")
    # sanidade: o KS recalculado das predicoes salvas bate com o registrado (mlp 0,5436, logistica 0,5400)
    ks_med = lf.drop_duplicates(["modelo", "particao"]).groupby("modelo").ks.mean()
    assert abs(ks_med["MLP (busca ampla)"] - 0.5436) < 1e-3 and abs(ks_med["Regressão logística"] - 0.5400) < 1e-3, ks_med
    lf.to_csv(tab / "lift_por_particao.csv", index=False)
    resumo_lift = lf.groupby(["modelo", "topo"])[["clientes_contatados", "churns_achados", "precisao", "recall", "lift"]].mean().round(3)
    resumo_lift.to_csv(tab / "lift_resumo.csv")
    print(resumo_lift.to_string())

    cur = curva(df)
    cur.to_csv(tab / "curva_aprendizado_por_particao.csv", index=False)
    resumo = cur.groupby(["modelo", "fracao_treino"]).agg(n_treino=("n_treino", "mean"), ks=("ks", "mean"),
                                                           ks_std=("ks", "std"), auroc=("auroc", "mean")).round(4)
    resumo.to_csv(tab / "curva_aprendizado_resumo.csv")
    print(resumo.to_string())
    # ganho pareado de 80% -> 100% do treino (inclinacao no fim da curva)
    from scipy import stats
    for nome, g in cur.groupby("modelo"):
        d = (g[g.fracao_treino == 1.0].set_index("particao").ks - g[g.fracao_treino == 0.8].set_index("particao").ks)
        h = stats.t.ppf(0.975, 4) * d.std(ddof=1) / np.sqrt(len(d))
        print(f"{nome}: 80%->100% delta {d.mean():+.4f} IC95 [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}]")
    figuras(cur, lf, fig)
