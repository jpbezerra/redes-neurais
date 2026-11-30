"""modelos avançados (execucao real) — treina os 5 modelos avancados no Kaggle, onde
PyTorch + GPU ja vem pronto. Roda SO aqui (no Kaggle), nunca no ambiente
local, que nao tem as dependencias (ver smoke test da modelos avançados).

Setup esperado no Kaggle, ANTES de rodar este script:
  1. Subir `src/churn_telecom/` como um Kaggle Dataset (ou "Add utility
     script") e dar `sys.path.insert(0, "/kaggle/input/<nome-do-dataset>")`.
  2. Subir `data/telco_customer_churn.csv` como outro Kaggle Dataset (ou
     reaproveitar o dataset oficial do Kaggle, ajustando DATA_DIR abaixo).
  3. Instalar os pacotes que faltam (o Kaggle ja vem com torch e a maioria
     das libs de ML; os 5 modelos precisam de instalacao extra):
       pip install -q tabpfn pykan tabkan
       pip install -q "autogluon.tabular[mitra]"
     (STab nao precisa de instalacao — e a implementacao propria em
     src/churn_telecom/models/stab.py, ver nota nesse arquivo sobre por
     que nao existe um pacote legitimo com esse nome no PyPI).

Cada modelo roda dentro de um try/except — se um falhar (API diferente do
esperado, pacote desatualizado, etc.), o script continua para os outros e
documenta o erro, em vez de travar tudo. Resultado honesto, mesmo que
parcial.
"""
from __future__ import annotations
import sys
import traceback
from pathlib import Path

# Ajuste este bloco no Kaggle conforme o nome real dos datasets subidos:
ROOT = Path("/kaggle/working")  # onde results/ e reports/ serao escritos
DATA_DIR = Path("/kaggle/input/churn-telecom-data")  # onde telco_customer_churn.csv esta
SRC_DIR = Path("/kaggle/input/churn-telecom-src")  # onde o pacote churn_telecom foi subido
sys.path.insert(0, str(SRC_DIR))

import joblib
import numpy as np
import pandas as pd

from churn_telecom.data import load_raw, split_three_stage, assert_sem_vazamento
from churn_telecom.features import Preprocessor
from churn_telecom.metrics import full_report
from churn_telecom.checkpointing import save_run, load_all_metadata

RESULTS_DIR = ROOT / "results"
SEED = 0


def preparar_dados():
    df = load_raw(DATA_DIR)
    split = split_three_stage(df, seed=SEED)
    assert_sem_vazamento(split)
    df_train, df_val, df_test = df.iloc[split.train_idx], df.iloc[split.val_idx], df.iloc[split.test_idx]
    prep = Preprocessor().fit(df_train)
    X_train, cols = prep.transform(df_train)
    X_val, _ = prep.transform(df_val)
    X_test, _ = prep.transform(df_test)
    y_train = prep.transform_target(df_train)
    y_val = prep.transform_target(df_val)
    y_test = prep.transform_target(df_test)
    return dict(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test, cols=cols)


def roda_stab(d, device):
    from churn_telecom.models.stab import STabHyperparams, treinar_stab, prever_stab
    hp = STabHyperparams(dim=32, depth=2, heads=4, attn_dropout=0.1, ff_dropout=0.1,
                          lr=1e-3, weight_decay=1e-5, batch_size=64, max_epochs=200, patience=10, seed=SEED)
    modelo, historico = treinar_stab(d["X_train"], d["y_train"], d["X_val"], d["y_val"], hp, device=device)
    p_test = prever_stab(modelo, d["X_test"], device=device)
    metricas = full_report(d["y_test"], p_test)

    def salvar(save_dir):
        import torch
        torch.save(modelo.state_dict(), save_dir / "model.pt")

    save_run(RESULTS_DIR, "stab_churn", framework="PyTorch (STab — implementacao propria)",
              hyperparameters=hp.__dict__, metrics=metricas,
              architecture={"dim": hp.dim, "depth": hp.depth, "heads": hp.heads},
              history=historico, notes="modelos avançados — STab (implementacao propria, ver docstring do modulo).",
              save_model_fn=salvar)
    print(f"[stab_churn] KS={metricas['ks']:.4f} | AUROC={metricas['auroc']:.4f}")


def roda_tabpfn(d, device):
    from churn_telecom.models.tabpfn import TabPFNHyperparams, treinar_tabpfn, prever_tabpfn
    hp = TabPFNHyperparams(device=device, n_estimators=8, seed=SEED)
    modelo = treinar_tabpfn(d["X_train"], d["y_train"], hp)
    p_test = prever_tabpfn(modelo, d["X_test"])
    metricas = full_report(d["y_test"], p_test)

    def salvar(save_dir):
        joblib.dump(modelo, save_dir / "model.joblib")

    save_run(RESULTS_DIR, "tabpfn_churn", framework="TabPFN v2", hyperparameters=hp.__dict__,
              metrics=metricas, notes="modelos avançados — TabPFN v2 (in-context learning, sem curva de treino).",
              save_model_fn=salvar)
    print(f"[tabpfn_churn] KS={metricas['ks']:.4f} | AUROC={metricas['auroc']:.4f}")


def roda_kan(d, device):
    from churn_telecom.models.kan import KANHyperparams, treinar_kan, prever_kan
    hp = KANHyperparams(hidden_width=10, grid=5, k=3, lr=1e-3, steps=50, seed=SEED)
    modelo, historico = treinar_kan(d["X_train"], d["y_train"], d["X_val"], d["y_val"], hp, device=device)
    p_test = prever_kan(modelo, d["X_test"], device=device)
    metricas = full_report(d["y_test"], p_test)

    def salvar(save_dir):
        import torch
        torch.save(modelo.state_dict(), save_dir / "model.pt")

    save_run(RESULTS_DIR, "kan_churn", framework="pykan (KAN)", hyperparameters=hp.__dict__,
              metrics=metricas, architecture={"hidden_width": hp.hidden_width, "grid": hp.grid, "k": hp.k},
              notes="modelos avançados — KAN (pykan).", save_model_fn=salvar)
    print(f"[kan_churn] KS={metricas['ks']:.4f} | AUROC={metricas['auroc']:.4f}")


def roda_tabkan(d):
    from churn_telecom.models.tabkan import TabKANHyperparams, treinar_tabkan, prever_tabkan
    hp = TabKANHyperparams(hidden_width=10, grid=5, k=3, lr=1e-3, epochs=100, seed=SEED)
    modelo = treinar_tabkan(d["X_train"], d["y_train"], hp)
    p_test = prever_tabkan(modelo, d["X_test"])
    metricas = full_report(d["y_test"], p_test)

    def salvar(save_dir):
        joblib.dump(modelo, save_dir / "model.joblib")

    save_run(RESULTS_DIR, "tabkan_churn", framework="tabkan", hyperparameters=hp.__dict__,
              metrics=metricas, notes="modelos avançados — TabKAN.", save_model_fn=salvar)
    print(f"[tabkan_churn] KS={metricas['ks']:.4f} | AUROC={metricas['auroc']:.4f}")


def roda_mitra(d):
    from churn_telecom.models.mitra import MitraHyperparams, treinar_mitra, prever_mitra
    hp = MitraHyperparams(time_limit_segundos=600, seed=SEED)
    preditor = treinar_mitra(d["X_train"], d["y_train"], d["cols"], hp)
    p_test = prever_mitra(preditor, d["X_test"], d["cols"])
    metricas = full_report(d["y_test"], p_test)

    def salvar(save_dir):
        preditor.save(path=str(save_dir / "autogluon_predictor"))

    save_run(RESULTS_DIR, "mitra_churn", framework="AutoGluon (extra [mitra])",
              hyperparameters=hp.__dict__, metrics=metricas, notes="modelos avançados — Mitra via AutoGluon.",
              save_model_fn=salvar)
    print(f"[mitra_churn] KS={metricas['ks']:.4f} | AUROC={metricas['auroc']:.4f}")


def main():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    print("preparando dados...")
    d = preparar_dados()

    resultados = {}
    for nome, fn in [
        ("STab", lambda: roda_stab(d, device)),
        ("TabPFN v2", lambda: roda_tabpfn(d, device)),
        ("KAN", lambda: roda_kan(d, device)),
        ("TabKAN", lambda: roda_tabkan(d)),
        ("Mitra", lambda: roda_mitra(d)),
    ]:
        print("\n" + "=" * 70)
        print(f"Treinando: {nome}")
        try:
            fn()
            resultados[nome] = "OK"
        except Exception as e:
            print(f"[{nome}] FALHOU: {e}")
            traceback.print_exc()
            resultados[nome] = f"FALHOU: {e}"

    print("\n" + "=" * 70)
    print("RESUMO DOS MODELOS AVANCADOS")
    for nome, status in resultados.items():
        print(f"  {nome}: {status}")

    print("\nComparacao com todos os resultados anteriores:")
    resumo = load_all_metadata(RESULTS_DIR)
    cols_mostrar = ["model_id", "metrics.ks", "metrics.auroc", "metrics.recall", "metrics.precision"]
    cols_existentes = [c for c in cols_mostrar if c in resumo.columns]
    tabela = resumo[cols_existentes].sort_values("metrics.ks", ascending=False)
    print(tabela.to_string(index=False))

    out_tables = ROOT / "reports" / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(out_tables / "modelos_avancados_resumo_kaggle.csv", index=False)
    pd.DataFrame([{"modelo": k, "status": v} for k, v in resultados.items()]).to_csv(
        out_tables / "modelos_avancados_status_execucao_kaggle.csv", index=False)


if __name__ == "__main__":
    main()
