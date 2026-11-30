"""busca de hiperparâmetros — busca de hiperparametros via Optuna, em levas sucessivas, para
MLP e Gradient Boosting (os dois baselines que ja deram resultado estavel
na baselines). A busca otimiza KS na VALIDACAO — o teste so e tocado uma vez,
no final, para reportar a metrica honesta do modelo vencedor.

Cada leva e salva como um estudo Optuna separado (SQLite em results/) para
poder ser retomada/inspecionada depois, e o modelo final de cada leva e
salvo no padrao model-saver de costume.
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from churn_telecom.data import load_raw, split_three_stage, assert_sem_vazamento
from churn_telecom.features import Preprocessor
from churn_telecom.metrics import full_report, ks_statistic
from churn_telecom.checkpointing import save_run, load_all_metadata
from churn_telecom.models.mlp import MLPHyperparams, treinar_mlp

RESULTS_DIR = ROOT / "results"
SEED = 0

# Nota de ambiente: o storage SQLite do Optuna falha com "disk I/O error"
# quando o arquivo .db fica num drive de rede montado (caso da pasta do
# usuario aqui) — SQLite exige locking de arquivo que esses mounts nao
# suportam bem. Em vez de lutar contra isso, cada estudo roda em memoria
# (storage=None) e os trials sao persistidos manualmente em CSV
# (reports/tables/busca_hiperparametros_trials_*.csv) — suficiente para inspecionar e
# comparar levas depois, sem depender de retomar o estudo via SQLite.

optuna.logging.set_verbosity(optuna.logging.WARNING)


def preparar_dados():
    df = load_raw(ROOT / "data")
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
    return X_train, y_train, X_val, y_val, X_test, y_test, cols


# ---------------------------------------------------------------------
# Leva 1: MLP — espaco de busca em torno do baseline da baselines (1 camada,
# 10 unidades) + a possibilidade de 2 camadas / mais unidades, se o
# Optuna achar que vale a pena.
# ---------------------------------------------------------------------
def objetivo_mlp(trial: optuna.Trial, X_train, y_train, X_val, y_val) -> float:
    n_camadas = trial.suggest_categorical("n_camadas", [1, 2])
    n_unidades = trial.suggest_categorical("n_unidades", [10, 20, 40])
    hidden = (n_unidades,) if n_camadas == 1 else (n_unidades, max(n_unidades // 2, 5))

    hp = MLPHyperparams(
        hidden_layer_sizes=hidden,
        activation=trial.suggest_categorical("activation", ["relu", "tanh", "logistic"]),
        solver=trial.suggest_categorical("solver", ["adam", "sgd"]),
        learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-1, log=True),
        alpha=trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
        batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]),
        max_epochs=500,  # teto bem menor que os 10.000 de producao, so para a busca caber no tempo
        patience=10,
        loss_metric=trial.suggest_categorical("loss_metric", ["cross_entropy", "mse"]),
        seed=SEED,
    )
    modelo, _ = treinar_mlp(X_train, y_train, X_val, y_val, hp, verbose=False)
    p_val = modelo.predict_proba(X_val)[:, 1]
    return ks_statistic(y_val, p_val)["ks"]


# ---------------------------------------------------------------------
# Leva 1: Gradient Boosting — espaco de busca conforme a tabela de
# hiperparametros do enunciado (learning_rate, n_estimators, subsample,
# min_samples_leaf, max_depth).
# ---------------------------------------------------------------------
def objetivo_gb(trial: optuna.Trial, X_train, y_train, X_val, y_val) -> float:
    modelo = GradientBoostingClassifier(
        loss="log_loss",
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        n_estimators=trial.suggest_int("n_estimators", 50, 250),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        criterion="friedman_mse",
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 50),
        max_depth=trial.suggest_int("max_depth", 2, 5),
        random_state=SEED,
    )
    modelo.fit(X_train, y_train)
    p_val = modelo.predict_proba(X_val)[:, 1]
    return ks_statistic(y_val, p_val)["ks"]


def roda_leva_mlp(X_train, y_train, X_val, y_val, X_test, y_test, n_trials: int, leva: int):
    study = optuna.create_study(study_name=f"mlp_leva{leva}", direction="maximize")
    study.optimize(lambda t: objetivo_mlp(t, X_train, y_train, X_val, y_val), n_trials=n_trials, show_progress_bar=False)
    study.trials_dataframe().to_csv(ROOT / "reports" / "tables" / f"busca_hiperparametros_trials_mlp_leva{leva}.csv", index=False)

    print(f"\n[MLP leva {leva}] melhor KS (val) = {study.best_value:.4f}", flush=True)
    print(f"  params: {study.best_params}", flush=True)

    bp = study.best_params
    n_unidades = bp["n_unidades"]
    hidden = (n_unidades,) if bp["n_camadas"] == 1 else (n_unidades, max(n_unidades // 2, 5))
    hp_final = MLPHyperparams(
        hidden_layer_sizes=hidden, activation=bp["activation"], solver=bp["solver"],
        learning_rate_init=bp["learning_rate_init"], alpha=bp["alpha"], batch_size=bp["batch_size"],
        max_epochs=10_000, patience=10, loss_metric=bp["loss_metric"], seed=SEED,
    )
    modelo_final, historico = treinar_mlp(X_train, y_train, X_val, y_val, hp_final, verbose=False)
    p_test = modelo_final.predict_proba(X_test)[:, 1]
    metricas = full_report(y_test, p_test)

    model_id = f"mlp_churn_optuna_{n_trials}trials_ks_validacao"

    def salvar(save_dir: Path):
        joblib.dump(modelo_final, save_dir / "model.joblib")

    save_run(
        RESULTS_DIR, model_id, framework="Scikit-learn (MLPClassifier) + Optuna",
        hyperparameters=hp_final.__dict__, metrics=metricas,
        architecture={"hidden_layer_sizes": hp_final.hidden_layer_sizes, "activation": hp_final.activation},
        dataset_info={"n_trials_optuna": n_trials, "best_val_ks": study.best_value},
        history=historico,
        notes=f"busca de hiperparâmetros — busca Optuna para MLP ({n_trials} trials, otimizado por KS na validacao).",
        save_model_fn=salvar,
    )
    print(f"[{model_id}] epocas_treino_final={len(historico)} | KS(teste)={metricas['ks']:.4f} | "
          f"AUROC(teste)={metricas['auroc']:.4f}")
    return study, metricas


def roda_leva_gb(X_train, y_train, X_val, y_val, X_test, y_test, n_trials: int, leva: int):
    study = optuna.create_study(study_name=f"gb_leva{leva}", direction="maximize")
    study.optimize(lambda t: objetivo_gb(t, X_train, y_train, X_val, y_val), n_trials=n_trials, show_progress_bar=False)
    study.trials_dataframe().to_csv(ROOT / "reports" / "tables" / f"busca_hiperparametros_trials_gb_leva{leva}.csv", index=False)

    print(f"\n[GB leva {leva}] melhor KS (val) = {study.best_value:.4f}", flush=True)
    print(f"  params: {study.best_params}", flush=True)

    bp = study.best_params
    modelo_final = GradientBoostingClassifier(
        loss="log_loss", learning_rate=bp["learning_rate"], n_estimators=bp["n_estimators"],
        subsample=bp["subsample"], criterion="friedman_mse", min_samples_leaf=bp["min_samples_leaf"],
        max_depth=bp["max_depth"], random_state=SEED,
    )
    modelo_final.fit(X_train, y_train)
    p_test = modelo_final.predict_proba(X_test)[:, 1]
    metricas = full_report(y_test, p_test)

    model_id = f"gb_churn_optuna_{n_trials}trials_ks_validacao"

    def salvar(save_dir: Path):
        joblib.dump(modelo_final, save_dir / "model.joblib")

    save_run(
        RESULTS_DIR, model_id, framework="Scikit-learn (GradientBoostingClassifier) + Optuna",
        hyperparameters=bp, metrics=metricas,
        architecture={"n_estimators": bp["n_estimators"], "max_depth": bp["max_depth"]},
        dataset_info={"n_trials_optuna": n_trials, "best_val_ks": study.best_value},
        notes=f"busca de hiperparâmetros — busca Optuna para Gradient Boosting ({n_trials} trials, otimizado por KS na validacao).",
        save_model_fn=salvar,
    )
    print(f"[{model_id}] KS(teste)={metricas['ks']:.4f} | AUROC(teste)={metricas['auroc']:.4f}", flush=True)
    return study, metricas


def main():
    alvo = sys.argv[1] if len(sys.argv) > 1 else "ambos"
    n_trials = int(sys.argv[2]) if len(sys.argv) > 2 else 20

    print("preparando dados...", flush=True)
    X_train, y_train, X_val, y_val, X_test, y_test, cols = preparar_dados()

    if alvo in ("mlp", "ambos"):
        print("\n" + "=" * 70, flush=True)
        print(f"LEVA 1 — MLP ({n_trials} trials, espaco em torno do baseline da baselines)", flush=True)
        roda_leva_mlp(X_train, y_train, X_val, y_val, X_test, y_test, n_trials=n_trials, leva=1)

    if alvo in ("gb", "ambos"):
        print("\n" + "=" * 70, flush=True)
        print(f"LEVA 1 — Gradient Boosting ({n_trials} trials, espaco da tabela do enunciado)", flush=True)
        roda_leva_gb(X_train, y_train, X_val, y_val, X_test, y_test, n_trials=n_trials, leva=1)

    print("\n" + "=" * 70, flush=True)
    print("RESUMO — comparacao com os baselines da baselines", flush=True)
    resumo = load_all_metadata(RESULTS_DIR)
    cols_mostrar = ["model_id", "metrics.ks", "metrics.auroc", "metrics.recall", "metrics.precision"]
    cols_existentes = [c for c in cols_mostrar if c in resumo.columns]
    tabela = resumo[cols_existentes].sort_values("metrics.ks", ascending=False)
    print(tabela.to_string(index=False), flush=True)

    out_tables = ROOT / "reports" / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(out_tables / "busca_hiperparametros_resumo.csv", index=False)
    print(f"\nSalvo: {out_tables / 'busca_hiperparametros_resumo.csv'}", flush=True)


if __name__ == "__main__":
    main()
