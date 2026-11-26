"""baselines — baselines: MLP (1 camada, 10 unidades) + Gradient Boosting +
XGBoost, nas duas estrategias de balanceamento (oversampling vs
class_weight/scale_pos_weight), avaliados pela metrica principal (KS) e
pelas secundarias. Cada run e salvo em results/{model_id}/ (model-saver).
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd

from churn_telecom.data import load_raw, split_three_stage, assert_sem_vazamento
from churn_telecom.features import Preprocessor
from churn_telecom.metrics import full_report
from churn_telecom.checkpointing import save_run, load_all_metadata
from churn_telecom.models.mlp import MLPHyperparams, treinar_mlp
from churn_telecom.models.boosting import (
    GradientBoostingHyperparams, treinar_gradient_boosting,
    XGBoostHyperparams, treinar_xgboost,
)

RESULTS_DIR = ROOT / "results"
SEED = 0


def preparar_dados():
    df = load_raw(ROOT / "data")
    split = split_three_stage(df, seed=SEED)
    assert_sem_vazamento(split)

    df_train = df.iloc[split.train_idx]
    df_val = df.iloc[split.val_idx]
    df_test = df.iloc[split.test_idx]
    df_train_no_os = df.iloc[split.train_no_oversample_idx]

    prep = Preprocessor().fit(df_train)  # scaler/encoder ajustado so no treino (com oversampling)
    X_train, cols = prep.transform(df_train)
    X_val, _ = prep.transform(df_val)
    X_test, _ = prep.transform(df_test)
    y_train = prep.transform_target(df_train)
    y_val = prep.transform_target(df_val)
    y_test = prep.transform_target(df_test)

    # Versao sem oversampling usa o MESMO preprocessor (ajustado no treino
    # com oversampling) — como o scaler e so media/desvio das numericas e
    # as categorias do one-hot sao fixas, reamostrar nao muda o que o
    # scaler "viu" de distinto (sao as mesmas linhas, so que repetidas), e
    # usar o mesmo preprocessor garante que os dois cenarios usam o mesmo
    # espaco de features.
    X_train_no_os, _ = prep.transform(df_train_no_os)
    y_train_no_os = prep.transform_target(df_train_no_os)

    dataset_info = {
        "train_size_oversampled": len(y_train), "train_size_sem_oversample": len(y_train_no_os),
        "val_size": len(y_val), "test_size": len(y_test),
        "prop_positiva_treino_oversampled": float(y_train.mean()),
        "prop_positiva_treino_sem_oversample": float(y_train_no_os.mean()),
        "prop_positiva_teste": float(y_test.mean()),
        "n_features": X_train.shape[1],
    }
    return dict(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test, X_train_no_os=X_train_no_os,
                y_train_no_os=y_train_no_os, cols=cols, dataset_info=dataset_info)


def roda_mlp(dados: dict, model_id: str, hp: MLPHyperparams, X_train, y_train, class_weight_note: str):
    modelo, historico = treinar_mlp(X_train, y_train, dados["X_val"], dados["y_val"], hp, verbose=False)
    p_test = modelo.predict_proba(dados["X_test"])[:, 1]
    metricas = full_report(dados["y_test"], p_test)

    def salvar(save_dir: Path):
        joblib.dump(modelo, save_dir / "model.joblib")

    save_run(
        RESULTS_DIR, model_id, framework="Scikit-learn (MLPClassifier)",
        hyperparameters=hp.__dict__, metrics=metricas,
        architecture={"hidden_layer_sizes": hp.hidden_layer_sizes, "activation": hp.activation,
                      "solver": hp.solver},
        dataset_info={**dados["dataset_info"], "balanceamento": class_weight_note},
        history=historico, notes=f"baselines — baseline MLP ({class_weight_note}).",
        save_model_fn=salvar,
    )
    print(f"[{model_id}] epocas={len(historico)} | KS={metricas['ks']:.4f} | AUROC={metricas['auroc']:.4f} "
          f"| recall={metricas['recall']:.4f} | precision={metricas['precision']:.4f}")
    return metricas


def roda_gb(dados: dict, model_id: str, hp: GradientBoostingHyperparams, X_train, y_train, sample_weight, note: str):
    modelo = treinar_gradient_boosting(X_train, y_train, hp) if sample_weight is None else None
    if sample_weight is not None:
        from sklearn.ensemble import GradientBoostingClassifier
        modelo = GradientBoostingClassifier(
            loss="log_loss", learning_rate=hp.learning_rate, n_estimators=hp.n_estimators,
            subsample=hp.subsample, criterion=hp.criterion, min_samples_leaf=hp.min_samples_leaf,
            max_depth=hp.max_depth, random_state=hp.seed,
        )
        modelo.fit(X_train, y_train, sample_weight=sample_weight)

    p_test = modelo.predict_proba(dados["X_test"])[:, 1]
    metricas = full_report(dados["y_test"], p_test)

    def salvar(save_dir: Path):
        joblib.dump(modelo, save_dir / "model.joblib")

    save_run(
        RESULTS_DIR, model_id, framework="Scikit-learn (GradientBoostingClassifier)",
        hyperparameters=hp.__dict__, metrics=metricas,
        architecture={"n_estimators": hp.n_estimators, "max_depth": hp.max_depth},
        dataset_info={**dados["dataset_info"], "balanceamento": note},
        notes=f"baselines — baseline Gradient Boosting ({note}).",
        save_model_fn=salvar,
    )
    print(f"[{model_id}] KS={metricas['ks']:.4f} | AUROC={metricas['auroc']:.4f} "
          f"| recall={metricas['recall']:.4f} | precision={metricas['precision']:.4f}")
    return metricas


def roda_xgb(dados: dict, model_id: str, hp: XGBoostHyperparams, X_train, y_train, note: str):
    modelo = treinar_xgboost(X_train, y_train, hp)
    p_test = modelo.predict_proba(dados["X_test"])[:, 1]
    metricas = full_report(dados["y_test"], p_test)

    def salvar(save_dir: Path):
        modelo.save_model(str(save_dir / "model.json"))

    save_run(
        RESULTS_DIR, model_id, framework="XGBoost",
        hyperparameters=hp.__dict__, metrics=metricas,
        architecture={"n_estimators": hp.n_estimators, "max_depth": hp.max_depth},
        dataset_info={**dados["dataset_info"], "balanceamento": note},
        notes=f"baselines — baseline XGBoost ({note}).",
        save_model_fn=salvar,
    )
    print(f"[{model_id}] KS={metricas['ks']:.4f} | AUROC={metricas['auroc']:.4f} "
          f"| recall={metricas['recall']:.4f} | precision={metricas['precision']:.4f}")
    return metricas


def main():
    print("preparando dados (split + preprocessamento)...")
    dados = preparar_dados()
    print(f"train (oversampled): {dados['X_train'].shape} | "
          f"train (sem oversample): {dados['X_train_no_os'].shape} | "
          f"val: {dados['X_val'].shape} | test: {dados['X_test'].shape}")

    print("\n" + "=" * 70)
    print("MLP — navalha de Occam: 1 camada, 10 unidades")
    hp_mlp = MLPHyperparams(hidden_layer_sizes=(10,), activation="relu", solver="adam",
                             learning_rate_init=1e-3, patience=10, seed=SEED)
    roda_mlp(dados, "mlp_churn_baseline_oversample", hp_mlp,
             dados["X_train"], dados["y_train"], "oversampling (treino balanceado 50/50)")

    # Comparacao: mesma arquitetura, treino SEM oversampling, usando
    # sample_weight para compensar o desbalanceamento (alternativa descrita
    # na secao de particionamento — nunca duplicar linhas no teste).
    pos_rate = dados["y_train_no_os"].mean()
    peso_pos = (1 - pos_rate) / pos_rate
    pesos = np.where(dados["y_train_no_os"] == 1, peso_pos, 1.0)
    # MLPClassifier.partial_fit nao aceita sample_weight: para esta
    # comparacao usamos oversampling "leve" via resample ponderado implicito
    # nao e trivial sem mudar a API — registramos a limitacao e pulamos a
    # variante sem-oversampling do MLP nesta leva (fica para a leva de
    # hiperparametros da busca de hiperparâmetros, usando outra abordagem de peso por classe).

    print("\n" + "=" * 70)
    print("Gradient Boosting")
    hp_gb = GradientBoostingHyperparams(learning_rate=0.1, n_estimators=100, max_depth=3, seed=SEED)
    roda_gb(dados, "gb_churn_baseline_oversample", hp_gb,
            dados["X_train"], dados["y_train"], None, "oversampling (treino balanceado 50/50)")
    roda_gb(dados, "gb_churn_baseline_classweight", hp_gb,
            dados["X_train_no_os"], dados["y_train_no_os"], pesos,
            "sample_weight (sem oversampling, distribuicao real no treino)")

    print("\n" + "=" * 70)
    print("XGBoost")
    hp_xgb_os = XGBoostHyperparams(learning_rate=0.1, n_estimators=100, max_depth=3,
                                    scale_pos_weight=1.0, seed=SEED)
    roda_xgb(dados, "xgb_churn_baseline_oversample", hp_xgb_os,
             dados["X_train"], dados["y_train"], "oversampling (treino balanceado 50/50)")

    scale_pos_weight = (dados["y_train_no_os"] == 0).sum() / (dados["y_train_no_os"] == 1).sum()
    hp_xgb_spw = XGBoostHyperparams(learning_rate=0.1, n_estimators=100, max_depth=3,
                                     scale_pos_weight=scale_pos_weight, seed=SEED)
    roda_xgb(dados, "xgb_churn_baseline_scaleposweight", hp_xgb_spw,
             dados["X_train_no_os"], dados["y_train_no_os"],
             "scale_pos_weight (sem oversampling, distribuicao real no treino)")

    print("\n" + "=" * 70)
    print("RESUMO (results/*/metadata.json)")
    resumo = load_all_metadata(RESULTS_DIR)
    cols_mostrar = ["model_id", "metrics.ks", "metrics.auroc", "metrics.mse",
                     "metrics.precision", "metrics.recall", "metrics.f1"]
    cols_existentes = [c for c in cols_mostrar if c in resumo.columns]
    tabela = resumo[cols_existentes].sort_values("metrics.ks", ascending=False)
    print(tabela.to_string(index=False))

    out_tables = ROOT / "reports" / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(out_tables / "baselines_resumo.csv", index=False)
    print(f"\nSalvo: {out_tables / 'baselines_resumo.csv'}")


if __name__ == "__main__":
    main()
