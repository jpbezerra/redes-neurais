"""engenharia de features — engenharia de features: testa cada feature derivada ISOLADA
(nunca em lote) contra o baseline, registrando o efeito antes/depois na
VALIDACAO (nunca no teste) — disciplina evolutiva exigida pelo enunciado.

Usa Gradient Boosting com os hiperparametros padrao da baselines (foi o
baseline mais estavel) como "sonda" de avaliacao rapida para cada variante
de features. So a combinacao vencedora (se houver) e re-treinada e
reportada no TESTE, uma unica vez, no final.
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from churn_telecom.data import load_raw, split_three_stage, assert_sem_vazamento
from churn_telecom.features import Preprocessor, FEATURES_DERIVADAS_DISPONIVEIS
from churn_telecom.metrics import full_report, ks_statistic
from churn_telecom.checkpointing import save_run, load_all_metadata

RESULTS_DIR = ROOT / "results"
SEED = 0

# Mesmos hiperparametros do baseline gb_churn_baseline_oversample (baselines) —
# mantidos fixos para isolar o efeito das features, nao confundir com
# tuning de hiperparametro (isso ja foi feito, honestamente sem ganho, na
# busca de hiperparâmetros).
HP_GB = dict(loss="log_loss", learning_rate=0.1, n_estimators=100, subsample=1.0,
             criterion="friedman_mse", min_samples_leaf=1, max_depth=3, random_state=SEED)


def avalia_variante(df_train, df_val, extra_features: tuple[str, ...]) -> float:
    prep = Preprocessor(extra_features=extra_features).fit(df_train)
    X_train, _ = prep.transform(df_train)
    X_val, _ = prep.transform(df_val)
    y_train = prep.transform_target(df_train)
    y_val = prep.transform_target(df_val)

    modelo = GradientBoostingClassifier(**HP_GB)
    modelo.fit(X_train, y_train)
    p_val = modelo.predict_proba(X_val)[:, 1]
    return ks_statistic(y_val, p_val)["ks"]


def main():
    df = load_raw(ROOT / "data")
    split = split_three_stage(df, seed=SEED)
    assert_sem_vazamento(split)
    df_train, df_val, df_test = df.iloc[split.train_idx], df.iloc[split.val_idx], df.iloc[split.test_idx]

    print("Baseline (sem features derivadas) — KS na validacao:")
    ks_baseline = avalia_variante(df_train, df_val, ())
    print(f"  KS(val) = {ks_baseline:.4f}\n")

    linhas = [{"variante": "baseline (sem features derivadas)", "features": "()", "ks_val": ks_baseline,
               "ganho_sobre_baseline": 0.0}]

    print("Testando cada feature ISOLADA:")
    ganhos = {}
    for feat in FEATURES_DERIVADAS_DISPONIVEIS:
        ks_feat = avalia_variante(df_train, df_val, (feat,))
        ganho = ks_feat - ks_baseline
        ganhos[feat] = ganho
        print(f"  + {feat:<25} KS(val) = {ks_feat:.4f}  (ganho = {ganho:+.4f})")
        linhas.append({"variante": f"+ {feat}", "features": f"('{feat}',)", "ks_val": ks_feat,
                        "ganho_sobre_baseline": ganho})

    # Combina so as features com ganho POSITIVO sobre o baseline (decisao
    # documentada, nao arbitraria) — se nenhuma ganhar, a combinacao fica
    # vazia e o resultado final e identico ao baseline (resultado negativo
    # honesto, nao forcado).
    vencedoras = tuple(f for f, g in ganhos.items() if g > 0)
    print(f"\nFeatures com ganho positivo isolado: {vencedoras or '(nenhuma)'}")

    if vencedoras:
        ks_combo = avalia_variante(df_train, df_val, vencedoras)
        print(f"Combinacao das vencedoras — KS(val) = {ks_combo:.4f} "
              f"(ganho sobre baseline = {ks_combo - ks_baseline:+.4f})")
        linhas.append({"variante": f"combinacao vencedoras {vencedoras}", "features": str(vencedoras),
                        "ks_val": ks_combo, "ganho_sobre_baseline": ks_combo - ks_baseline})
        features_finais = vencedoras if ks_combo > ks_baseline else ()
    else:
        features_finais = ()

    print(f"\nFeatures finais escolhidas para o teste: {features_finais or '(nenhuma — baseline vence)'}")

    # --- avaliacao final no TESTE, uma unica vez ---
    prep_final = Preprocessor(extra_features=features_finais).fit(df_train)
    X_train, cols = prep_final.transform(df_train)
    X_test, _ = prep_final.transform(df_test)
    y_train = prep_final.transform_target(df_train)
    y_test = prep_final.transform_target(df_test)

    modelo_final = GradientBoostingClassifier(**HP_GB)
    modelo_final.fit(X_train, y_train)
    p_test = modelo_final.predict_proba(X_test)[:, 1]
    metricas = full_report(y_test, p_test)

    model_id = "gb_churn_features_charges_per_tenure" if features_finais else "gb_churn_sem_ganho_features"

    def salvar(save_dir: Path):
        joblib.dump(modelo_final, save_dir / "model.joblib")

    save_run(
        RESULTS_DIR, model_id, framework="Scikit-learn (GradientBoostingClassifier)",
        hyperparameters=HP_GB, metrics=metricas,
        architecture={"n_estimators": HP_GB["n_estimators"], "max_depth": HP_GB["max_depth"]},
        dataset_info={"features_derivadas_testadas": FEATURES_DERIVADAS_DISPONIVEIS,
                       "features_derivadas_escolhidas": features_finais, "n_features_final": X_train.shape[1]},
        notes=("engenharia de features — engenharia de features: " +
               (f"combinacao vencedora {features_finais} adicionada ao baseline GB."
                if features_finais else
                "nenhuma feature derivada testada superou o baseline na validacao; resultado negativo honesto.")),
        save_model_fn=salvar,
    )
    print(f"\n[{model_id}] KS(teste)={metricas['ks']:.4f} | AUROC(teste)={metricas['auroc']:.4f} "
          f"| n_features={X_train.shape[1]}")

    out_tables = ROOT / "reports" / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas).to_csv(out_tables / "engenharia_features_efeito.csv", index=False)
    print(f"Salvo: {out_tables / 'engenharia_features_efeito.csv'}")

    print("\nComparacao com os runs anteriores:")
    resumo = load_all_metadata(RESULTS_DIR)
    cols_mostrar = ["model_id", "metrics.ks", "metrics.auroc", "metrics.recall", "metrics.precision"]
    cols_existentes = [c for c in cols_mostrar if c in resumo.columns]
    tabela = resumo[cols_existentes].sort_values("metrics.ks", ascending=False)
    print(tabela.to_string(index=False))
    tabela.to_csv(out_tables / "engenharia_features_resumo_comparacao.csv", index=False)


if __name__ == "__main__":
    main()
