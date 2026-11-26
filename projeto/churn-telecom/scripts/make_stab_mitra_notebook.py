"""Gera notebooks/09_stab_modulador_mitra_kaggle.ipynb (roda no Kaggle, GPU).
Etapa J: STab da aula (Modulador Espacial) nas 5 particoes. Etapa K: Mitra nas 5 particoes."""
import json
from pathlib import Path

from make_rodada8_notebooks import SALVAR, SETUP, code, md, nb

RAIZ = Path(__file__).resolve().parents[1]
BRANCH_RES = "results/churn-stab-modulador-mitra"

setup = (SETUP.replace("results/churn-rodada9-busca-ampla", BRANCH_RES)
         .replace('for p in (f"{SUBPATH}/results/avaliacao_5_particoes/rodada8", f"{SUBPATH}/results/avaliacao_5_particoes/rodada9",',
                  'for p in (f"{SUBPATH}/results/avaliacao_5_particoes/rodada9",'))
salvar = (SALVAR.replace("results_rodada8", "results_stab_mitra")
          .replace("results: rodadas 8-9 (paciencia, busca ampla) — Kaggle", "results: STab modulador espacial + Mitra 5 particoes — Kaggle"))

CELULAS = [
    md("""# STab da aula (Modulador Espacial) e Mitra nas 5 partições

- **Etapa J:** STab como na aula do professor (sem `[CLS]`, Modulador Espacial de Canais, tokens achatados), 2 configurações × 5 partições. Compara com o STab com `[CLS]` (`stab_busca_ampla`) e com o MLP campeão.
- **Etapa K:** Mitra (AutoGluon) nas 5 partições, contexto sem duplicatas (antes só a partição 0).

Retomável: se a sessão cair, rode de novo; o que já está em `results/` é pulado. Ligue **GPU** nas configurações do Kaggle."""),
    code(setup),
    code("""import time, torch
import pandas as pd
from churn_telecom.data import load_raw
from churn_telecom import rodada8 as r8
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
df = load_raw(PROJECT_ROOT / "data")
BASES = [RESULTS_DIR, RESULTS_REPO]
FALHAS = {}"""),
    md("## Etapa J — STab com Modulador Espacial"),
    code("""from churn_telecom import stab_modulador as sm
try:
    sm.rodar(df, PROJECT_ROOT, device, saida=RESULTS_DIR)
except Exception as e:
    import traceback; traceback.print_exc(); FALHAS["J"] = f"{type(e).__name__}: {e}\""""),
    md("## Etapa K — Mitra nas 5 partições\n\nInstala `autogluon.tabular[mitra]` só agora (pesado, pode mexer em versões; o STab já terminou)."),
    code("""RODAR_MITRA = True
if RODAR_MITRA:
    !pip install -q "autogluon.tabular[mitra]"
    from churn_telecom import mitra_particoes as mp
    try:
        mp.rodar(df, PROJECT_ROOT, device, saida=RESULTS_DIR)
    except Exception as e:
        import traceback; traceback.print_exc(); FALHAS["K"] = f"{type(e).__name__}: {e}\""""),
    md("## Resumo e testes pareados\n\n`veredito = ruido` quando o IC 95% da diferença de KS cruza zero."),
    code("""longo = r8.carregar(BASES, "rodada9")
novos = [n for n in longo.modelo.unique() if n.startswith(("stab_modulador", "mitra_sem_copias"))]
ref = ["mlp_busca_ampla", "stab_busca_ampla", "logistica_referencia"]
print(longo[longo.modelo.isin(novos + ref)].groupby("modelo").ks.agg(["mean", "std", "count"]).round(4))
comp = pd.DataFrame([r8.comparar_pareado(longo, n, r) for n in novos for r in ref]).round(4)
print(comp.to_string())
comp.to_csv(TABLES_DIR / "rodada9_stab_modulador_mitra_comparacoes.csv", index=False)
print("falhas:", FALHAS)"""),
    md("## Salvando (zip no Output + push para `results/churn-stab-modulador-mitra`)"),
    code(salvar),
]

destino = RAIZ / "notebooks" / "09_stab_modulador_mitra_kaggle.ipynb"
destino.write_text(json.dumps(nb(CELULAS), ensure_ascii=False, indent=1), encoding="utf-8")
print("gerado", destino)
