"""Gera notebooks/07_rodada8_paciencia_kaggle.ipynb (treino, roda no Kaggle)
e notebooks/08_analise_resultados.ipynb (analise local, so le results/)."""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def nb(celulas):
    return {"cells": [{"cell_type": t, "metadata": {}, "source": s.strip("\n").splitlines(keepends=True),
                       **({"outputs": [], "execution_count": None} if t == "code" else {})}
                      for t, s in celulas],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def md(s): return ("markdown", s)
def code(s): return ("code", s)


SETUP = r'''
#@title Setup (clona o repo, instala o pacote e recupera resultados parciais desta rodada)
import os, sys, subprocess
from pathlib import Path

REPO_URL = "https://github.com/jpbezerra/redes-neurais.git"
BRANCH   = "feat/churn"
RESULTS_BRANCH = "results/churn-rodada9-busca-ampla"   # onde esta execucao grava (e de onde retoma)
REPO_DIR = "redes-neurais"
SUBPATH  = "projeto/churn-telecom"

def _sh(cmd):
    print("$", cmd); return subprocess.run(cmd, shell=True, check=False).returncode

IN_KAGGLE = os.path.exists("/kaggle")
if IN_KAGGLE:
    root = Path("/kaggle/temp") / REPO_DIR   # fora de /kaggle/working: o clone nao entra no Output
    if root.exists():
        _sh(f"cd {root} && git fetch origin {BRANCH} && git checkout {BRANCH} && git pull --ff-only origin {BRANCH}")
    else:
        _sh(f"git clone --branch {BRANCH} --single-branch {REPO_URL} {root}")
    PROJECT_ROOT = root / SUBPATH
    _sh(f"pip install -q -e {PROJECT_ROOT}")
    # Retomada: se uma execucao anterior ja enviou parte desta rodada, traz esses
    # resultados para o clone — as etapas ja feitas sao puladas.
    if _sh(f"git -C {root} fetch origin {RESULTS_BRANCH}") == 0:
        for p in (f"{SUBPATH}/results/avaliacao_5_particoes/rodada8", f"{SUBPATH}/results/avaliacao_5_particoes/rodada9",
                  f"{SUBPATH}/reports/tables"):
            _sh(f"git -C {root} checkout FETCH_HEAD -- {p}")
else:
    PROJECT_ROOT = Path.cwd().parent
    root = PROJECT_ROOT.parents[1]

SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

OUT_DIR = Path("/kaggle/working/saida") if IN_KAGGLE else PROJECT_ROOT
RESULTS_DIR  = OUT_DIR / "results"
TABLES_DIR   = OUT_DIR / "reports" / "tables"
FIGURES_DIR  = OUT_DIR / "reports" / "figures"
RESULTS_REPO = PROJECT_ROOT / "results"
TABLES_REPO  = PROJECT_ROOT / "reports" / "tables"
for d in (RESULTS_DIR, TABLES_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)
print("PROJECT_ROOT:", PROJECT_ROOT)
'''

PIP = r'''
!pip install -q tabpfn pykan tabkan catboost optuna
'''

CONFIG = r'''
import json, time, traceback
import numpy as np
import pandas as pd
import torch

from churn_telecom.data import load_raw
from churn_telecom import rodada8 as r8
from churn_telecom.ensemble import media_logits

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

SEEDS = range(5)
ORCAMENTO_HORAS = 11.0   # Kaggle derruba a sessao em 12 h: depois disso nada novo comeca, e o notebook salva o que tem
PRAZO = time.time() + ORCAMENTO_HORAS * 3600
# Etapas (desligue para dividir a rodada em mais de uma execucao — a retomada e automatica)
ETAPAS = {"A_baseline": True, "B_optuna": True, "C_transformacoes": True, "D_treino_mais_validacao": True,
          "E_ensembles": True, "F_busca_ampla": True, "H_bagging_sementes": True,
          "G_ensembles_rodada9": True}
# A-E (rodada 8) ja estao versionadas em results/: num novo "Run All" elas sao lidas, nao re-treinadas.

df = load_raw(PROJECT_ROOT / "data")
PARTICOES = {s: r8.preparar_particao(df, s) for s in SEEDS}
BASES = [RESULTS_DIR, RESULTS_REPO]   # grava na 1a; le das duas (retomada)
FALHAS = {}

class TempoEsgotado(Exception):
    pass

def rodar_config(nome, alg, hp, etapa, **kw):
    """Uma configuracao nas 5 particoes (pula as ja feitas)."""
    for s, part in PARTICOES.items():
        if time.time() > PRAZO:
            raise TempoEsgotado(nome)
        try:
            m = r8.treinar_e_avaliar(nome, alg, hp, part, results_dirs=BASES, device=device,
                                     extra={"etapa": etapa}, **kw)
            pac = m["dataset"]["paciencia"]
            print(f"[{etapa}] {nome:45s} p{s} ks={m['metrics']['ks']:.4f} auroc={m['metrics']['auroc']:.4f} "
                  f"iter={pac.get('melhor_epoca', pac.get('melhor_iteracao', '-'))} teto={pac.get('teto_atingido', '-')}",
                  flush=True)
        except TempoEsgotado:
            raise
        except Exception as e:
            FALHAS[f"{nome}_p{s}"] = f"{type(e).__name__}: {e}"
            print(f"[FALHOU] {nome} p{s}: {type(e).__name__}: {e}")
            traceback.print_exc()

def etapa(nome, fn):
    if not ETAPAS.get(nome):
        print(f"[desligada] {nome}"); return
    try:
        fn()
    except TempoEsgotado as e:
        print(f"[tempo esgotado] {nome} parou em {e}; rode de novo para continuar (retomada automatica)")
'''

A = r'''
def etapa_A():
    for a in r8.ALGORITMOS.values():
        rodar_config(f"{a.nome}_padrao_paciencia", a, a.padrao, "A_baseline")

etapa("A_baseline", etapa_A)
'''

B = r'''
def melhores_hp(a):
    """Le o melhor trial salvo (retomada) ou roda a busca na particao 0."""
    nome_json = f"rodada8_optuna_{a.nome}_melhor.json"
    for base in (TABLES_DIR, TABLES_REPO):
        if (base / nome_json).exists():
            return json.loads((base / nome_json).read_text())["params"]
    if time.time() > PRAZO:
        raise TempoEsgotado(f"optuna_{a.nome}")
    t0 = time.time()
    params, trials, imp = r8.otimizar(a, PARTICOES[0], device, timeout=PRAZO - time.time())
    trials.to_csv(TABLES_DIR / f"rodada8_optuna_{a.nome}_trials.csv", index=False)
    (TABLES_DIR / nome_json).write_text(json.dumps(
        {"params": params, "auroc_validacao": float(trials["value"].max()), "n_trials": len(trials),
         "importancias": imp, "minutos": round((time.time() - t0) / 60, 1)}, indent=2))
    print(f"optuna {a.nome}: {len(trials)} trials, melhor AUROC val={trials['value'].max():.4f} -> {params}")
    return params

def etapa_B():
    for a in r8.ALGORITMOS.values():
        if a.espaco is None:
            continue   # TabPFN: sem hiperparametros de treino
        try:
            hp = melhores_hp(a)
        except TempoEsgotado:
            raise
        except Exception as e:
            FALHAS[f"optuna_{a.nome}"] = f"{type(e).__name__}: {e}"; traceback.print_exc(); continue
        rodar_config(f"{a.nome}_optuna_paciencia", a, hp, "B_optuna")

etapa("B_optuna", etapa_B)
'''

C = r'''
def hp_final(a):
    p = TABLES_DIR / f"rodada8_optuna_{a.nome}_melhor.json"
    p = p if p.exists() else TABLES_REPO / p.name
    return (json.loads(p.read_text())["params"], "optuna") if p.exists() else (a.padrao, "padrao")

def etapa_C():
    for t in ("faixas_adiciona", "faixas_substitui", "log"):
        for a in r8.ALGORITMOS.values():
            if t == "log" and a.modo == "arvores":
                continue   # log e monotonica: arvores dao exatamente o mesmo resultado
            hp, origem = hp_final(a)
            rodar_config(f"{a.nome}_{origem}_paciencia_{t}", a, hp, "C_transformacoes", transformacao=t)

etapa("C_transformacoes", etapa_C)
'''

D = r'''
FATOR_ITER = 1.25   # ponytail: +25% de iteracoes para +50% de linhas, heuristica comum; sem validacao para conferir

def etapa_D():
    for nome_alg in ("xgb", "gb", "tabpfn"):
        a = r8.ALGORITMOS.get(nome_alg)
        if a is None:
            continue
        hp, origem = hp_final(a)
        for s, part in PARTICOES.items():
            if time.time() > PRAZO:
                raise TempoEsgotado(nome_alg)
            n = None
            if a.nome != "tabpfn":   # numero de arvores = o que a paciencia escolheu nesta particao (etapa B/A)
                ref = f"{a.nome}_{origem}_paciencia"
                meta = next((r8.pasta_de(b, ref, s) / "metadata.json" for b in BASES
                             if (r8.pasta_de(b, ref, s) / "metadata.json").exists()), None)
                if meta is None:
                    print(f"[pulado] {ref} p{s} ainda nao existe"); continue
                n = int(round(json.loads(meta.read_text())["dataset"]["paciencia"]["melhor_iteracao"] * FATOR_ITER))
            nome = f"{a.nome}_{origem}_treino_mais_validacao"
            try:
                m = r8.treinar_e_avaliar(nome, a, hp, part, results_dirs=BASES, device=device,
                                         treino_final_trval=True, n_iter_fixo=n,
                                         extra={"etapa": "D_treino_mais_validacao"})
                print(f"[D] {nome:45s} p{s} ks={m['metrics']['ks']:.4f} n_iter={n}")
            except Exception as e:
                FALHAS[f"{nome}_p{s}"] = f"{type(e).__name__}: {e}"; traceback.print_exc()

etapa("D_treino_mais_validacao", etapa_D)
'''

E = r'''
def etapa_E():
    longo = r8.carregar(BASES)
    cand = longo[longo.etapa.isin(["A_baseline", "B_optuna", "C_transformacoes"])]
    # escolha SO pela validacao: AUROC medio de validacao nas 5 particoes
    val = cand.groupby(["familia", "modelo"]).agg(n=("seed", "size"), auroc_val=("auroc_validacao", "mean")).reset_index()
    val = val[val.n == len(SEEDS)]
    melhor_fam = val.loc[val.groupby("familia")["auroc_val"].idxmax()].sort_values("auroc_val", ascending=False)
    print(melhor_fam.to_string(index=False))
    grupos = {"ensemble_melhor_de_cada_algoritmo": list(melhor_fam.modelo),
              "ensemble_top3_validacao": list(melhor_fam.modelo[:3])}
    for nome, membros in grupos.items():
        for s, part in PARTICOES.items():
            if any((r8.pasta_de(b, nome, s) / "metadata.json").exists() for b in BASES):
                continue
            pastas = [Path(longo[(longo.modelo == m) & (longo.seed == s)].pasta.iloc[0]) for m in membros]
            pr = [np.load(p / "predicoes.npz") for p in pastas]
            pv, pt = media_logits([x["p_val"] for x in pr]), media_logits([x["p_test"] for x in pr])
            m = r8.registrar(nome, part, pv, pt, RESULTS_DIR, hp={"combinacao": "media dos logits", "membros": membros},
                             dataset={"algoritmo": "ensemble", "familia": "Ensemble", "codificacao": "-",
                                      "transformacao": "-", "treino": "-", "n_linhas_treino": 0},
                             paciencia={}, extra={"etapa": "E_ensembles"})
            print(f"[E] {nome} p{s} ks={m['metrics']['ks']:.4f}")

etapa("E_ensembles", etapa_E)
'''

RESUMO = r'''
longo = r8.carregar(BASES)
resumo = r8.resumir(longo)
longo.drop(columns="pasta").to_csv(TABLES_DIR / "rodada8_metricas_por_particao.csv", index=False)
resumo.to_csv(TABLES_DIR / "rodada8_resumo.csv", index=False)
pd.DataFrame([{"etapa": k, "erro": v} for k, v in FALHAS.items()], columns=["etapa", "erro"]).to_csv(
    TABLES_DIR / "rodada8_falhas.csv", index=False)
print("Falhas:", FALHAS or "nenhuma")
resumo.head(30)
'''

PAREADO = r'''
# Comparacoes pareadas (mesma particao): efeito de cada passo, IC 95% (t, 4 g.l.)
comp = []
for a in r8.ALGORITMOS.values():
    _, origem = hp_final(a)
    base = f"{a.nome}_{origem}_paciencia"
    if origem == "optuna":
        comp.append(r8.comparar_pareado(longo, base, f"{a.nome}_padrao_paciencia"))
    for t in ("faixas_adiciona", "faixas_substitui", "log"):
        comp.append(r8.comparar_pareado(longo, f"{base}_{t}", base))
    comp.append(r8.comparar_pareado(longo, f"{a.nome}_{origem}_treino_mais_validacao", base))
# referencia do ensemble: melhor individual PELA VALIDACAO (etapa D fica fora: la a validacao esta no treino)
indiv = resumo[resumo.etapa.isin(["A_baseline", "B_optuna", "C_transformacoes"]) & (resumo.n_particoes == 5)]
melhor_individual = indiv.sort_values("auroc_validacao_mean").modelo.iloc[-1]
for e in ("ensemble_melhor_de_cada_algoritmo", "ensemble_top3_validacao"):
    comp.append(r8.comparar_pareado(longo, e, melhor_individual))
comp = pd.DataFrame([c for c in comp if c.get("n", 0) >= 2])
comp.to_csv(TABLES_DIR / "rodada8_comparacoes_pareadas.csv", index=False)
comp
'''

CURVAS = r'''
# Curvas de validacao com o ponto escolhido pela paciencia (particao 0, config Optuna)
import matplotlib.pyplot as plt
redes = [a for a in r8.ALGORITMOS.values() if a.modo == "neural" and a.nome != "tabpfn"]
fig, axes = plt.subplots(1, len(redes), figsize=(4 * len(redes), 3.2), facecolor="#fcfcfb")
for ax, a in zip(np.atleast_1d(axes), redes):
    _, origem = hp_final(a)
    h = next((r8.pasta_de(b, f"{a.nome}_{origem}_paciencia", 0) / "history.csv" for b in BASES
              if (r8.pasta_de(b, f"{a.nome}_{origem}_paciencia", 0) / "history.csv").exists()), None)
    ax.set_title(a.familia, loc="left", fontsize=10)
    if h is None:
        continue
    h = pd.read_csv(h)
    ax.plot(np.arange(1, len(h) + 1), h["val_auroc"], color="#2a78d6", lw=2)
    melhor = int(h["val_auroc"].idxmax()) + 1
    ax.axvline(melhor, color="#52514e", ls="--", lw=1)
    ax.axvspan(melhor, len(h), color="#e6e5e0", alpha=0.6, lw=0)
    ax.text(melhor, ax.get_ylim()[0], f" melhor época {melhor}\n parou em {len(h)}", fontsize=8, va="bottom")
    ax.set_xlabel("época"); ax.set_ylabel("AUROC validação")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "rodada8_curvas_paciencia.png", dpi=150)
'''

SALVAR = r'''
import shutil
LIMITE_MB = 20

def salvar_saida():
    if not IN_KAGGLE:
        return
    print("Zip:", shutil.make_archive("/kaggle/working/results_rodada8", "zip", OUT_DIR))
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("GITHUB_TOKEN")
    except Exception:
        token = None
    if not token:
        print("Sem segredo GITHUB_TOKEN: baixe o zip pelo Output."); return
    try:
        pulados = []
        for origem, destino in ((RESULTS_DIR, RESULTS_REPO), (TABLES_DIR, TABLES_REPO),
                                (FIGURES_DIR, PROJECT_ROOT / "reports" / "figures")):
            for f in Path(origem).rglob("*"):
                if not f.is_file():
                    continue
                if f.stat().st_size > LIMITE_MB * 1024 * 1024:
                    pulados.append(str(f)); continue
                alvo = Path(destino) / f.relative_to(origem)
                # tabelas/figuras desta rodada podem ser atualizadas na retomada; resultados nunca
                if alvo.exists() and not alvo.name.startswith(("rodada8_", "rodada9_")):
                    continue
                alvo.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, alvo)
        if pulados:
            print("Arquivos grandes so no zip:", pulados)

        def git(*args):
            r = subprocess.run(["git", "-C", str(root), "-c", "user.name=kaggle-run",
                                "-c", "user.email=kaggle-run@users.noreply.github.com", *args],
                               capture_output=True, text=True)
            saida = (r.stdout + r.stderr).replace(token, "***")
            if r.returncode != 0 and "nothing to commit" not in saida:
                raise RuntimeError(f"git {args[0]} falhou: {saida}")
            return saida

        git("checkout", "-B", RESULTS_BRANCH)
        git("add", "-f", f"{SUBPATH}/results", f"{SUBPATH}/reports/tables", f"{SUBPATH}/reports/figures")
        git("commit", "-m", "results: rodadas 8-9 (paciencia, busca ampla) — Kaggle")
        git("push", "--force", REPO_URL.replace("https://", f"https://x-access-token:{token}@"),
            f"HEAD:refs/heads/{RESULTS_BRANCH}")
        print(f"Enviado para a branch {RESULTS_BRANCH}.")
    except Exception as e:
        print("Push falhou (o zip continua valido):", str(e)[:600])

salvar_saida()
'''

MD_F = r'''
## Etapa F (rodada 9) — busca ampla de hiperparâmetros

O que muda em relação à busca da etapa B (detalhes em `src/churn_telecom/busca_ampla.py`):

- **Todos os hiperparâmetros relevantes de cada biblioteca** — ex.: XGBoost com
  `gamma`, `reg_alpha`, `colsample_bylevel/bynode`, `max_delta_step`,
  `scale_pos_weight`, `max_bin`, `grow_policy`/`max_leaves`; CatBoost com
  `random_strength`, `bagging_temperature`, `border_count`, `grow_policy`,
  `auto_class_weights`; redes com nº de camadas, dropout, scheduler, clipping;
  TabPFN com `softmax_temperature`, `average_before_softmax`, `balance_probabilities`.
- **Escolhas de dados viram hiperparâmetros:** treino com duplicação vs. sem
  cópias, transformação (nenhuma/log/faixas), a própria **paciência** (15/30/60
  épocas ou 100/200/400 árvores) e o critério de parada (AUROC vs. cross-entropy).
- **Objetivo por validação cruzada** (3 folds de treino+validação da partição 0):
  menos sorte de um único pedaço de validação do que na etapa B.
- O melhor da etapa B (rodada 8) entra como 1º trial (aquecimento).
- Retomável trial a trial (journal do Optuna em `reports/tables/rodada9_optuna_*.journal`).

Depois, a melhor configuração de cada algoritmo é avaliada nas 5 partições
(protocolo normal) em `results/avaliacao_5_particoes/rodada9/`.
'''

F = r'''
import shutil
from churn_telecom import busca_ampla as ba

CV0 = ba.FoldsCV(PARTICOES[0])
IMPORTANCIAS_R9, EFEITOS_R9 = [], []

def journal_de(a):
    j = TABLES_DIR / f"rodada9_optuna_{a.nome}.journal"
    if not j.exists() and (TABLES_REPO / j.name).exists():
        shutil.copy2(TABLES_REPO / j.name, j)   # retomada de uma execucao anterior
    return j

def aquecimento(a):
    hp, _ = hp_final(a)   # melhor da rodada 8 (etapa B) ou o padrao
    base = {**hp, **({} if a.nome == "tabpfn" else {"treino": "dup"})}
    return [{**base, "transformacao": "nenhuma"},
            {**base, "transformacao": "log" if a.modo == "neural" else "faixas_adiciona"}]

def etapa_F():
    for a in r8.ALGORITMOS.values():
        if time.time() > PRAZO:
            raise TempoEsgotado(f"busca_ampla_{a.nome}")
        n = ba.N_TRIALS[a.nome]
        t0 = time.time()
        try:
            est = ba.otimizar_cv(a, CV0, device, journal_de(a), n, aquecimento(a), timeout=PRAZO - time.time())
        except Exception as e:
            FALHAS[f"busca_ampla_{a.nome}"] = f"{type(e).__name__}: {e}"; traceback.print_exc(); continue
        terminados = [t for t in est.trials if t.state.is_finished()]
        completos = [t for t in terminados if t.state.name == "COMPLETE"]
        print(f"busca {a.nome}: {len(completos)}/{n} trials completos ({len(terminados) - len(completos)} falharam), "
              f"{(time.time() - t0) / 60:.0f} min, melhor AUROC CV={est.best_value:.4f}" if completos else
              f"busca {a.nome}: nenhum trial completo")
        est.trials_dataframe().to_csv(TABLES_DIR / f"rodada9_optuna_{a.nome}_trials.csv", index=False)
        if len(terminados) < n:
            raise TempoEsgotado(f"busca_ampla_{a.nome}")   # busca incompleta: continua na proxima execucao
        if not completos:
            continue
        imp = ba.importancias(est)
        IMPORTANCIAS_R9.extend({"algoritmo": a.nome, "hiperparametro": k, "importancia": v} for k, v in imp.items())
        EFEITOS_R9.append(ba.efeito_por_valor(est).assign(algoritmo=a.nome))
        (TABLES_DIR / f"rodada9_optuna_{a.nome}_melhor.json").write_text(json.dumps(
            {"params": est.best_params, "auroc_cv": est.best_value,
             "auroc_folds": est.best_trial.user_attrs.get("auroc_folds"), "n_trials": len(terminados),
             "importancias": imp}, indent=2, default=str))
        rodar_config(f"{a.nome}_busca_ampla", a, est.best_params, "F_busca_ampla", rodada="rodada9")

etapa("F_busca_ampla", etapa_F)
if IMPORTANCIAS_R9:
    pd.DataFrame(IMPORTANCIAS_R9).to_csv(TABLES_DIR / "rodada9_importancia_hiperparametros.csv", index=False)
    pd.concat(EFEITOS_R9).to_csv(TABLES_DIR / "rodada9_efeito_por_valor.csv", index=False)
'''

MD_G = r'''
## Etapa G (rodada 9) — ensembles com as rodadas 8 e 9

Candidatos: todas as configurações das rodadas 8 (A–C) e 9 (F e H), com as 5 partições.
Escolha **só pela validação** (AUROC médio de validação): o top 3 e o melhor de
cada algoritmo, combinados pela média dos logits.
'''

G = r'''
def etapa_G():
    longo = pd.concat([r8.carregar(BASES, "rodada8"), r8.carregar(BASES, "rodada9")], ignore_index=True)
    cand = longo[longo.etapa.isin(["A_baseline", "B_optuna", "C_transformacoes", "F_busca_ampla",
                                   "H_bagging_sementes"])]
    val = cand.groupby(["familia", "modelo"]).agg(n=("seed", "size"), auroc_val=("auroc_validacao", "mean")).reset_index()
    val = val[val.n == len(SEEDS)].sort_values("auroc_val", ascending=False)
    melhor_fam = val.drop_duplicates("familia")
    grupos = {"ensemble_top3_validacao_r8r9": list(val.modelo[:3]),
              "ensemble_melhor_de_cada_algoritmo_r8r9": list(melhor_fam.modelo)}
    for nome, membros in grupos.items():
        print(nome, "<-", membros)
        for s, part in PARTICOES.items():
            if any((r8.pasta_de(b, nome, s, "rodada9") / "metadata.json").exists() for b in BASES):
                continue
            pastas = [Path(longo[(longo.modelo == m) & (longo.seed == s)].pasta.iloc[0]) for m in membros]
            pr = [np.load(p / "predicoes.npz") for p in pastas]
            pv, pt = media_logits([x["p_val"] for x in pr]), media_logits([x["p_test"] for x in pr])
            m = r8.registrar(nome, part, pv, pt, RESULTS_DIR, hp={"combinacao": "media dos logits", "membros": membros},
                             dataset={"algoritmo": "ensemble", "familia": "Ensemble", "codificacao": "-",
                                      "transformacao": "-", "treino": "-", "n_linhas_treino": 0},
                             paciencia={}, extra={"etapa": "G_ensembles_rodada9"}, rodada="rodada9")
            print(f"[G] {nome} p{s} ks={m['metrics']['ks']:.4f}")

etapa("G_ensembles_rodada9", etapa_G)
'''

RESUMO9 = r'''
longo8 = r8.carregar(BASES, "rodada8")
longo9 = r8.carregar(BASES, "rodada9")
if longo9.empty:
    print("rodada 9 ainda sem resultados (rode de novo para continuar a busca)")
else:
    resumo9 = r8.resumir(longo9)
    longo9.drop(columns="pasta").to_csv(TABLES_DIR / "rodada9_metricas_por_particao.csv", index=False)
    resumo9.to_csv(TABLES_DIR / "rodada9_resumo.csv", index=False)
    ambos = pd.concat([longo8, longo9], ignore_index=True)
    r8_val = (longo8[longo8.etapa.isin(["A_baseline", "B_optuna", "C_transformacoes"])]
              .groupby(["algoritmo", "modelo"]).auroc_validacao.mean().reset_index()
              .sort_values("auroc_validacao").drop_duplicates("algoritmo", keep="last").set_index("algoritmo").modelo)
    recorde = r8.resumir(longo8).modelo.iloc[0]   # maior KS de teste da rodada 8 (so referencia)
    comp9 = []
    for a in r8.ALGORITMOS.values():
        novo = f"{a.nome}_busca_ampla"
        _, origem = hp_final(a)
        comp9.append(r8.comparar_pareado(ambos, novo, f"{a.nome}_{origem}_paciencia" if a.espaco else f"{a.nome}_padrao_paciencia"))
        if a.nome in r8_val.index:   # melhor config da rodada 8 desse algoritmo, escolhida pela validacao
            comp9.append(r8.comparar_pareado(ambos, novo, r8_val[a.nome]))
        comp9.append(r8.comparar_pareado(ambos, novo, recorde))
        comp9.append(r8.comparar_pareado(ambos, f"{novo}_bagging5", novo))      # efeito do bagging de sementes
        comp9.append(r8.comparar_pareado(ambos, f"{novo}_bagging5", recorde))
    for e in ("ensemble_top3_validacao_r8r9", "ensemble_melhor_de_cada_algoritmo_r8r9"):
        comp9.append(r8.comparar_pareado(ambos, e, recorde))
    comp9 = pd.DataFrame([c for c in comp9 if c.get("n", 0) >= 2]).drop_duplicates(["novo", "referencia"])
    comp9.to_csv(TABLES_DIR / "rodada9_comparacoes_pareadas.csv", index=False)
    display(resumo9.head(20))
    display(comp9)
'''

IMPORTANCIAS = r'''
# fANOVA: fracao da variacao do AUROC (CV) explicada por cada hiperparametro, por algoritmo
import matplotlib.pyplot as plt
arq = TABLES_DIR / "rodada9_importancia_hiperparametros.csv"
arq = arq if arq.exists() else TABLES_REPO / arq.name
if arq.exists():
    imp = pd.read_csv(arq)
    algs = list(dict.fromkeys(imp.algoritmo))
    fig, axes = plt.subplots(2, (len(algs) + 1) // 2, figsize=(4.2 * ((len(algs) + 1) // 2), 7), facecolor="#fcfcfb")
    for ax, a in zip(np.ravel(axes), algs):
        x = imp[imp.algoritmo == a].nlargest(8, "importancia").iloc[::-1]
        ax.barh(x.hiperparametro, x.importancia, color="#2a78d6", height=0.6)
        ax.set_title(r8.ALGORITMOS[a].familia, loc="left", fontsize=10)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in np.ravel(axes)[len(algs):]:
        ax.axis("off")
    fig.suptitle("Importância dos hiperparâmetros (fANOVA, AUROC em validação cruzada)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rodada9_importancia_hiperparametros.png", dpi=150)
    ef = TABLES_DIR / "rodada9_efeito_por_valor.csv"
    if ef.exists():   # qual valor de cada hiperparametro categorico aparece mais entre os 20% melhores trials
        display(pd.read_csv(ef).sort_values(["algoritmo", "hiperparametro", "frac_no_top"], ascending=[True, True, False]))
'''

MD_H = r'''
## Etapa H (rodada 9) — bagging de sementes nos vencedores da busca ampla

A busca ampla mostrou que os hiperparâmetros já estão no lugar certo (as
diferenças entre algoritmos são menores que o desvio entre partições, ~0,018).
O que ainda dá para reduzir é a **variância de treino**: a mesma configuração
muda de resultado só por trocar a semente (inicialização, ordem dos lotes,
subamostragem). Aqui a melhor configuração de cada algoritmo é treinada com
**5 sementes** em cada partição (cada uma com sua paciência) e as predições são
combinadas pela média dos logits. TabPFN fica de fora (já faz ensemble interno).
O teste pareado `{alg}_busca_ampla_bagging5` vs. `{alg}_busca_ampla` mede o efeito.
'''

H = r'''
N_SEMENTES = 5

def etapa_H():
    for a in r8.ALGORITMOS.values():
        if a.nome == "tabpfn":
            continue
        j = TABLES_DIR / f"rodada9_optuna_{a.nome}_melhor.json"
        j = j if j.exists() else TABLES_REPO / j.name
        if not j.exists():
            print(f"[pulado] {a.nome}: busca ampla ainda nao terminou"); continue
        hp = json.loads(j.read_text())["params"]
        nome = f"{a.nome}_busca_ampla_bagging{N_SEMENTES}"
        for s, part in PARTICOES.items():
            if any((r8.pasta_de(b, nome, s, "rodada9") / "metadata.json").exists() for b in BASES):
                continue
            if time.time() > PRAZO:
                raise TempoEsgotado(nome)
            try:
                t0 = time.time()
                pv, pt, iters = ba.treinar_bagging(a, hp, part, device, N_SEMENTES)
                m = r8.registrar(nome, part, pv, pt, RESULTS_DIR, hp={**hp, "n_sementes": N_SEMENTES},
                                 dataset={"algoritmo": a.nome, "familia": a.familia, "codificacao": a.modo,
                                          "transformacao": hp.get("transformacao", "nenhuma"),
                                          "treino": hp.get("treino", a.treino),
                                          "n_linhas_treino": int(len(part.y[hp.get("treino", a.treino)]))},
                                 paciencia={"iteracoes_por_semente": iters, "segundos": round(time.time() - t0, 1)},
                                 extra={"etapa": "H_bagging_sementes"}, rodada="rodada9")
                print(f"[H] {nome:40s} p{s} ks={m['metrics']['ks']:.4f} iter={iters}")
            except TempoEsgotado:
                raise
            except Exception as e:
                FALHAS[f"{nome}_p{s}"] = f"{type(e).__name__}: {e}"; traceback.print_exc()

etapa("H_bagging_sementes", etapa_H)
'''

NB07 = [
    md(r'''
# Rodadas 8–9 — paciência, Optuna, transformações e busca ampla

> **Rodada 9 (etapas F–G, no fim):** busca ampla com todos os hiperparâmetros de
> cada biblioteca e objetivo por validação cruzada. As etapas A–E (rodada 8) já
> estão versionadas e são só lidas.

Segue a orientação do professor, na ordem que ele pediu:

1. **Critério de parada por paciência em todos os algoritmos.** Nenhum modelo
   treina mais com número fixo de épocas/árvores. Redes (MLP, STab, TabKAN, KAN)
   param após **30 épocas** sem melhora do AUROC de validação; boosting
   (GB, XGBoost, CatBoost) após **200 árvores** sem melhora. O teto
   (3000 épocas / 20000 árvores) é só trava de segurança e fica registrado
   (`teto_atingido`). Antes: o GB usava 100–209 árvores fixas, e STab/TabKAN/KAN
   tinham tetos de 100–200 épocas com paciência 8–15.
2. **Baseline (etapa A):** todas as variáveis, todos os algoritmos, hiperparâmetros
   padrão, só com a paciência.
3. **Optuna (etapa B):** busca na partição 0 (AUROC de validação), **sem nº de
   épocas/árvores no espaço** — a paciência decide. O padrão entra como 1º trial.
   Depois, avaliação nas 5 partições.
4. **Transformações das variáveis (etapa C)**, só depois do baseline: faixas por
   quantil (do treino) de `tenure`/`MonthlyCharges`/`TotalCharges`, acrescentadas
   ou substituindo a contínua, e `log1p(TotalCharges)` (cauda longa) nas redes.
5. **Treino final em treino+validação (etapa D):** XGB, GB e TabPFN re-treinados
   com 75% dos dados, número de árvores fixado pela paciência da etapa B (+25%).
   Única alavanca que traz *informação nova* ao modelo (+50% de linhas).
6. **Ensembles (etapa E):** média dos logits do melhor de cada algoritmo, com os
   membros escolhidos **só pela validação**.

Protocolo igual para todos nesta rodada: paciência olhando a validação **sem as
cópias** do oversampling; `Preprocessor` ajustado no treino sem cópias; teste
sempre na distribuição real. Cada (configuração, partição) é salva em
`results/avaliacao_5_particoes/rodada8/` assim que termina.

**Retomada:** se a sessão do Kaggle esgotar (12 h), o notebook para de começar
treinos novos após `ORCAMENTO_HORAS`, salva e envia o que tem para a branch
`results/churn-rodada8-paciencia`. Rode de novo: o setup traz esses resultados
de volta e só o que falta é treinado.

Checklist: *Settings → Internet On*, *Accelerator → GPU*, segredo `GITHUB_TOKEN`;
"Save Version → Save & Run All".
'''),
    code(SETUP), code(PIP),
    md("## Configuração e partições"), code(CONFIG),
    md("## Etapa A — baseline com paciência (todas as variáveis, todos os algoritmos)"), code(A),
    md("## Etapa B — Optuna com paciência (partição 0) e avaliação em 5 partições"), code(B),
    md("## Etapa C — transformações das variáveis contínuas"), code(C),
    md("## Etapa D — treino final em treino + validação"), code(D),
    md("## Etapa E — ensembles (membros escolhidos pela validação)"), code(E),
    md("## Resumo"), code(RESUMO),
    md("### Testes pareados\n\n`veredito = ruido` quando o IC 95% cruza zero."), code(PAREADO),
    md("### Curvas de paciência"), code(CURVAS),
    md(MD_F), code(F), md(MD_H), code(H), md(MD_G), code(G), md("### Resumo da rodada 9"), code(RESUMO9),
    md("### Quais hiperparâmetros importam"), code(IMPORTANCIAS),
    md("## Salvando (zip no Output + push para `results/churn-rodada9-busca-ampla`)"), code(SALVAR),
]

NB08 = [
    md(r'''
# Análise dos resultados — melhor configuração de cada algoritmo

Roda **localmente**, sem treinar nada: lê todos os `metadata.json` de
`results/avaliacao_5_particoes/` (rodadas 3–9; a pasta `vazamento/` fica de
fora). Para cada algoritmo, mostra a configuração de maior KS médio no teste
nas 5 partições, com seus hiperparâmetros, protocolo de treino e quantas
configurações daquele algoritmo foram testadas.

Para incluir a rodada 8, traga a branch `results/churn-rodada8-paciencia`
(`git fetch origin results/churn-rodada8-paciencia && git merge FETCH_HEAD`) e rode de novo.
'''),
    code(r'''
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path.cwd().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from churn_telecom import relatorio

pd.set_option("display.max_colwidth", 200)
longo = relatorio.carregar_5_particoes(PROJECT_ROOT / "results")
print(f"{longo.groupby(['rodada', 'modelo']).ngroups} configuracoes, {len(longo)} modelos treinados")
'''),
    md("## Tabela: melhor de cada algoritmo"),
    code(r'''
melhores = relatorio.gerar([PROJECT_ROOT / "results"], out_dir=PROJECT_ROOT)
tabela = melhores[["familia", "ks_mean", "ks_std", "auroc_mean", "acuracia_limiar_validacao_mean", "rodada",
                   "modelo", "treino", "codificacao", "transformacao", "iteracoes_particao0",
                   "configuracoes_testadas", "hiperparametros"]].rename(columns={
    "familia": "Algoritmo", "ks_mean": "KS", "ks_std": "KS desvio", "auroc_mean": "AUROC",
    "acuracia_limiar_validacao_mean": "Acurácia (limiar val.)", "iteracoes_particao0": "épocas/árvores (p0)",
    "configuracoes_testadas": "configs testadas"})
tabela.style.format({"KS": "{:.3f}", "KS desvio": "{:.3f}", "AUROC": "{:.3f}",
                     "Acurácia (limiar val.)": "{:.1%}"}, na_rep="-").hide(axis="index")
'''),
    md("## Figura: KS do melhor de cada algoritmo\n\nPontos = média nas 5 partições; barras = ± 1 desvio."),
    code(r'''
from IPython.display import Image
Image(PROJECT_ROOT / "reports" / "figures" / "melhores_por_algoritmo_ks.png")
'''),
    md(r'''
## Quanto do KS é sorte da divisão?

Um KS medido numa **única divisão treino/teste aleatória** depende muito de qual divisão saiu.
Aqui a regressão logística (C=0,1, sem nenhuma busca) é treinada
em 300 divisões 80/20 diferentes. Só a divisão faz o KS de teste variar ~±0,02, e o máximo
passa de 0,61. Por isso o projeto reporta a **média em 5 partições** com teste pareado.
Gerado por `python -m churn_telecom.referencia`, que também registra a regressão logística
nas 5 partições como referência (`logistica_referencia`, C e transformação escolhidos pela validação).
'''),
    code(r'''
sorte = pd.read_csv(PROJECT_ROOT / "reports" / "tables" / "sorte_divisao_unica_logistica.csv").ks_teste
display(sorte.describe(percentiles=[.1, .5, .9]).round(4).to_frame().T)
Image(PROJECT_ROOT / "reports" / "figures" / "sorte_divisao_unica.png")
'''),
    md(r'''
## Rodada 8 — efeito da paciência, da busca e das transformações

Só aparece depois de trazer a branch da rodada 8.
'''),
    code(r'''
t = PROJECT_ROOT / "reports" / "tables"
if (t / "rodada8_comparacoes_pareadas.csv").exists():
    display(pd.read_csv(t / "rodada8_resumo.csv").head(25))
    display(pd.read_csv(t / "rodada8_comparacoes_pareadas.csv"))
else:
    print("rodada 8 ainda nao disponivel localmente")
'''),
    md("## Rodada 9 — busca ampla: o que ajudou"),
    code(r'''
t = PROJECT_ROOT / "reports" / "tables"
for nome in ("rodada9_comparacoes_pareadas.csv", "rodada9_importancia_hiperparametros.csv"):
    if (t / nome).exists():
        x = pd.read_csv(t / nome)
        display(x if "importancia" not in nome else
                x.sort_values(["algoritmo", "importancia"], ascending=[True, False]).groupby("algoritmo").head(5))
    else:
        print(nome, "ainda nao disponivel localmente")
'''),
    md(r'''
## Relatório complementar — cada partição como divisão única

Resultados reportados com **uma só divisão** treino/teste não se comparam diretamente
com a média em 5 partições. Aqui cada partição é lida como se fosse a única divisão
(`python -m churn_telecom.particao_unica`; só acrescenta arquivos `particao_unica_*`).

1. **Seleção pela validação** (a leitura honesta): em cada partição, o modelo de maior
   AUROC de validação, como faria quem só tem aquela divisão. Os ensembles e os modelos
   re-treinados em treino+validação ficam de fora.
2. **Melhor de cada algoritmo, partição a partição:** a configuração vencedora pela média
   e o KS dela em cada uma das 5 partições.
3. **Maior KS de teste por algoritmo:** entre todas as configurações e partições. É
   escolhido olhando o teste, então é otimista por construção e serve só de referência.
'''),
    code(r'''
t = PROJECT_ROOT / "reports" / "tables"
print("1) selecao pela validacao, por particao")
display(pd.read_csv(t / "particao_unica_selecao_pela_validacao.csv").round(4))
Image(PROJECT_ROOT / "reports" / "figures" / "particao_unica_selecao_pela_validacao.png")
'''),
    code(r'''
print("2) melhor configuracao de cada algoritmo, particao a particao")
display(pd.read_csv(t / "particao_unica_melhor_de_cada_algoritmo.csv").round(4))
Image(PROJECT_ROOT / "reports" / "figures" / "particao_unica_melhor_de_cada_algoritmo.png")
'''),
    code(r'''
print("3) maior KS de teste por algoritmo (otimista: escolhido olhando o teste)")
pd.read_csv(t / "particao_unica_maior_ks_por_algoritmo.csv").round(4)
'''),
    md(r'''
### Paciência vs. épocas/árvores fixas (rodada 3 → rodada 8)

Mesmas 5 partições (sementes 0–4), então a diferença é pareada. Atenção: a
rodada 8 também passou a usar a validação sem cópias para a parada, então o
efeito medido é "paciência + protocolo novo".
'''),
    code(r'''
r3 = longo[longo.rodada == "rodada3"]
r8 = longo[longo.rodada == "rodada8"]
linhas = []
for alg in ("mlp", "gb", "xgb", "stab", "tabkan", "kan"):
    for antigo, novo in ((f"{alg}_padrao", f"{alg}_padrao_paciencia"), (f"{alg}_optuna", f"{alg}_optuna_paciencia")):
        a = r3[r3.modelo == antigo].set_index("particao").ks
        b = r8[r8.modelo == novo].set_index("particao").ks
        d = (b - a).dropna()
        if len(d) == 5:
            linhas.append({"antes": antigo, "depois": novo, "ks_antes": a.mean(), "ks_depois": b.mean(),
                           "delta": d.mean(), "delta_desvio": d.std()})
pd.DataFrame(linhas) if linhas else print("rodada 8 ainda nao disponivel localmente")
'''),
]

if __name__ == "__main__":
    for nome, celulas in (("07_rodada8_paciencia_kaggle.ipynb", NB07), ("08_analise_resultados.ipynb", NB08)):
        destino = RAIZ / "notebooks" / nome
        destino.write_text(json.dumps(nb(celulas), indent=1, ensure_ascii=False), encoding="utf-8")
        print("gerado:", destino)
