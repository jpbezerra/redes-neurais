# Projeto Final — Previsão de Churn em Telecom

**Status:** rodadas 1–9 executadas, incluindo a etapa H (bagging de sementes). Melhor
KS médio em 5 partições: 0,544 (MLP da busca ampla); a regressão logística chega a 0,540. Rodada 8 em
`notebooks/07_rodada8_paciencia_kaggle.ipynb` (ver seção "Rodada 8"). A
comparação do melhor de cada algoritmo fica em `notebooks/08_analise_resultados.ipynb`.

## Dataset

`data/telco_customer_churn.csv` (não versionado) — mesmo schema do dataset
Kaggle [`customers-churned-in-telecom-services`](https://www.kaggle.com/datasets/kapturovalexander/customers-churned-in-telecom-services/data)
citado no enunciado da disciplina: 7.043 clientes, 19 variáveis independentes
+ `customerID` + `Churn` (alvo).

Achados da EDA real (EDA): `reports/tables/eda_achados.md`,
notebook em `notebooks/00_eda.ipynb`.

## Pipeline de dados (pipeline de dados)

`src/churn_telecom/data.py` implementa o particionamento em 3 etapas exigido
pelo enunciado: split por classe (50/25/25), reamostragem com repetição da
classe minoritária **só em treino e validação** (teste sempre com a
distribuição real, ~73.4%/26.6%), recombinação e embaralhamento.
`assert_sem_vazamento` confere que nenhuma linha original aparece em mais de
uma partição.

`src/churn_telecom/features.py` tem o pré-processamento (imputação de
`TotalCharges`, encoding binário/one-hot, normalização z-score) ajustado
**só no treino**.

`src/churn_telecom/metrics.py` implementa a métrica principal (KS) e as
secundárias (MSE, cross-entropy, matriz de confusão, AUROC, precision,
recall, F1). O KS tem self-test embutido, validado contra `scipy.ks_2samp`
e casos analíticos de separação perfeita/nula.

Notebook: `notebooks/01_data_pipeline.ipynb`.

## Baselines (baselines)

MLP (1 camada, 10 unidades — navalha de Occam) + Gradient Boosting + XGBoost,
GB e XGBoost nas duas estratégias de balanceamento (oversampling vs.
class_weight/scale_pos_weight) e o MLP só com oversampling, avaliados pela métrica principal (KS, com
curva no estilo do enunciado) e pelas secundárias.

**Nota de ambiente:** o MLP usa `sklearn.neural_network.MLPClassifier` em
vez de PyTorch — a instalação de PyTorch trava neste ambiente (as
dependências CUDA que o pacote genérico do PyPI traz mesmo sem GPU são
pesadas demais, e o índice CPU-only oficial do PyTorch está fora da rede
disponível aqui). O MLPClassifier cobre os mesmos hiperparâmetros pedidos
(camadas/unidades, ativação, otimizador, regularização L2) com early
stopping manual por patience (`src/churn_telecom/models/mlp.py`). Se mais
controle de arquitetura for necessário mais adiante, reavaliar PyTorch
rodando no Kaggle.

**Resultado:** KS entre 0.51 e 0.52 em teste real (nunca balanceado
artificialmente), AUROC ~0.83, convergente entre as 3 famílias de modelo,
auditado contra vazamento (ver `notebooks/02_baselines.ipynb`, seção 3).

Notebook: `notebooks/02_baselines.ipynb`.

## Busca de hiperparâmetros (busca de hiperparâmetros)

Leva 1 via Optuna (20 trials cada), otimizando **KS na validação**, em MLP
e Gradient Boosting. O teste só é tocado uma vez no final, para reportar a
métrica honesta do vencedor de cada leva.

**Nota de ambiente:** o storage SQLite nativo do Optuna falha com erro de
I/O quando o arquivo `.db` fica num drive de rede montado (é o caso desta
pasta) — SQLite precisa de locking de arquivo que o mount não garante.
Cada estudo roda em memória e os trials são exportados para CSV
(`reports/tables/busca_hiperparametros_trials_*.csv`).

**Achado honesto:** o melhor trial de Gradient Boosting chegou a KS=0.571
na *validação*, mas caiu para KS≈0.510 no *teste* — e o MLP teve o mesmo
padrão em escala menor. Isso é overfitting de hiperparâmetro (poucos trials
+ um único split de validação). A conclusão desta leva é que **a busca não
trouxe ganho real sobre os baselines da baselines** — documentado em detalhe,
em vez de reportar só o número de validação (que pareceria um resultado
melhor do que realmente é).

Notebook: `notebooks/03_hyperparam_search.ipynb`.

## Engenharia de features (engenharia de features)

Três features derivadas (identificadas na EDA da EDA) testadas
**isoladamente** contra o baseline de Gradient Boosting da baselines, com
hiperparâmetros fixos para isolar o efeito de cada uma:
`charges_per_tenure` (`TotalCharges/(tenure+1)`), `n_servicos_adicionais`
(contagem de serviços extras) e `tenure_bucket` (faixas de tenure).

**Achado honesto:** só `charges_per_tenure` teve ganho isolado positivo na
validação (+0.0046), mas o ganho **não se confirmou no teste** — o modelo
com a feature teve KS=0.516, abaixo do baseline puro da baselines (KS=0.524).
Mesmo padrão de ruído de validação já visto na busca de hiperparâmetros. Nenhuma feature
derivada foi incorporada à referência do projeto — o baseline
`gb_churn_baseline_oversample` da baselines continuou sendo a referência desta etapa (superado nas rodadas seguintes).

Notebook: `notebooks/04_feature_engineering.ipynb`.

## Modelos avançados (modelos avançados) — smoke test

Antes de treinar STab, TabPFN v2, KAN, TabKAN e Mitra, um smoke test de
instalação (`scripts/smoke_test_modelos_avancados.py`) — **nenhum é viável neste
ambiente**:

- **PyTorch não instala aqui**: o wheel do PyPI tem 554,6 MB, o download
  não retoma entre tentativas, e 3 tentativas de 170s não completaram. O
  índice CPU-only oficial do PyTorch está fora da rede disponível.
- **STab e Mitra são colisões de nome no PyPI** — os pacotes `stab` e
  `mitra` existentes ali não são os modelos do enunciado (um gerador de
  sites estáticos e uma lib de álgebra linear, respectivamente). O Mitra
  real só existe via `autogluon.tabular[mitra]`, ainda mais pesado.
- **TabPFN v2, KAN (pykan) e TabKAN** existem e são os modelos corretos,
  mas todos dependem de PyTorch — mesmo bloqueio.

**Recomendação (documentada em detalhe no notebook): migrar a modelos avançados para
o Kaggle Notebook**, que já vem com PyTorch + GPU — o pacote
`src/churn_telecom/` é importável lá diretamente, bastando subir o CSV
como dataset.

Notebook: `notebooks/05_modelos_avancados_smoke_test.ipynb`.

## Modelos avançados — implementação (modelos avançados, para rodar no Kaggle)

Cada modelo tem seu wrapper em `src/churn_telecom/models/`, no mesmo
padrão de `mlp.py`/`boosting.py` (dataclass de hiperparâmetros +
`treinar_*`/`prever_*`), mas com **imports pesados só dentro das funções**
(lazy import) — por isso os módulos importam normalmente aqui mesmo sem
PyTorch instalado; o treino de verdade só roda no Kaggle:

- **`models/stab.py`** — **implementação própria** de Transformer
  tabular. Não existe um pacote público legítimo chamado "STab" (o nome
  `stab` no PyPI é um gerador de sites estáticos, sem relação — ver smoke
  test). Em vez de depender de proveniência incerta, implementei um
  encoder Transformer enxuto (feature → token, `depth` camadas de
  self-attention, token [CLS] agregando a predição), cobrindo o espaço de
  hiperparâmetros do enunciado (`dim`, `depth`, `heads`, `attn_dropout`,
  `ff_dropout`, `lr`, `weight_decay`, `batch_size`). Os hiperparâmetros
  `U`, `cases` e `sample_size` do enunciado não têm definição padrão
  publicamente disponível — documentados como não implementados em vez de
  inventar um significado.
  Por padrão é um FT-Transformer simples (com `[CLS]`). O STab da aula do
  professor (*Aula-Modelos-FT-Transformer-Stab.pdf*: Modulador Espacial de
  Canais no lugar da FFN, sem `[CLS]`, tokens achatados) é a opção
  `modulador_espacial=True`; `python -m churn_telecom.stab_modulador` treina
  duas configurações nas 5 partições (rodada 9, etapa J: KS 0,5395 e 0,5352, empate com o STab padrão).
- **`models/tabpfn.py`** — wrapper do pacote `tabpfn` real (confirmado no
  smoke test). Sem curva de treino (é in-context learning, não treino por
  época).
- **`models/kan.py`** — wrapper do `pykan` real, usando a API nativa
  (`width`, `grid`, `k`).
- **`models/tabkan.py`** — wrapper do pacote `tabkan`; expõe
  `ChebyshevKAN(layers, orders)` (sem classificador estilo sklearn); o wrapper
  treina com Adam e early stopping (ajustado após a primeira execução no Kaggle).
- **`models/mitra.py`** — via `autogluon.tabular[mitra]` (o Mitra real da
  Amazon), já que o pacote `mitra` isolado do PyPI é uma lib de álgebra
  linear não relacionada (outra colisão de nome, ver smoke test).

**`scripts/treina_modelos_avancados_kaggle.py`** treina os 5 em sequência,
cada um dentro de um `try/except` — se um falhar lá (API divergente,
pacote desatualizado), os outros continuam e o erro fica documentado, em
vez de travar tudo.

**`notebooks/05_modelos_avancados_kaggle.ipynb`** é o notebook pronto para
**subir no Kaggle** (gerado aqui, mas não executado aqui — não roda sem
PyTorch). Segue o mesmo padrão de setup já usado em
`miniprojeto/mp2-lstm-bitcoin`: clona o repositório do GitHub e instala o
pacote via `pip install -e`, em vez de depender de subir `src/` como
Kaggle Dataset separado. `load_raw` também baixa o CSV automaticamente se
não existir em `data/` (mesma conveniência do mini-projeto 2), então não é
preciso subir o dataset do Kaggle manualmente também.

Checklist de uso:
1. Ative *Settings → Internet → On* e *Accelerator → GPU*.
2. Rode as células na ordem — a primeira clona
   `https://github.com/jpbezerra/redes-neurais.git` e instala o pacote
   `churn-telecom` (ajuste `REPO_URL` na célula se o repositório remoto
   tiver outro endereço).
3. As células seguintes instalam os pacotes que faltam (`tabpfn`, `pykan`,
   `tabkan`, `autogluon.tabular[mitra]`), treinam os 5 modelos e salvam
   cada um em `results/{model_id}/` (mesmo padrão model-saver de sempre).
4. Use "Save Version" → "Save & Run All (Commit)" para rodar em segundo
   plano sem depender da aba ficar aberta.
5. Baixe a pasta `results/` do commit e cole em `results/` aqui — o
   notebook de consolidação final só lê `results/`, não retreina nada.

## Modelos avançados — rodada de melhorias (para rodar no Kaggle)

`notebooks/06_modelos_melhorados.ipynb` (gerado por
`scripts/make_modelos_melhorados_notebook.py`). Parte do que a rodada
anterior mostrou — na avaliação em 5 partições STab e TabKAN lideraram, e
TabPFN/Mitra só foram bem com contexto sem duplicatas:

- **STab**: embedding por feature (FT-Transformer), parada/escolha da época
  pelo AUROC de validação, ReduceLROnPlateau, clipping; duas capacidades,
  a melhor (na validação) re-treinada com 5 sementes (bagging);
- **TabKAN / KAN**: mesmo critério de parada + scheduler; mais largura
  (TabKAN) e grade mais fina + weight decay (KAN);
- **TabPFN v2**: contexto sem duplicatas com 32 estimadores internos;
- **Mitra**: contexto sem duplicatas, 4 estimadores internos e 100 passos de
  fine-tuning (o padrão do AutoGluon é 1 estimador e 50 passos);
- **XGBoost**: configuração regularizada com o nº de árvores escolhido por
  early stopping no AUROC de validação (sem busca — a busca Optuna anterior
  sobreajustou à validação);
- **Ensembles**: média no espaço logit, membros escolhidos pelo AUROC de
  validação, incluindo as predições já salvas da rodada anterior;
- **Avaliação robusta pareada** (5 partições) de original vs. melhorado.

**Auditoria:** nada é reexecutado nem sobrescrito. As melhorias são opções
novas nos wrappers de `src/churn_telecom/models/`, com padrões que
reproduzem exatamente a rodada anterior; cada experimento grava um
`model_id` novo e o notebook aborta se o ID já existir em `results/`. Os
resultados vão para a branch `results/churn-modelos-melhorados`.

Os IDs da rodada anterior foram renomeados para nomes descritivos (sem
"kaggle"/"leva1"); o mapa antigo → novo está em `results/RENOMEACOES.md`.

### Rodada 3 — Optuna com procedimento único (células no fim do notebook 06)

A rodada 2 não trouxe ganho mensurável (5 partições: tudo entre KS 0.528 e
0.535, desvio ≈ 0.015). A rodada 3 aplica o **mesmo procedimento** a MLP, GB,
XGBoost, STab, TabKAN e KAN: Optuna (TPE, mesma semente, mesmo nº de trials),
objetivo AUROC de validação, early stopping pelo mesmo critério nas redes,
teste usado uma vez. Saídas: importância de cada hiperparâmetro (fANOVA,
`reports/tables/optuna_importancia_*.csv` +
`reports/figures/optuna_importancia_hiperparametros.png`) e avaliação em 5
partições padrão vs. Optuna (`reports/tables/efeito_otimizacao_e_codificacao.csv`).

**Codificação por família:** GB/XGBoost usam `Preprocessor(modo="arvores")`
(numéricas na escala original + código ordinal por categórica, 19 colunas);
as redes seguem com z-score + one-hot (40 colunas). As rodadas 1–2 usaram
one-hot também nas árvores — a avaliação robusta mede esse efeito isolado.
TabPFN/Mitra ficam fora da busca (pré-treinados, sem hiperparâmetros de treino).

Num novo "Run All", o notebook pula as etapas já versionadas (rodada 2 e
buscas já salvas); os resultados vão para a branch `results/churn-otimizacao-optuna`.

### Rodada 4 — o que influenciou de verdade (células no fim do notebook 06)

A rodada 3 deu ganhos pequenos, e os trials variam pouco (TabKAN/KAN: ~0.003 de
AUROC), então a importância fANOVA sozinha pode estar repartindo ruído. A
rodada 4 mede cada efeito contra a régua certa:
`ruido_semente_vs_hiperparametros.csv/.png` (variação entre trials vs. só por
semente), TabPFN com/sem duplicatas em 5 partições e
`fatores_que_influenciam_ks.csv/.png` — todos os fatores testados nas rodadas,
com diferença de KS **pareada** por partição e IC 95% (t, 4 g.l.).

Resultados (branch `results/churn-fatores-influencia`):

- **Contexto do TabPFN sem as duplicatas do oversampling: +0.038 de KS**
  (IC 95% [+0.027, +0.050]) — o maior efeito do projeto. Nesse modo o TabPFN
  chega a KS 0.538 em 5 partições, o melhor modelo isolado.
- **GB com Optuna: +0.010** (IC [+0.002, +0.018]) — único ganho de busca de
  hiperparâmetros fora do ruído.
- Ajuste manual do TabKAN: −0.002 com IC estreito (treino quase determinístico),
  irrelevante na prática.
- Os outros 13 fatores (algoritmo, codificação, Optuna nas redes, bagging,
  ensemble) ficam **dentro do ruído**. Com 16 testes, ~1 falso positivo é esperado.
- Ruído de semente: nas árvores, a variação entre trials é 11–14× a de semente
  (os hiperparâmetros importam); em MLP/STab ~2× e no KAN 0.6× (a busca varia
  o resultado tanto quanto trocar a semente).

### Rodada 5 — limiar, stacking, especialistas e vazamento (células no fim do notebook 06)

Implementa os "Experimentos propostos" abaixo, nas mesmas 5 partições:
acurácia com o limiar escolhido na validação natural
(`acuracia_limiar_validacao_*.csv/.png`), stacking por regressão logística e
um XGBoost por tipo de contrato com teste pareado
(`fatores_rodada5_stacking_especialistas.csv/.png`), e a demonstração de
vazamento, com SMOTE/duplicação antes vs. depois da separação
(`demonstracao_vazamento_*.csv`, `demonstracao_vazamento.png`). As
probabilidades de todos os modelos ficam em `predicoes_5particoes_rodada5.csv`.

Resultados (branch `results/churn-limiar-stacking-vazamento`):

- **Limiar escolhido na validação: +3,7 a +8 pontos de acurácia** sobre o
  limiar 0.5 (efeito real em todos os modelos treinados balanceados). Todos
  chegam a **80,0–80,5%** (piso 73,4%, teto 80,4–80,9%). O TabPFN sem cópias
  já fica em 80,4% no 0.5, porque treina com a proporção real.
- **Stacking, média de logits e especialistas por contrato: dentro do ruído**
  em KS e em acurácia (ganhos de −0,001 a +0,003 de KS).
- **Vazamento:** com SMOTE antes da separação, o mesmo XGBoost vai de
  AUROC 0,845 / KS 0,54 para **AUROC 0,932 / KS 0,70**, com 84,9% de acurácia
  num teste 50/50. Com duplicação antes da separação, KS 0,57. Aplicado só no
  treino, o SMOTE não difere da duplicação.

### Rodada 6 — balanceamento do treino, interações e TabPFN

Com referências re-treinadas na mesma execução e teste pareado:
(1) XGB/GB/MLP/STab treinados com duplicação vs. **sem cópias** vs. SMOTE,
motivado pelo maior efeito do projeto (tirar as cópias do contexto do TabPFN);
(2) **interações explícitas** (`Preprocessor(interacoes=True)`: contrato ×
pagamento, internet × suporte técnico, internet × segurança online);
(3) TabPFN com 32 estimadores e com codificação ordinal. Saídas:
`rodada6_resumo.csv`, `fatores_rodada6_balanceamento_interacoes_tabpfn.csv/.png`,
`predicoes_5particoes_rodada6.csv`.

Resultados (branch `results/churn-balanceamento-interacoes-tabpfn`): **nenhum
ganho de KS fora do ruído**. Treinar sem cópias deu o maior KS do projeto
(XGB 0,5387), mas o efeito é +0,003 com IC [−0,003, +0,009]. Sem cópias, os
modelos acertam ~80% já no limiar 0.5, porque aprendem a proporção real. O
SMOTE é sempre pior que a duplicação (no MLP, −0,009, efeito real). Interações
explícitas e as variantes do TabPFN não mudaram o resultado (±0,005).

### Modelos finais das rodadas 5–6

As rodadas 4–6 guardam só probabilidades e métricas (5 partições). As
últimas células do notebook 06 treinam cada variante nova na partição
principal e salvam o modelo em `results/{model_id}/`, no padrão das rodadas
1–3: `xgb|gb|mlp|stab_churn_optuna30trials_treino_sem_copias|treino_smote_*`,
`xgb|mlp|stab_churn_optuna30trials_interacoes_*`,
`tabpfn_v2_churn_contexto_original_8estimadores_ordinal`,
`tabpfn_v2_churn_contexto_sem_copias_exatas_8estimadores` (membro do stacking),
`xgb_churn_optuna30trials_especialistas_por_contrato_ordinal`,
`stacking_logistica_7modelos_churn` e `ensemble_media_logit_7modelos_churn`.
O `metadata.json` traz a acurácia no limiar da validação e o resumo das 5
partições.

Além disso, **todos os modelos das avaliações em 5 partições** (rodadas 3–6,
os re-treinos com 5 sementes da rodada 4 e os XGBoost da demonstração de
vazamento) são re-treinados e salvos em
`results/avaliacao_5_particoes/{rodada}/{nome_da_tabela}_particao{k}/`. O índice
`reports/tables/modelos_5_particoes_indice.csv` liga cada nome de tabela à sua
pasta e compara o KS reproduzido com o registrado na tabela original.
Configurações repetidas entre rodadas são treinadas uma vez só. Ficam de fora
os ~180 trials intermediários do Optuna. Branch:
`results/churn-modelos-salvos`.

Execução (sem falhas): 16 modelos finais e 220 modelos em 5 partições
(275 nomes de tabela, porque alguns nomes de rodadas diferentes são o mesmo
modelo; 59 MB). A reprodução bateu com as tabelas: o KS é idêntico em 272
de 275 entradas, e o desvio por semente da rodada 4 é idêntico nos 6
algoritmos. A única diferença é o KAN da partição 2 (+0,003, não
determinístico em GPU) e as duas combinações que o usam (≤ 0,001), nenhuma
grande o bastante para mudar uma conclusão. Num novo "Run All", tudo isso é
reaproveitado e nenhum modelo é re-treinado.

### Rodada 7 — TabPFN 2.5, CatBoost e GB com 100 trials

Mesmo procedimento pareado de 5 partições, testando:

- **TabPFN 2.5** contra o v2, one-hot e ordinal. É gated: exige o segredo
  `HF_TOKEN` (ou `TABPFN_TOKEN`) no Kaggle.
- **CatBoost**, com as categóricas tratadas nativamente (`models/boosting.py`),
  com duplicação e sem cópias, contra o XGB Optuna.
- **GB com busca Optuna de 100 trials** (antes, 30).

As referências são lidas dos modelos já salvos, e os modelos novos ficam em
`results/avaliacao_5_particoes/rodada7/`. Saídas: `rodada7_resumo.csv` e
`fatores_rodada7_tabpfn25_catboost_gb100.csv/.png`.

Resultados (branch `results/churn-tabpfn25-catboost-gb100`):
**nenhum ganho**.

- CatBoost com duplicação vs. XGB: +0,002 (ruído).
- CatBoost sem cópias vs. XGB sem cópias: −0,006 (efeito real, pior).
- GB com 100 trials: o AUROC de validação subiu de 0,8541 para 0,8549, mas
  o KS no teste mudou −0,0005 (ruído).
- O TabPFN 2.5 não rodou na rodada 7: a versão atual do pacote exige o
  `TABPFN_TOKEN` (chave de https://ux.priorlabs.ai), não o `HF_TOKEN`. Ele foi
  movido para uma etapa própria (rodada 7b, branch `results/churn-tabpfn25`) e
  rodou depois que o segredo foi configurado: 8 estimadores one-hot KS 0,5356
  (AUROC 0,8472), ordinal 0,5354, empatado com o TabPFN v2 (0,5364); ver
  `rodada7b_resumo.csv`.

### Rodada 8 — paciência em todos os algoritmos (orientação do professor)

`notebooks/07_rodada8_paciencia_kaggle.ipynb` (gerado por
`scripts/make_rodada8_notebooks.py`; lógica em `src/churn_telecom/rodada8.py`).

- **Nenhum algoritmo com nº fixo de épocas/árvores.** Redes param após 30 épocas
  sem melhora do AUROC de validação; boosting após 200 árvores sem melhora
  (o GB sklearn ganhou paciência em `models/boosting.py`; antes usava 100–209
  árvores fixas). Tetos de 3000 épocas / 20000 árvores só como trava,
  registrados em `teto_atingido`.
- **Etapas:** A) baseline com hiperparâmetros padrão + paciência, todos os
  algoritmos e variáveis; B) Optuna com paciência (sem épocas/árvores no
  espaço de busca); C) transformações das contínuas — faixas por quantil do
  treino (`Preprocessor(transformacao="faixas_adiciona"|"faixas_substitui")`) e
  `log1p(TotalCharges)`; D) XGB/GB/TabPFN re-treinados em treino+validação;
  E) ensembles com membros escolhidos pela validação. Comparações pareadas com
  IC 95% em `reports/tables/rodada8_comparacoes_pareadas.csv`.
- **Retomável:** cada (configuração, partição) é salva ao terminar; se a
  sessão do Kaggle esgotar, rodar de novo continua de onde parou (os
  resultados parciais voltam da branch `results/churn-rodada8-paciencia`).
- **Correção do KS:** `ks_statistic` passou a avaliar só os fins de grupos de
  scores empatados (antes, a ordem arbitrária dentro de um empate podia inflar
  o KS). Valores das rodadas antigas ficam como foram registrados.

**Resultados** (branch `results/churn-rodada8-paciencia`, 41 configurações × 5
partições, sem falhas, nenhum teto de épocas/árvores atingido):

- **Paciência vs. épocas/árvores fixas (rodada 3): nenhuma diferença fora do
  ruído** nos 6 algoritmos (Δ KS de −0,003 a +0,007). Os tetos antigos já não
  limitavam: com paciência, as redes param cedo (MLP padrão ~10 épocas, KAN
  ~6–8, STab ~11–37) e o boosting em 50–130 árvores (CatBoost ~430).
- **Melhor KS médio do projeto: 0,5409** (MLP Optuna + `log1p(TotalCharges)`),
  seguido de XGB Optuna + faixas (0,5397). Contra o melhor anterior
  (XGB sem cópias, 0,5387): **+0,002, IC 95% [−0,007, +0,012] — ruído**. Com 41
  configurações, o 1º lugar também é favorecido pela sorte de partição.
- Efeitos dentro da rodada fora do ruído: log no MLP (+0,014 [+0,009, +0,019])
  e no TabKAN (+0,005), faixas acrescentadas no TabKAN (+0,006), Optuna no
  GB (+0,005) e no KAN (+0,007). Com 33 testes, ~1–2 falsos positivos são
  esperados. Nas árvores as faixas não mudam nada (GB: idêntico — a faixa é
  um corte da própria contínua).
- Treino + validação (XGB/GB/TabPFN) e ensembles: ruído (±0,004).
- Conclusão: o teto de KS ≈ 0,54 (AUROC ≈ 0,846) se mantém com treino
  correto por paciência, busca, transformações, mais dados e ensembles.

### Rodada 9 — busca ampla de hiperparâmetros (etapas F–G do notebook 07)

`src/churn_telecom/busca_ampla.py`. Para tentar passar do teto, a busca agora:

- cobre **todos os hiperparâmetros relevantes de cada biblioteca** (ex.: XGBoost
  `gamma`, `reg_alpha`, `colsample_bylevel/bynode`, `max_delta_step`,
  `scale_pos_weight`, `max_bin`, `grow_policy`; CatBoost `random_strength`,
  `bagging_temperature`, `border_count`, `auto_class_weights`, `grow_policy`;
  redes com profundidade, dropout, scheduler, clipping; TabPFN
  `softmax_temperature`, `average_before_softmax`, `balance_probabilities`);
- trata **escolhas de dados como hiperparâmetro**: treino com duplicação vs. sem
  cópias, transformação (nenhuma/log/faixas), a paciência e o critério de parada;
- usa como objetivo o **AUROC médio em 3 folds** de treino+validação da partição 0
  (a busca da rodada 8 olhava uma única validação — mais sujeita a sorte);
- é **retomável trial a trial** (journal do Optuna em `reports/tables/rodada9_optuna_*.journal`).

Saídas: melhor configuração de cada algoritmo em 5 partições
(`results/avaliacao_5_particoes/rodada9/`), importância fANOVA de cada
hiperparâmetro (`rodada9_importancia_hiperparametros.csv/.png`), qual valor de
cada hiperparâmetro categórico aparece entre os 20% melhores trials
(`rodada9_efeito_por_valor.csv`), ensembles com as rodadas 8–9 e comparações
pareadas (`rodada9_comparacoes_pareadas.csv`). Branch de resultados:
`results/churn-rodada9-busca-ampla`. A busca é longa (3 folds por trial): deve
precisar de 2–3 execuções no Kaggle, cada uma continuando de onde a anterior parou.

**Resultados** (as 8 buscas completas, em 2 execuções):

- **Novo melhor KS médio do projeto: 0,5436** (MLP da busca ampla: 2 camadas de
  443, `tanh`, `alpha` 0,008, treino sem cópias, `log1p(TotalCharges)`). Contra o
  MLP Optuna da rodada 8: +0,017, IC 95% [+0,007, +0,026] — **efeito real**.
  Contra o recorde anterior (MLP + log, 0,5409): +0,003, IC [−0,004, +0,009] — ruído.
- STab 0,5396, CatBoost 0,5372, KAN 0,5367, TabPFN 0,5360, GB 0,5349, XGB 0,5346,
  TabKAN 0,5343: nenhum difere da rodada 8 fora do ruído.
- Ensembles da etapa G (melhor de cada algoritmo 0,5387; top-3 pela validação
  0,5376): ruído contra o melhor modelo individual. Os membros erram nos mesmos
  clientes.
- **Treinar sem as cópias do oversampling** foi escolhido pelas 6 buscas e é o
  achado mais consistente: 100% dos 20% melhores trials de cada algoritmo usam
  treino sem cópias, 0% a duplicação. Parada pelo AUROC de validação venceu a
  cross-entropy nas 3 redes. GB e XGBoost escolheram profundidade 2 e o CatBoost, 3 (o problema é
  quase aditivo).
- Hiperparâmetros que mais importam (fANOVA): regularização — `alpha` no MLP
  (62%), `weight_decay` no TabKAN (64%), `l2_leaf_reg` no CatBoost (46%); `lr`
  no STab; `learning_rate`/`max_depth` no GB; no XGB a importância se espalha
  (`gamma` 22%).

**Etapa H — bagging de sementes** (adicionada após a 1ª execução): como a busca
já colocou os hiperparâmetros no lugar e o que sobra é variância de treino (o
desvio entre partições, ~0,018, é maior que a diferença entre algoritmos), a
melhor configuração de cada algoritmo (exceto TabPFN, que já faz ensemble
interno) é treinada com 5 sementes por partição e combinada pela média dos
logits (`{alg}_busca_ampla_bagging5`). Os ensembles da etapa G passam a
considerar esses modelos também.

**Resultados da etapa H** (3ª execução no Kaggle, versão 15; 5 sementes vs. 1,
mesmas partições):

| Algoritmo | 5 sementes | 1 semente | Δ KS | IC 95% |
|---|---|---|---|---|
| MLP | 0,5434 | 0,5436 | −0,000 | [−0,003, +0,003] |
| KAN | 0,5423 | 0,5367 | **+0,006** | **[+0,002, +0,009]** |
| STab | 0,5386 | 0,5396 | −0,001 | [−0,006, +0,004] |
| XGBoost | 0,5378 | 0,5346 | +0,003 | [−0,003, +0,009] |
| TabKAN | 0,5367 | 0,5343 | +0,002 | [−0,004, +0,009] |
| CatBoost | 0,5352 | 0,5372 | −0,002 | [−0,006, +0,002] |
| GB | 0,5350 | 0,5349 | +0,000 | [−0,003, +0,004] |

- Só o KAN (o mais instável entre sementes) melhora fora do ruído, e mesmo
  assim fica abaixo do MLP. Com 7 testes, um falso positivo é esperado.
- O melhor modelo não muda: **MLP da busca ampla, KS 0,5436**. O bagging não
  passa do teto de ~0,54, e este era o último experimento previsto.
- Os ensembles da etapa G já existiam da execução anterior e não foram
  recalculados com os membros `_bagging5`.

### Referências: regressão logística e sorte da divisão

`python -m churn_telecom.referencia` (local, CPU, poucos minutos):

- **Regressão logística** nas mesmas 5 partições (C e `log1p` escolhidos pela
  validação, treino sem cópias): **KS 0,540**. É o 2º lugar, à frente de STab,
  XGBoost, CatBoost, TabPFN, KAN e GB (todos ruído contra ela). Só o MLP da
  busca ampla a supera: +0,004, IC 95% [+0,00004, +0,007]. O problema é quase
  linear, e o teto está na informação das variáveis.
- **Sorte da divisão:** um KS medido numa única divisão treino/teste aleatória
  depende de qual divisão saiu. Com a mesma regressão logística em 300
  divisões 80/20 diferentes, o KS de teste tem média 0,541, desvio 0,021,
  p90 0,567 e máximo 0,613. Por isso o projeto compara modelos pela média em
  5 partições, com teste pareado. Saídas: `reports/figures/sorte_divisao_unica.png` e
  `reports/tables/sorte_divisao_unica_logistica.csv` (notebook 08).

### Relatório complementar — cada partição como divisão única

`python -m churn_telecom.particao_unica` lê cada uma das 5 partições como se
fosse a única divisão treino/teste, para comparar com resultados reportados numa
divisão só. É complementar ao relatório principal e só acrescenta arquivos
`reports/{tables,figures}/particao_unica_*` (seção no fim do notebook 08).

- **Seleção pela validação** (o resultado honesto de uma divisão única): o
  modelo de maior AUROC de validação em cada partição tem KS de teste 0,514,
  0,545, **0,562**, 0,526 e 0,534 (média 0,536).
- **Melhor de cada algoritmo, partição a partição:** a partição 2 é a mais
  favorável para quase todos. MLP 0,569; regressão logística e STab 0,562;
  CatBoost e ensemble 0,560. Na partição 0, todos ficam entre 0,51 e 0,52.
- **Maior KS de teste por algoritmo**, entre todas as configurações e partições
  (escolhido olhando o teste, otimista): MLP 0,571 (bagging), STab 0,565
  (bagging), ensemble 0,564, GB/CatBoost/XGB/regressão logística 0,562.

### Curva de aprendizado e lift

`python -m churn_telecom.curva_aprendizado` (local, CPU, ~15 min). Saídas:
`reports/tables/curva_aprendizado_*.csv`, `lift_*.csv` e as figuras
`curva_aprendizado_ks.png` e `lift_por_faixa_de_risco.png`.

- **Curva de aprendizado** (regressão logística e MLP da busca ampla, 20% a
  100% do treino sem cópias, mesmas validação e teste): o KS sobe até ~2.800
  clientes (MLP 0,530 → 0,544) e fica plano daí em diante (MLP 80% → 100%:
  −0,001, IC 95% [−0,019, +0,018]; logística 0,545 → 0,540). Mais dados do
  mesmo tipo não devem subir o KS: o teto está na informação das variáveis.
- **Lift** (predições salvas dos modelos oficiais, sem retreino): contatando os
  10% de maior risco, o MLP acha 29% dos churns (lift 2,9×); nos 20%, 51%
  (2,5×); nos 30%, 67% (2,2×). Precisão nos 5% de maior risco: 88%. MLP,
  logística, KAN e XGBoost ficam a ±0,01 de recall um do outro.

### Análise — melhor de cada algoritmo

`notebooks/08_analise_resultados.ipynb` (roda local, não treina): lê todas as
avaliações em 5 partições de `results/avaliacao_5_particoes/` e mostra, por
algoritmo, a configuração de maior KS médio com hiperparâmetros, protocolo e nº
de configurações testadas (`src/churn_telecom/relatorio.py`; saídas
`reports/tables/melhores_por_algoritmo.csv` e
`reports/figures/melhores_por_algoritmo_ks.png`).

**Organização de `results/`:** `results/avaliacao_5_particoes/{rodada}/` é a
fonte de verdade para comparar modelos (5 réplicas de cada configuração); as
pastas no topo de `results/` são o modelo da partição 0 das rodadas 1–6. A
rodada 8 grava só em `avaliacao_5_particoes/rodada8/` (a partição 0 já está lá).

## Pontos de melhoria possíveis

Levantamento do que ainda pode ser feito, a partir dos resultados das rodadas
1–4 e de uma pesquisa na literatura. Os experimentos propostos no fim da
seção estão na rodada 5.

### Onde estamos (o teto atual)

- Todos os modelos convergem para **AUROC ≈ 0.847 e KS ≈ 0.54** (5 partições),
  de árvores a transformers e modelos pré-treinados (TabPFN). O Mitra só foi
  avaliado na partição 0 (KS 0,533 sem duplicatas; ver documentação).
- **Acurácia no teste** (distribuição real, 73,4% de não-churn):
  - **73,4%** chutando sempre "não cancela";
  - **72–77%** no limiar 0.5 (modelos treinados com duplicação) — baixo de propósito, porque o treino
    balanceado faz os modelos marcarem muito churn (recall ~75%);
  - **80,0–80,7%** com o limiar escolhido na validação para maximizar acurácia
    (todos os modelos competitivos empatados);
  - **80,4–80,9%** de teto escolhendo o limiar no próprio teste (só referência).
- Dezenas de configurações diferentes empatando no mesmo lugar indicam que o
  limite está na **informação das 19 variáveis**, não na escolha do modelo.
  Como o projeto se mantém no dataset do enunciado (ver "Dados externos"),
  as melhorias abaixo trabalham dentro desse limite.

### Cuidado com os 92–96% citados para este dataset

Resultados muito acima de ~82% de acurácia neste problema costumam ter
uma destas origens, e nenhuma é um modelo melhor no mesmo problema:

1. **Oversampling (SMOTE etc.) antes de separar o teste.** As linhas
   sintéticas são geradas a partir de linhas que vão parar no teste, e o
   modelo é avaliado em quase-cópias do que viu no treino. Em uma
   reanálise de um estudo médico, a acurácia caiu de ~99% para ~80% ao
   restringir o SMOTE ao treino
   ([PMC12842384](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12842384/));
   o efeito é reproduzido em experimentos controlados
   ([arXiv 2401.13796](https://arxiv.org/pdf/2401.13796)) e documentado em
   vários estudos publicados
   ([Princeton](https://reproducible.cs.princeton.edu/predicting-hits.html)).
   Trabalhos com 96% ([TEM Journal](https://temjournal.com/content/133/TEMJournalAugust2024_1927_1936.pdf))
   e 92,8% ([UMN](https://kc.umn.ac.id/id/eprint/47375/)) usam SMOTE sem
   deixar claro onde ele foi aplicado. Este pipeline aplica oversampling
   **só em treino/validação**, com o teste sempre na distribuição real.
2. **Versão expandida do dataset da IBM com colunas que vazam o alvo**
   ([11.1.3](https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113)):
   ela traz, entre outras, o **Churn Score** (saída de um modelo da IBM
   construído com os fatores de churn), Satisfaction Score, CLTV e Churn
   Reason (só preenchido para quem saiu). Com essas colunas o modelo
   praticamente recebe a resposta.
3. **Kaggle Playground (março/2026)**: vencida com um stack de 4 níveis e
   150 modelos ([NVIDIA](https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/)),
   com soluções simples em AUROC ~0.91
   ([Hugging Face](https://huggingface.co/NathanSJSU01/xgboost_churn_detection)).
   Mas as séries Playground usam dados **gerados sinteticamente** a partir
   do original, maiores e com outra distribuição — não comparável.

### Melhorias com ganho esperado (da maior para a menor evidência)

| Técnica | Ganho esperado | Observação |
|---|---|---|
| **Ajustar o limiar de decisão** (escolhido na validação) | **+3 pontos de acurácia** (77% → 80,5%) | Já medido nas predições salvas. Maior alavanca de acurácia disponível; não muda KS/AUROC. Basta reportar a acurácia neste limiar ao lado do KS |
| **Stacking** (meta-modelo treinado nas predições fora da amostra dos outros) | +0.002–0.005 de AUROC | É o que vence competições, mas exige modelos que erram em clientes diferentes. Os nossos são muito correlacionados: a média em ensemble não ganhou nada no teste pareado (+0.0001) |
| **Interações explícitas** (contrato × forma de pagamento, fibra × sem suporte técnico, etc.) | pequeno | Ajudam principalmente as redes; GB/XGBoost já aprendem interações sozinhos. As 3 features derivadas já testadas (`charges_per_tenure`, `n_servicos_adicionais`, `tenure_bucket`) não ajudaram |

### Ideias avaliadas, com baixa expectativa de ganho

- **Um modelo especializado em churn=Não e outro em churn=Sim, combinados.**
  Num problema binário, um classificador que separa Não de Sim já é bom nas
  duas classes; treinar cada classe separadamente (modelos generativos ou de
  uma classe só) costuma ser pior que o discriminativo direto. As variantes
  que fazem sentido são:
  - **especialistas por segmento** (ex.: um modelo por tipo de contrato — o
    churn é muito diferente entre mensal e bianual), mas árvores já dividem
    por contrato sozinhas;
  - **cascata** (o 1º modelo descarta os casos fáceis, o 2º decide os
    difíceis), que raramente supera um GBDT em dados deste tamanho — árvores
    continuam o estado da arte em dados tabulares médios (~10 mil linhas;
    [Grinsztajn et al., NeurIPS 2022](https://arxiv.org/abs/2207.08815v1)).
- **Dados artificiais** (SMOTE, CTGAN, TabDDPM, aplicados só no treino).
  Na literatura, dado sintético raramente supera o real, o SMOTE é um
  baseline difícil de bater ([TabDDPM](https://arxiv.org/pdf/2209.15421)) e
  o CTGAN gera dados de baixa qualidade em avaliação sistemática
  ([arXiv 2402.06806](https://arxiv.org/pdf/2402.06806)). Gerar linhas novas
  não cria informação que as variáveis não têm. O mini-projeto 2
  (`03_gan_augmentation`) já explorou GAN para aumento de dados.
- **Mais busca de hiperparâmetros.** A rodada 4 mostrou que os ganhos da
  busca são da ordem do ruído de semente (exceção: GB, +0.010 de KS).

### Dados externos — considerado e descartado

Os clientes são **fictícios** (a IBM descreve o dataset como uma
[empresa de telecom fictícia com 7.043 clientes na Califórnia](https://www.ibm.com/docs/SSEP7J_11.1.0/com.ibm.swg.ba.cognos.ig_smples.doc/c_telco_dm_sam.html)),
então não há base externa real com esses clientes. A única opção seria a
versão expandida da própria IBM (idade, indicações, uso de dados, CEP etc.,
descartando as colunas que vazam o alvo). **Decisão: não usar** — mudaria o
problema em relação ao dataset de 21 colunas do enunciado, e a comparação
com o resto do projeto deixaria de valer.

### Experimentos propostos (implementados na rodada 5)

1. Acurácia com limiar escolhido na validação, reportada para todos os modelos.
2. Stacking e especialistas por segmento, no procedimento pareado de 5 partições.
3. **Demonstração controlada do vazamento**: o mesmo modelo com SMOTE antes da
   separação (com vazamento) vs. depois (correto), mostrando de onde vêm os
   "95%".

## Estrutura

```
churn-telecom/
├── data/                  # CSV bruto (não versionado)
├── src/churn_telecom/     # pacote importável (local e Kaggle)
│   ├── data.py            # carregamento bruto + split de 3 etapas
│   ├── features.py        # pré-processamento (fit só no treino)
│   ├── metrics.py         # KS (principal) + métricas secundárias
│   ├── checkpointing.py   # salvamento no padrão results/{model_id}/
│   ├── rodada8.py         # rodada 8: paciencia, Optuna, transformacoes, retomada
│   ├── relatorio.py       # melhor configuracao de cada algoritmo (tabela + figura)
│   ├── referencia.py      # regressao logistica de referencia + simulacao da sorte da divisao
│   ├── particao_unica.py  # relatorio complementar: cada particao como divisao unica
│   ├── stab_modulador.py  # STab da aula (modulador espacial) nas 5 particoes
│   ├── auditorias.py      # KS recalculado sem artefato de empates + equidade por grupo
│   └── models/            # mlp, boosting (GB/XGBoost/CatBoost), stab, tabkan, kan, tabpfn, mitra
├── scripts/                # geradores de notebook + runners (versionados)
├── notebooks/
├── results/                # artefatos de experimento (model-saver)
└── reports/{figures,tables}
```

## Como rodar

```bash
python3 scripts/eda.py                 # EDA (tabelas)
python3 scripts/make_eda_notebook.py          # gera notebooks/00_eda.ipynb
python3 scripts/pipeline_dados.py             # pipeline de dados (diagnósticos)
python3 scripts/make_pipeline_notebook.py     # gera notebooks/01_data_pipeline.ipynb
python3 scripts/treina_baselines.py            # treina e salva os baselines
python3 scripts/make_baselines_notebook.py        # gera notebooks/02_baselines.ipynb
python3 scripts/busca_hiperparametros.py mlp 20        # leva de busca Optuna (MLP)
python3 scripts/busca_hiperparametros.py gb 20         # leva de busca Optuna (Gradient Boosting)
python3 scripts/make_busca_hiperparametros_notebook.py        # gera notebooks/03_hyperparam_search.ipynb
python3 scripts/engenharia_features.py             # testa features derivadas (isoladas + combinação vencedora)
python3 scripts/make_engenharia_features_notebook.py        # gera notebooks/04_feature_engineering.ipynb
python3 scripts/smoke_test_modelos_avancados.py           # smoke test de instalação dos modelos avançados
python3 scripts/make_smoke_test_notebook.py        # gera notebooks/05_modelos_avancados_smoke_test.ipynb
python3 scripts/make_kaggle_notebook.py # gera notebooks/05_modelos_avancados_kaggle.ipynb (subir no Kaggle, não rodar aqui)
python3 src/churn_telecom/metrics.py          # self-test do KS
PYTHONPATH=src python3 -m churn_telecom.rodada8  # self-check (GB com paciencia + transformacoes)
PYTHONPATH=src python3 -m churn_telecom.busca_ampla  # self-check (busca ampla com CV + retomada)
python3 scripts/make_rodada8_notebooks.py     # gera notebooks 07 (Kaggle) e 08 (analise)
python3 scripts/make_stab_mitra_notebook.py    # gera notebooks/09_stab_modulador_mitra_kaggle.ipynb (Kaggle, GPU): STab da aula + Mitra em 5 particoes
python3 scripts/make_modelos_melhorados_notebook.py  # gera notebooks/06_modelos_melhorados.ipynb (Kaggle)

# No Kaggle (apos subir os datasets, ver secao acima):
python3 scripts/treina_modelos_avancados_kaggle.py   # ou rode notebooks/05_modelos_avancados_kaggle.ipynb celula a celula
```

## Convenções

Seguindo os mesmos padrões de `miniprojeto/mp1-cifar10` e
`miniprojeto/mp2-lstm-bitcoin`: pacote por etapa em `src/`, notebooks gerados
por script, experimentos salvos via skill model-saver em `results/`, nada de
jargão de sessão nos nomes (sempre descritivo), disciplina anti-vazamento
(scaler/encoder ajustado só no treino), levas sucessivas de experimentos.

**Etapa J — STab da aula (modulador espacial) e Mitra em 5 partições** (`notebooks/09_stab_modulador_mitra_kaggle.ipynb`,
pasta `results/avaliacao_5_particoes/rodada9/`, comparações em `reports/tables/rodada9_stab_modulador_mitra_comparacoes.csv`):

| Modelo | KS (5 partições) | AUROC |
|---|---|---|
| STab modulador espacial (hiperparâmetros da busca ampla) | 0,5395 ± 0,017 | 0,8444 |
| STab modulador espacial (configuração padrão) | 0,5352 ± 0,019 | 0,8424 |
| Mitra sem cópias (contexto sem duplicatas) | 0,5346 ± 0,016 | 0,8452 |

- O modulador espacial **não muda nada**: Δ KS contra o STab da busca ampla = −0,0001, IC 95% [−0,013, +0,013]; contra a logística, −0,0006 (ruído).
- O Mitra em 5 partições fica **abaixo** do MLP da busca ampla (Δ −0,009, IC [−0,018, −0,0002]) e é ruído contra STab e logística. O 0,5332 da partição 0 era sorte da divisão.
- Nenhum modelo novo passa do teto de ~0,54; o melhor continua sendo o MLP da busca ampla (0,5436). As redes STab param muito cedo (melhor época 2–12).
