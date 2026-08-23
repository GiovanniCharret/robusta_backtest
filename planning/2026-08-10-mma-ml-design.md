# Design — Modelo ML #1: gatilhos da `mma` → retorno futuro (PETR4)

**Data:** 2026-08-10 · **Status:** aprovado (brainstorming) · **Próximo:** plano de implementação (`PLAN.md`)

Este é o primeiro entregável do **rebuild #2** do ROBUSTA — agora um modelo de *machine learning*
interpretável, inspirado em `minhas_notas/notes_regression_model/machine_learning`. Ele substitui a
abordagem do rebuild #1 (arquivado em `scripts legados/`) e é guiado pela crítica de
`planning/ADVERSARIAL_REVIEW.md`, cujos pontos são tratados como requisitos, não como opinião.

## 1. Objetivo

Aprender, num único ativo líquido (**PETR4**), a construir um modelo **interpretável** que relaciona
os **gatilhos da média móvel simples (`mma`)** ao **retorno futuro contínuo**. O foco é o *método*
(engenharia de features → poda de colinearidade → validação temporal honesta → OLS interpretável),
não a busca por um sinal vencedor. É a fundação sobre a qual as fases seguintes (regularização;
features cross-asset BOVA11/SMAL11) serão construídas.

## 2. Decisões do brainstorming (fechadas)

| Decisão | Escolha | Por quê |
|---|---|---|
| O que o modelo aprende | Matriz de sinais mma: linha = 1 dia, muitas features, alvo = retorno | Coloca a colinearidade (ponto 2 do usuário) no centro |
| Ativo | PETR4 (`.SA`), ~10 anos, ticker único | Realista e líquido; sem pooling/survivorship nesta fase de aprendizado |
| Alvo | `ret_20d`, `ret_45d`, `ret_90d` (3 modelos OLS) | Ponto 1: retorno contínuo, **sem** `y_*d` |
| Features | Família **legada completa** (state/signal/persist × window × tol) + contínuas dist/slope | Testar o indicador como construído; sem controle de vol/retorno (mma puro) |
| Colinearidade | Correlação + VIF, poda manual → OLS | Literalmente o ponto 2; interpretável; estilo do notebook |
| Modelo | `statsmodels` OLS (coef, p-valor, R²) | Mais interpretável que `LinearRegression`; alinhado ao mandato |
| Validação | Split **temporal** + embargo + z-score só no treino | Correção adicionada por Claude; mata o *look-ahead* que o review condena |

## 3. Dados e alvo

- **`data.load_prices(ticker, period="10y")`** — único ponto de rede (yfinance). Normaliza para OHLCV
  ordenado por data ascendente. Adaptado do `data.py` legado (referência em `scripts legados/`).
- **`target.add_forward_returns(df, horizons=[20,45,90])`** — acrescenta `ret_{h}d = Close[t+h]/Close[t] − 1`.
  As últimas `h` linhas de cada coluna ficam `NaN` (sem futuro observável). **Nenhuma flag binária
  `y_{h}d`** é criada (ponto 1).

## 4. Matriz de features — a `mma` **como o legado a constrói**

Testamos os gatilhos **exatamente como parametrizados no legado** (`config.PARAM_GRIDS["mma"]`),
incluindo tolerância e persistência — não como um gatilho simples. Todas as colunas usam a lógica
*leakage-safe* do `mma.py` legado (o cruzamento exige referência **válida** em t−1 — sem onset
fantasma no warm-up).

**Grades (idênticas ao legado):**
- `window ∈ {10, 26, 50, 200}` · `tol ∈ {0.0, 0.015, 0.03}` · `persist ∈ {0, 1, 2, 3, 4}`

**Família legada — parametrizada por (window × tol):**

| Família | Coluna | Fórmula | Depende de | Tipo |
|---|---|---|---|---|
| Estado | `state_w{W}_t{tol}` | `1[Close > mma_w{W}·(1+tol)]` | window, tol | Int8 |
| Gatilho | `signal_w{W}_t{tol}` (= persist 0) | cruzamento de alta da banda | window, tol | Int8 |
| Persistência | `persist_w{W}_t{tol}_{k}`, k∈{1..4} | onset + k dias mantendo o estado (one-shot) | window, tol, k | Int8 |

→ por (window×tol): 1 state + 1 signal + 4 persist = **6 dummies**; × 4 janelas × 3 tols ≈ **72 dummies**.

**Contínuas (complemento robusto, independentes de `tol`):**

| Família | Coluna | Fórmula | Captura | Tipo |
|---|---|---|---|---|
| Distância | `dist_w{W}` | `Close / mma_w{W} − 1` | quão acima/abaixo da média | float |
| Inclinação | `slope_w{W}` | `mma_w{W} / mma_w{W}.shift(5) − 1` | a média está subindo? | float |

→ + 4 dist + 4 slope = **8 contínuas**. **Total ≈ 80 features**, fortemente sobrepostas (persist1≈persist2;
state a tol 0 ≈ tol 0.015; dist correlaciona com state). É esse excesso que a poda (§5) deve simplificar.

- **Motivo das contínuas:** a família legada é quase toda **dummy binária esparsa** (o `signal` dispara
  poucas vezes; `persist4` menos ainda) — a fragilidade de "evento raro" que o Adversarial Review
  condena. `dist`/`slope` dão sinal contínuo mais estável, sem remover nada do legado.
- **`features_mma.build_features(df, windows, tols, persists, slope_lag=5)`** devolve o `df` enriquecido
  **e** a lista de nomes das colunas de feature (o resto do pipeline não hardcoda strings).

## 5. Colinearidade (ponto 2)

Calculada **apenas sobre as features do conjunto de treino** (nunca sobre o teste — evita vazamento),
em três passos:

0. **`collinearity.drop_near_constant(X, min_events=MIN_EVENTS)`** — descarta dummies quase-constantes
   (ex.: `persist4` que quase nunca dispara). **Necessário antes do VIF**: uma coluna com variância ~0
   deixa a matriz de VIF singular/explode. Herdamos o guard de `min_events` do legado (evento raro =
   estimativa frágil — exatamente o que o Adversarial Review cobrava).
1. **`collinearity.correlation_report(X)`** — matriz de correlação de Pearson; lista os pares com
   `|r| > 0.8` (candidatos óbvios a redundância). Serve de diagnóstico (e de heatmap no relatório).
2. **`collinearity.prune_by_vif(X, vif_threshold=10.0)`** — calcula o VIF de cada feature; remove
   iterativamente a de **maior VIF** enquanto houver VIF > 10; recalcula a cada passo. Devolve
   `(X_reduzido, dropadas, tabela_vif_final)`.

O relatório final **declara o que caiu em cada passo e por quê** (interpretabilidade é requisito).

> **Nota honesta (registrada no review):** colinearidade afeta sobretudo a *estabilidade/leitura* dos
> coeficientes, não a *velocidade* de treino do OLS. A poda se justifica pela interpretabilidade —
> que é o mandato nº 1 do projeto.

## 6. Validação temporal honesta (correção anti-*look-ahead*)

O notebook de referência usa `train_test_split` **aleatório** — correto para dados i.i.d. (Titanic),
**errado para série temporal**. Substituímos por:

- **`ml_model.temporal_split(df, target_col, test_frac=0.2, embargo)`** — treino = 80% mais **antigo**,
  teste = 20% mais **recente**, sem embaralhar. `embargo = h` (o horizonte): descarta as `h` linhas na
  fronteira treino/teste, cujo alvo *forward* espiaria o período de teste.
- **`ml_model.standardize(X_train, X_test)`** — z-score com **média/desvio do treino** aplicados a
  ambos (coeficientes comparáveis entre features; zero vazamento das estatísticas do teste).

## 7. Modelo e avaliação

- **`ml_model.fit_ols(X_train_std, y_train)`** — `statsmodels` OLS com constante.
- **`ml_model.evaluate(res, X_train_std, y_train, X_test_std, y_test)`** — devolve
  `{r2_train, r2_test, n_train, n_test}` + coeficientes/p-valores.
- Relatório por horizonte contém: features **removidas** na poda, **tabela VIF** final,
  **coeficientes ordenados** (com p-valor), e **R² treino vs teste**. O *gap* treino−teste é o
  diagnóstico de overfit que o Adversarial Review exigia expor.

## 8. Estrutura de código (novo `src/`, TDD)

Funções **puras e testáveis** (fixtures sintéticas, offline) + um entrypoint fino de I/O:

```
src/robusta_ml/data.py           # load_prices (adaptado do legado; único ponto de rede)
src/robusta_ml/target.py         # add_forward_returns (só ret_{h}d)
src/robusta_ml/features_mma.py   # build_features → state/signal/persist × window × tol + dist/slope
src/robusta_ml/collinearity.py   # drop_near_constant + correlation_report + prune_by_vif
src/robusta_ml/ml_model.py       # temporal_split(embargo), standardize, fit_ols, evaluate
src/robusta_ml/run_mma_ml.py     # entrypoint: PETR4 → por horizonte → poda → fit → relatório
tests/…                       # TDD por função; sem rede (data.py não é unit-testado)
```

Convenções do projeto (CLAUDE.md) mantidas: toda função com docstring "por quê + fases numeradas",
todo passo comentado; `pyproject.toml` com `pythonpath=["src"]`, `testpaths=["tests"]`.

### Casos de teste-chave (TDD, dados sintéticos)
- **features (legado):** `state`/`signal` respeitam a banda de `tol` (Close acima de `mma·(1+tol)`);
  `signal` exige t−1 válido (sem onset no warm-up); `persist{k}` acende só no k-ésimo dia após um onset
  genuíno (one-shot, sem vazamento) — replicando os testes do `mma.py` legado.
- **features (contínuas):** `dist = Close/mma − 1` e `slope = mma/mma.shift(5) − 1` corretos.
- **target:** `ret_{h}d = Close[t+h]/Close[t] − 1`; últimas `h` linhas `NaN`.
- **drop_near_constant:** uma dummy com menos de `min_events` uns é removida antes do VIF.
- **temporal_split:** ordem cronológica; embargo remove exatamente as `h` linhas de fronteira; treino
  e teste sem sobreposição de índice.
- **standardize:** teste padronizado com estatísticas do **treino** (média do treino ≈ 0).
- **prune_by_vif:** com duas features quase idênticas, a redundante é removida; sobra 1.
- **fit/evaluate:** relação linear plantada é recuperada (coef certo, `r2_test` finito).

## 9. Fora de escopo agora — fases seguintes (irão para o `PLAN.md`)

- **Fase 2 — Regularização:** comparar OLS × Ridge × Lasso sobre o mesmo X (Ridge estabiliza
  colinear; Lasso seleciona sozinho). Referência: `Aula_2_comparacao_de_modelos.ipynb`.
- **Fase 3 (última, ponto 3) — Cross-asset:** features de **BOVA11/SMAL11** (contexto de mercado/small
  caps) e "desgastar" ainda mais a mma (mais janelas/tols) antes de explorar outros indicadores. A
  tolerância e a persistência já entram **agora** (fase 1), como você pediu — não ficam para cá.

> **Backlog aberto (crescerá muito).** Além das fases acima, virão muitas outras frentes. Uma já
> registrada: **dummies de rompimento SHORT** (lado vendido) — o espelho baixista da família atual
> (cruzamento para BAIXO de `mma·(1−tol)`, com `signal`/`persist` bearish). Hoje só modelamos o lado
> comprado (`state = Close > mma`); o short dobra a família de gatilhos e permite estudar quedas com o
> mesmo rigor. Itens novos entram aqui conforme surgirem, antes de virar tasks no `PLAN.md`.

## 10. Critérios de sucesso (verificáveis)

1. `uv run pytest` verde, cobrindo os casos do §8.
2. `run_mma_ml` roda em PETR4 e emite, por horizonte, o relatório do §7.
3. **Sem vazamento:** split temporal + embargo + padronização só no treino, provados por teste.
4. A poda de colinearidade remove, de forma demonstrável, features redundantes e **explica** cada corte.
5. R² de treino e de teste reportados lado a lado (sem esconder o *gap*).
