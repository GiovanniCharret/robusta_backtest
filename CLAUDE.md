# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

A ground-up rebuild of **ROBUSTA**, a legacy financial backtesting system. The goal is an
**effective, interpretable predictive model of technical indicators** (e.g. `mma50`, `mme50` —
simple and exponential moving averages and similar financial indicators).

The legacy system has scientific testing gaps (*"furos científicos de testes"*). The rebuild's
mandate is to close them while keeping the model **as simple as possible**:

- Test very few variables, but test them extensively. Interpretability is a first-class goal.
- Evaluate **stepwise forward and backward** variable selection.
- Study **causal relationships** between variables — avoid heuristics, think structurally.
- Compare regression models to find which work best.

**nota do usuário** O sistema legado tem furos científicos de testes. Vamos cobrí-los e criar um
modelo preditivo as simple as possible, mas eficaz de indicadores técnicos.

### Two rebuilds — only the second is live

- **Rebuild #1 (indicator sweep) — ARCHIVED.** The `robusta` package (ten indicator plug-ins,
  `summary_ALL.xlsx`, `run_all`, Phases 1–4) now lives in **`scripts legados/src/robusta/`**. It is
  *reference only*: do not extend it, do not import it, and `python -m robusta.run_all` will fail
  (`ModuleNotFoundError`) because it is no longer on the path. Its planning docs are in
  `planning/finished.read_only/`. Its `indicators/mma.py` is the behavioral spec that
  `robusta_ml/features_mma.py` reproduces.
- **Rebuild #2 (ML model) — ACTIVE.** Package **`src/robusta_ml/`**, **135 tests passing (offline)**.
  Entrypoint `python -m robusta_ml.run_mma_ml`. O trabalho de `feat/mma-ml` foi mesclado em `main`
  em 23/08/2026 (a branch padrão precisava do workflow do GitHub Actions); **novo trabalho continua
  em branch**, nunca direto na `main`.

**Fase atual (desde 05/11/2026): OBSERVAÇÃO.** O usuário está acompanhando a eficácia e a
usabilidade das telas v3 e v4 no uso real e vai trazer os dados. Nada muda no modelo enquanto
isso; as regras de leitura desses dados estão fixadas na seção "FASE DE OBSERVAÇÃO" do `PLAN.md`
(episódio de mercado como unidade, 45 pregões para cada resultado fechar, comparação com o placebo).

Durante a observação, uma frente só de laboratório foi aberta e **fechada** em 11/11/2026: medir o
papel **contra o Ibovespa** (razão papel ÷ índice, candidata à v5) não se separou do placebo, nem
com 5 nem com 95 papéis. Não reabrir sem decisão do usuário (ver `PLAN.md`). O usuário decidiu
**não** investigar janelas curtas contra longas: o número de janelas no extremo já serve de
confirmação no uso diário. A coluna "gráficos" da v3 existiu de 11 a 23/11/2026 e foi retirada por
excesso de detalhe; em 23/11/2026 saiu também o painel de papéis da triagem (v1), que passou a
baixar só o BOVA11.

**Revisão de 24 e 25/11/2026** (ver `PLAN.md`, seção da fase de observação): a árvore de decisão
**não** melhora a v3; a v1 exata **não** passa contra o placebo (valor-p 0,19), porque a divisão
única de 2021 em diante é curta; medida como a v3, só o **decil 9 do Ibovespa** passa a correção
("ganhar menos", não queda). Lá, a v1 passou a avisar esse limite e a pintar o decil 9 como alerta.
Atenção: com o BOVA11 e a média de 90, só **três** das cinco divisões têm treino (o escore começa em
abril de 2010); para as cinco, use o Ibovespa (`^BVSP`).

**Fase anterior (12/10 a 04/11/2026): EXPLORAÇÃO COM UM PAPEL SÓ.** Quatro páginas estão no ar (v1, v3, v4 e método); a v2 foi descontinuada em 04/11/2026, e a v4 (bancos e elétricas, decil 0) entrou no mesmo dia como hipótese em observação. Depois
de um mês de uso real, o usuário passou a testar ideias novas de forma barata: **só a VALE3, sempre
com o período `max`** do provedor de dados (nunca uma janela curta de pregões). `src/output/` foi
esvaziado por ele e recebe só os resultados da ideia em curso. Regras desta fase:

- Ideia nova se testa em roteiro de rascunho, **sem tocar no pacote nem na tela**, no mesmo
  protocolo de sempre (cinco divisões, regra ajustada só no treino, proteção por episódio).
- **Um papel serve para explorar, não para concluir.** O que parecer bom na VALE3 precisa replicar
  em GGBR4 e LREN3 com a hipótese travada antes — duas ideias já pareceram boas e não replicaram.
- O veredito de cada ideia entra na seção "FASE DE EXPLORAÇÃO NA VALE3" do `PLAN.md`, inclusive as
  rejeitadas e as abandonadas, para não serem refeitas.
- O usuário opera olhando os horizontes de 45 e 20 pregões; os mais curtos são reforço.

**🔴 Achado W (12/10/2026) — leia antes de usar qualquer número de proteção.** A proteção por
episódio (achados O a U, e a tela de gatilhos v2, já descontinuada) é em grande parte **efeito mecânico da contagem**:
séries de preços sem memória já devolvem 75% a 80%, contra a taxa-base de 52% a 55% usada como
barra. O tamanho do episódio depende do desfecho, e o teste de rotação não pegava isso. Regras que
valem daqui em diante:

- **Toda medida nova é comparada com o placebo de preços sem memória**, e não só com a taxa-base.
  Use o placebo que mantém o tamanho do movimento de cada dia e sorteia a direção; ao juntar papéis,
  sorteie **uma vez por data** para todos.
- **Meça por dia, não pela média do episódio.** O episódio serve só para contar observações
  independentes.
- O que sobrou é um **indício** (não um achado): contando dias, o excesso sobre a taxa-base cresce
  com a profundidade do corte — +4,2 pontos em 20 pregões e +7,3 em 45 no percentil de 2,5%, com o
  de 30% em zero —, mas só um de seis testes passa de 5% contra o placebo conjunto. É a **v3** da
  tela (`faixa_extrema.py` aqui, `gerar_extremos.py` lá).
- Os mesmos decis **não** indicam saída: o decil 9 não se separa do placebo.

**`planning/PLAN.md` is the source of truth — read its `## ✅ STATUS` section first.** It carries
the build history (Tasks 1–13, all done; the `- [ ]` checkboxes there are a historical record, not
a TODO list), the post-plan experiment table with verdicts, and the open backlog. Supporting docs:
`planning/ADVERSARIAL_REVIEW.md` (the critique that guides the rebuild) and
`planning/2026-08-10-mma-ml-design.md` (design doc).

## Documentation workflow (read this before doing anything)

All project documentation lives in `planning/`. The conventions are strict:

- **`planning/PLAN.md` is the single source of truth.** All decisions, phases, and progress
  tracking live here. Read it first, update it as work happens.
- **Never edit `planning/PROJECT_BUILDING.md`.** It is a human-owned checklist for deciding *what*
  to build (not a task list for the AI). Treat it as read-only reference.
- `planning/BEHAVIORAL_GUIDELINES.md` — behavioral rules that apply to all work here (see below).
- **`planning/REGRAS_DE_ESCRITA.md` — NO ABBREVIATIONS, ever, in prose.** Write every term out in
  full: "intervalo de confiança", never "IC"; "coeficiente de determinação", never a bare "R²";
  "fora da amostra", never "OOS". This applies to chat replies, planning docs, docstrings, code
  comments, console output and xlsx column descriptions. The user is learning, and unexplained
  acronyms stall the reading. The *only* exception is code identifiers and column names
  (`mma_dist_w50`, `ret_20d`, `VIF_THRESHOLD`), which are locked by another rule — but the prose
  explaining them must spell the concept out. That file carries the full glossary; when a term is
  missing from it, write it out in full **and add the row**.
- **`escrita_para_leitura_humana.md` (generic; moved on 26/11/2026 to the boilerplate repository https://github.com/GiovanniCharret/modelo_novos_projetos) and `planning/LEITURA_HUMANA_ROBUSTA.md`
  (this project) — read both before writing to the user.** Since 25/11/2026: English term kept with
  the Portuguese translation on first use; every finding, test or screen version is cited with
  **code + one-line label + location** (file and section title, or spreadsheet and sheet), because
  "achado W" is not in the user's working memory; and the user absorbs a new line of research in
  about a week, so **one front at a time**, recap before resuming, few new conclusions per reply.
  The second file holds the **findings map** — add a row whenever a test finishes.

## Behavioral guidelines (from planning/BEHAVIORAL_GUIDELINES.md)

These bias toward caution over speed; use judgment on trivial tasks.

- **Think before coding.** State assumptions explicitly; if uncertain, ask. If multiple
  interpretations exist, surface them — don't pick silently. If a simpler approach exists, say so.
- **Simplicity first.** Minimum code that solves the problem, nothing speculative. No abstractions
  for single-use code, no unrequested configurability. If 200 lines could be 50, rewrite.
- **Surgical changes.** Touch only what the task requires. Don't refactor working code or "improve"
  adjacent code. Match existing style. Mention unrelated dead code rather than deleting it. Every
  changed line should trace directly to the request.
- **Goal-driven execution.** Turn tasks into verifiable goals (e.g. "fix the bug" → "write a test
  that reproduces it, then make it pass"). State a brief numbered plan with a verify step each.
- **TDD.** Failing test → minimal implementation → green → commit. Tests are **offline by design**
  (synthetic fixtures); network lives only in `data.load_prices`, which is not unit-tested.

### Repositório irmão — a tela de publicação (⚠️ cópias que derivam)

A tela diária de triagem morava em `src/distribuicao/` e, em **23/08/2026**, virou um repositório
próprio: **[`charretia_previsor_movimentos_b3`](https://github.com/GiovanniCharret/charretia_previsor_movimentos_b3)**
(local: `C:\Users\gioch\Documents\Python_Projects\charretia_previsor_movimentos_b3`). Está **no ar**
em **https://giovannicharret.github.io/charretia_previsor_movimentos_b3/**, publicada por GitHub
Actions a cada push na `main` e às 18h30 de Brasília em dias úteis. Roda sozinho, e **não importa
`robusta_ml`** — carrega uma **cópia** dela.

O que está duplicado lá, em `nucleo/`:

| lá | daqui |
|---|---|
| `data.py`, `target.py`, `features_mma.py`, `qualidade_dados.py` | cópia literal de `src/robusta_ml/` |
| `faixas.py` | `add_dist_zscore`, `quantis_do_treino`, `atribui_faixa`, `conta_episodios`, `divide_por_calendario` de `extremos.py` |
| `config.py` | as constantes que as telas leem, em dois blocos — um por versão |

**Ao mudar qualquer um desses arquivos aqui, avise que a cópia de lá precisa ser refeita.** Enquanto
os dois viviam juntos, `tests/test_distribuicao_sincronizada.py` comparava os dois lados a cada
execução da suíte. Separados, o usuário optou (23/08/2026) por **resincronização manual**, com a
proveniência registrada no README de lá. Não existe mais nada automático avisando da deriva.

#### A segunda tela e o segundo artefato sincronizado (07/09/2026)

O site de lá passou a ter **três páginas**: `index.html` (triagem, a v1 — janela 90, horizonte 45,
inalterada), `alertas.html` (gatilhos de proteção, a v2 — os achados N a U) e `metodo.html` (o
registro das versões). Em 12/10/2026 entrou a quarta, `extremos.html` (faixa extrema, a v3 — o
indício do achado W), gerada por `gerar_extremos.py`. **Em 04/11/2026 a v2 foi descontinuada**
(decisão do usuário, depois de duas semanas de uso da v3, "mais criteriosa e melhor elaborada"):
`alertas.html`, `gerar_alertas.py` e `estudo/setups.csv` saíram de lá — o código fica no commit
`84bfcb5` de lá — e resta só o registro em `versoes.py`, publicado na página de método. O site
ficou com **três páginas** até a v4 entrar, no mesmo dia, como quarta (`setores.html`, gerada por
`gerar_setores.py`, bancos e elétricas no decil 0, "em observação"). O contador da barra de abas passou a ser o de destaques da faixa
extrema, gravado por `gerar_extremos.py`. Desde 13/10/2026
a lista de papéis das telas é `lista_tickers_liquidos.xlsx`, cópia de
`scripts legados/src/entrada/tickers_liquidos.xlsx` (100 papéis, coluna `ticker`). Os geradores são `gerar_tela.py`, `gerar_extremos.py`, `gerar_setores.py` e `gerar_metodo.py`;
`publicacao.py` carrega a barra de abas e a cópia dos estilos, comuns às três.

Isso criou uma **segunda obrigação de resincronização**, além do `nucleo/`:

| artefato | gerado por | quando refazer |
|---|---|---|
| `estudo/faixa_extrema_cortes.csv`, `faixa_extrema_medidas.csv` e `faixa_extrema_por_janela.csv` | `robusta_ml.faixa_extrema`, aqui | periodicamente, para os cortes acompanharem a história; sempre que a medida mudar; e sempre que a lista de papéis mudar |
| `estudo/setores_cortes.csv` e `setores_por_janela.csv` (v4) | `robusta_ml.setores_v4`, aqui | periodicamente, para os cortes acompanharem a história; a lista de 18 papéis é **travada** e não muda |
| `lista_tickers_liquidos.xlsx` | cópia manual de `scripts legados/src/entrada/tickers_liquidos.xlsx` | sempre que a lista daqui mudar |
| `nucleo/*.py` | cópia manual | ao mudar `data`, `target`, `features_mma`, `qualidade_dados` ou as funções de faixa |

O caminho, a partir da raiz **deste** repositório:

```powershell
$env:PYTHONPATH="src"; uv run python -m robusta_ml.faixa_extrema          # mede e exporta para lá
```

O comando grava os três arquivos e `estudo/PROVENIENCIA_FAIXA_EXTREMA.md` direto no repositório
irmão, carimbando a data, o commit daqui e **se havia alterações não commitadas** na ocasião — um
identificador de commit acompanhado de alterações locais não identifica o código que rodou.

⚠️ **Não rode mais `robusta_ml.exporta_setups`.** Ele alimentava só a v2 e recriaria lá
`estudo/setups.csv` e `estudo/PROVENIENCIA.md`, que nenhuma tela lê desde 04/11/2026. O módulo
continua aqui porque os achados N a U dependem dele para serem refeitos.

Duas coisas que a tela de lá **não faz**, e não devem ser "consertadas": ela não recalcula corte
(a lição veio da v2) (com a história curta que baixa, o corte da GGBR4 com janela 200 troca de sinal, de −2,010
para +0,465) e não roda varredura nenhuma. O laboratório mede; a aplicação lê.

A pasta `distribuicao/`, que serviu de rascunho da v2 entre 06 e 07/09/2026, **foi movida para lá e
deve ser apagada daqui** — mantê-la criaria uma terceira cópia do `nucleo/`.

## Files and folders that are NOT inputs

- `scripts legados/` — the legacy ROBUSTA notebook
  (`Robust Decisor -v11.4.2-- Age of Triggers-Persistence.ipynb`, ~1666 LOC) plus the archived
  rebuild #1 package. **Specification reference**, never edit.
- `minhas_notas/` — personal notes (regression-model study notebooks, operational manual PDF,
  HTML effectiveness examples).
- `bug_fix/` — workspace for isolating bug reproductions (currently empty).
- `src/output/` — generated xlsx/png artifacts, gitignored.

## Code architecture (`src/robusta_ml/`)

One **linear pipeline of pure, offline-testable functions** plus a thin I/O entrypoint. Every
feature step *adds columns to the same OHLCV "df-fundação"* rather than passing new objects around,
so any trading day can be reviewed row-by-row (a deliberate carry-over from the legacy notebook).

Module roles (import as `from robusta_ml.<mod> import ...`):

1. **`data.py`** — the *only* module that touches the network. `load_prices(ticker, period)`
   (yfinance, relative window like `"10y"`) plus the pure, unit-tested `normalize_ohlcv`.
2. **`target.py`** — `add_forward_returns(df, horizons)` appends `ret_{h}d = Close[t+h]/Close[t]−1`.
   **Continuous returns only** — the legacy `y_{h}d` sign flag was deliberately dropped.
3. **`features_mma.py`** — `build_features(df, windows, tols, persists, slope_lag)` returns
   `(df_enriquecido, feats)`. ⚠️ **Todas as funções aqui DEVOLVEM colunas; nenhuma escreve no
   DataFrame recebido** — acrescentar coluna a coluna fragmentava a estrutura interna do pandas e
   disparava `PerformanceWarning` na varredura de 198 janelas (corrigido em 07/09/2026, com dois
   testes de regressão). A média móvel de cada janela é calculada **uma vez** e passada aos dois
   auxiliares. `add_dist_zscore` e `add_forward_returns` seguem a mesma disciplina. Two helpers: `_add_continuous_columns` (`mma_dist_w{w}` = `Close/mma−1`,
   `mma_slope_w{w}` = `mma/mma.shift(slope_lag)−1`) and `_add_trigger_columns`
   (`mma_state_*`, `mma_signal_*`, `mma_persist_*_k{k}`, all Int8). `feats` **excludes** the
   intermediate value column `mma_w{w}` and OHLCV. The `signal` onset requires a *valid* reference
   on t−1, so no phantom warm-up onsets; `persist{k}` is one-shot, anchored on a genuine onset.
4. **`collinearity.py`** — three-stage pruning: `drop_near_constant` (no variance, or a 0/1 dummy
   with fewer than `min_events` ones), `correlation_report` (diagnostic pairs above threshold — not
   wired into the pipeline), and `prune_by_vif` (iteratively drops the highest-VIF column until all
   are under threshold; returns `(X, dropped, vif_table)`).
5. **`ml_model.py`** — `temporal_split(n, embargo, test_frac)` (train `[0, train_end)`, test
   `[test_start, n)`, the `embargo` rows between them discarded), `standardize` (train statistics
   applied to both sets; `dummy_cols` optionally exempted), `fit_ols` (statsmodels OLS with
   intercept), `evaluate` (train R² + **unclamped** test R², which may be negative — that is the
   honest number), and `directional_report` (sklearn `classification_report` on sign(pred) vs
   sign(actual); printed, not written to xlsx).
6. **`binning.py`** — the supervised-binning experiment: `fit_dist_bins` finds cut points for a
   `mma_dist` column with a shallow `DecisionTreeClassifier` on the **train** direction label,
   `apply_bins`/`transform_dist_bins` replace the continuous column with one-hot bins, `bin_labels`
   produces the human-readable single-column version for inspection. Gated by `config.BIN_DIST`.
7. **`viz.py`** — `surrogate_tree` (shallow `DecisionTreeRegressor` as a complementary non-linear
   lens over the same features) and `render_tree`, which always writes `.dot` and renders `.png` via
   the Graphviz binary when `dot` is on PATH, falling back to matplotlib otherwise.
8. **`mlp_compare.py`** — didactic experiment: OLS vs. a small neural net (`MLPRegressor`) over the
   *same* features, split and standardization, so only the model varies. Verdict: the net is **worse**
   out-of-sample (it memorizes train) — the problem was never model capacity, it is absence of signal.
9. **`sweep_windows.py`** — sweeps windows `[3..200]` **one at a time** (adjacent windows correlate
   ~0.99, so they cannot share a model — VIF would collapse them), measuring OLS and tree per window.
   Verdict: no window escapes R²≈0; the best window jumps 163→27→26 across horizons, i.e. noise.
10. **`extremos.py`** — the **tail** study, which produced finding L (see `PLAN.md`). Replaces R² with
    *mean forward return per bucket*: `add_dist_zscore` (dist ÷ rolling std — the operational
    definition of "too far"), `quantis_do_treino`/`atribui_faixa` (deciles with **train-only** cut
    points), `conta_episodios` (contiguous days count as **one** episode — the honest `n`) and
    `ic_bootstrap_blocos` (block bootstrap CI that returns **NaN when degenerate**, i.e. absence of an
    interval rather than a tight one). Uses `EXTREMOS_PERIOD="max"`, deliberately separate from the
    global `PERIOD` so the OLS pipeline is not silently altered.
11. **`sweep_decis.py`** — replaced R² with the **decile gradient** across windows 3–200, then grew
    into the toolbox for the protection criterion (findings N–R): `melhor_setup` (choose on train,
    report on test), `agrupa_episodios`, `_limite_inferior_proporcao` (exact Clopper-Pearson lower
    bound), `setup_mais_protegido` (the criterion in force — most episodes among those clearing the
    bar, where the bar is `max(0.5, the paper's own base rate)`), `divide_por_janela_calendario`
    (test closed on both sides) and `sweep_gradiente_encadeado` (walk-forward, accumulated or
    rolling training).
12. **`setup_por_papel.py`** — I/O shell over those pure functions: sweeps the grid, applies both
    criteria, runs the walk-forward and the rolling-training check, writes
    `setup_por_papel_{TICKER}.xlsx` (7 sheets) and three panels.
13. **`permutacao.py`** — the permutation test (finding Q). Null = **circular rotation** of the
    return series, never shuffling: rotation preserves the distribution, the local dependence of
    overlapping returns and the volatility clusters, breaking only the alignment with the event day.
    Two levels: `teste_permutacao` (marginal, treats the setup as pre-specified) and
    `teste_permutacao_busca_global` (redoes the whole 1,386-combination search inside each rotation
    — the honest one). Its statistic is the **lower bound**, not raw protection: raw protection
    saturates at 100% because some tiny-sample combination always hits everything.
14. **`triagem.py`** — the quality sieve plus both-tails profile over the 70 liquid tickers.
15. **`exporta_setups.py`** — ⚠️ **feeds only screen v2, discontinued on 04/11/2026; do not run it**
    (it would recreate files the sibling no longer reads). Formerly the bridge to the publication repository. Reads the `aprovados`
    sheet of `rank_protecao.xlsx`, keeps the fifteen columns the screen actually reads, drops rows
    without a measured cut point, and writes `estudo/setups.csv` plus `estudo/PROVENIENCIA.md` into
    the sibling repo — stamped with the date, this repo's commit, and **whether the working tree was
    dirty**. Pure functions `monta_tabela` and `texto_proveniencia` carry the rules; `main()` is the
    I/O shell.
16. **`faixa_extrema.py`** — the measure behind screen v3 (finding W). `cortes_faixa_extrema`
    (full-history thresholds of the 2.5% and 5% percentiles per window) and `mede_faixa_extrema`
    (walk-forward, train-only cuts, **frequency of positive forward return counted per DAY**, mean
    across nine pre-fixed windows; the lower bound uses the number of episodes only as sample size).
    With `por_janela=True` it also returns the per-window detail; `main()` exports the cuts, the
    aggregate, `faixa_extrema_por_janela.csv` (the screen shows the mean over the windows that are
    in the extreme TODAY) and `PROVENIENCIA_FAIXA_EXTREMA.md` into the sibling repo.
17. **`setores_v4.py`** — what screen v4 reads (bancos e elétricas, decil 0, horizon 45). The
    sector test of 04/11/2026 (see `PLAN.md`) found no difference between sectors and no survivor
    after correcting for 66 tests, but the lowest raw p-values were all in Energia Elétrica and
    Intermediários Financeiros. Those 18 papers are **locked** in `config.SETORES_V4` and tracked
    forward as a **hypothesis**. Reuses `cortes_faixa_extrema` and `mede_faixa_extrema` with
    `SETORES_PERCENTIL = 0.10` and `SETORES_HORIZONTE = 45`; `main()` writes `setores_cortes.csv`,
    `setores_por_janela.csv` (both with a `setor` column) and `PROVENIENCIA_SETORES.md` into the
    sibling repo.
18. **`run_mma_ml.py`** — the orchestration. `run_pipeline` (single ticker) and `run_pipeline_multi`
   (pooled panel) are **pure**: no network, no disk, so tests drive them with synthetic prices.
   `main()` is the I/O shell (download, xlsx, console, trees). `_write_report` is shared by both
   modes and emits sheets `coefs_{h}d` + `resumo` + `dicionário` (the last documents every `resumo`
   column, per project convention — `RESUMO_DICIONARIO` is that legend).

### The leak discipline (the point of the whole rebuild — do not break it)

Every anti-look-ahead rule is deliberate; a change that violates one invalidates the results:

- **Embargo = h.** `temporal_split(n, embargo=h)` throws away the `h` rows between train and test,
  because `ret_{h}d` at the end of train overlaps the start of test.
- **Feature pruning fits on train only.** `drop_near_constant` and `prune_by_vif` see `X_train`;
  the surviving `kept` column list is then *applied* to test.
- **Standardization uses train statistics only** for both sets.
- **Binning cut points come from train only** (target = train direction), then applied to both.
- **Pooling splits per ticker first, then stacks.** In `run_pipeline_multi`, each ticker gets its own
  train/test split with its own embargo, and only the train slices are concatenated — no ticker's
  future reaches any other ticker's training rows. This is valid because `dist`/`slope` are
  scale-free ratios and the triggers are 0/1, so rows are comparable across assets.
- **`dropna()` before splitting** removes the moving-average warm-up head and the last `h` rows
  (unknown forward return). `.astype(float)` after it is required: the Int8-nullable trigger dummies
  mixed with float64 columns would give dtype `object` and break statsmodels.

### Two run modes (`config.MULTI_TICKER`)

| | `False` (single ticker) | `True` (current — pooled panel) |
|---|---|---|
| data | `config.TICKER` | `config.TICKERS`, one model over stacked rows |
| feature dump | `mma_features_{TICKER}.xlsx` | `mma_features_{t}.xlsx` per ticker |
| report | `mma_ml_report[_binned_dist].xlsx` | `mma_ml_report_pooled_{n}tickers.xlsx` |
| surrogate trees | `tree_{TICKER}_{h}d.png/.dot` | not rendered |
| bin inspection | `mma_dist_bins_{TICKER}.xlsx` when `BIN_DIST` | not written |

Note the pooled report name does **not** encode `BIN_DIST`, so a binned pooled run overwrites the
continuous one — rename manually if comparing.

### Configuration

**All tunable knobs live in `src/robusta_ml/config.py`** — it is the source of truth; verify values
there rather than trusting any listing (including this file). Nothing is hardcoded in
`run_mma_ml.py`; `main()` passes every parameter down from `config`.

Decisions already made and empirically settled (see `planning/PLAN.md` §STATUS — **do not silently
re-litigate these**):

- `TOLS = [0.0]` and `PERSISTS = [1]` — the "lean mma". Tolerance bands and persistence levels 2–4
  added no consistency; the continuous `dist` already encodes "how far above" the average.
- `BIN_DIST = False` — supervised binning overfits (train R² up, test R² down).
- Bearish `signal_down`/`persist_down` dummies were implemented, tested, and **reverted**
  (commit `3fae6cf`) — they did not help.
- **Central honest result:** the pooled panel moves test R² from clearly negative to ≈0. The model
  stopped being *worse* than predicting the mean, but `mma` alone creates **no edge**. Directional
  accuracy of ~0.6–0.68 is a base-rate mirage (these blue chips mostly rose) — read the printed
  per-class precision/recall, not the accuracy.
- **The protection line of work (findings N–R, 30/08/2026) — read `PLAN.md` before touching it.**
  The user's criterion is **not** return: it is *"a strong technical trigger for not losing"*, with
  excess entering only as a 1% floor. Portfolio, fundamentals, risk sizing and macro are explicitly
  **out of scope here** — do not re-litigate that. What was established: searching for a per-paper
  setup by gradient **fails** (N); measuring protection per **episode** against the paper's own base
  rate **works** (O); walk-forward over 5,137 test sessions shows the protection crosses all five
  epochs while the **excess vanishes** (P), and rolling training does not break it (P.2); the
  permutation test corrected for the search gives **p = 0.0120** (Q); and with the 1% floor the
  survivors are two contiguous bands — horizon 45 / windows 56–61 and horizon 90 / windows 37–42 (R).
  Central sentence: **mma predicts the direction, not the magnitude.**
- **⚠️ That verdict is about the LINEAR conditional mean over ALL days — and only that.** Finding L
  (`extremos.py`, GGBR4, 26 years) shows that **conditioning on the tails** there *is* signal: an
  out-of-sample monotonic gradient (+5.5% at the most-negative decile → −1.9% at the most-positive),
  16 independent episodes, CIs excluding zero. R² measures variance explained across the whole
  sample, so an effect living in 10% of days barely moves it. Do not read "mma does not predict the
  mean return" as "mma says nothing" — the second claim is now **refuted**. See `PLAN.md` §Achado L,
  including its three caveats (short window carries the evidence, not w90/w200; recent-era
  dependence; possibly a risk premium rather than an anomaly).

## Python environment

The project uses [`uv`](https://docs.astral.sh/uv/). On Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # install uv (once)
.venv\Scripts\activate                # activate the venv
uv pip install <package>              # add a dependency
uv pip freeze > requirements.txt      # then freeze
```

Stack: pandas, numpy, statsmodels (OLS + VIF), scikit-learn (trees, `classification_report`),
yfinance (network, isolated), openpyxl (xlsx), matplotlib/graphviz (tree rendering).

## Commands

`pyproject.toml` sets `pythonpath = ["src"]` and `testpaths = ["tests"]`, so pytest needs no flags.

```powershell
uv run pytest                          # full suite (135 tests, offline — synthetic fixtures)
uv run pytest tests/test_run_mma_ml.py # one file
uv run pytest -k persist               # tests matching an expression
uv run pytest tests/test_ml_model.py::test_standardize_uses_train_stats_only -v   # one test

# Real pipeline: downloads prices, builds mma features, fits OLS per horizon, writes src/output/*.xlsx.
# `-m` needs src on PYTHONPATH (pytest's pythonpath setting does not apply); run from the project root:
$env:PYTHONPATH="src"; uv run python -m robusta_ml.run_mma_ml

# Busca do setup por papel: varre 198 janelas x 7 horizontes, aplica os dois critérios, roda a
# validação encadeada e o treino móvel. Escreve setup_por_papel_{TICKER}.xlsx e três painéis.
$env:PYTHONPATH="src"; uv run python -m robusta_ml.setup_por_papel

# Teste de permutação sobre a mesma grade (marginal por setup + corrigido pela busca inteira).
$env:PYTHONPATH="src"; uv run python -m robusta_ml.permutacao

# Ranking de proteção dos 70 papéis líquidos, e depois os cortes de decil que a aplicação lê.
# O segundo comando DEPENDE do primeiro: sem ele a coluna `corte` não existe.
$env:PYTHONPATH="src"; uv run python -m robusta_ml.rank_protecao
$env:PYTHONPATH="src"; uv run python -m robusta_ml.rank_protecao --cortes


# Mede e exporta a faixa extrema (percentis de 2,5% e 5%, por dia) — o que a tela v3 lê.
$env:PYTHONPATH="src"; uv run python -m robusta_ml.faixa_extrema

# Mede e exporta o decil 0 dos 18 bancos e elétricas — o que a tela v4 lê.
$env:PYTHONPATH="src"; uv run python -m robusta_ml.setores_v4
```

Tests mirror modules one-to-one (`tests/test_<module>.py`); add a test file alongside any new module.

## Project rules

- **Não faça alterações** em `planning/PROJECT_BUILDING.md`. Todas as decisões vivem em `planning/PLAN.md`.
- Toda a documentação estará em `planning/` e o key document is PLAN.md.
- Toda função com docstring explicando, nesta ordem: por que a função existe (o problema que ela
  resolve / o motivo de ser função separada); a lógica do input ao output, em fases numeradas
  (Entrada → Fase 1 → Fase 2 → … → Saída), descrevendo o que cada bloco transforma. Além disso,
  **toda linha de código comentada** — inclusive as que parecem óbvias.
- Docstrings, inline comments, console output, and xlsx column names are in **Portuguese**; keep
  writing them in Portuguese. Identifiers and column keys stay as-is (`mma_dist_w50`, `ret_20d`).
- Column-name convention is locked and used across every module: value (not a feature) `mma_w{w}`;
  features `mma_state_w{w}_t{tol}`, `mma_signal_w{w}_t{tol}`, `mma_persist_w{w}_t{tol}_k{k}` (Int8),
  `mma_dist_w{w}`, `mma_slope_w{w}` (float); target `ret_{h}d` (float).
- Work on a branch, never on `main` (current: `feat/melhor-setup-por-papel`).
