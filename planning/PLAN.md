# PLAN — ROBUSTA Rebuild

> Documento-fonte do projeto. Decisões e progresso vivem aqui.
> Glossário de status: `[ ]` pendente · `[x]` concluído · `[a]` anulado · `[f]` revisão futura · `[n]` não se aplica · `[r]` rollback/falhou.

## Documentos

- **Design (spec):** `planning/2026-06-29-robusta-rebuild-design.md`
- **Design Fase 3 (multi-indicador):** `planning/2026-07-01-multi-indicator-design.md`
- **Plano Fase 3 (implementação):** `planning/2026-07-07-multi-indicator-implementation-plan.md`
- **Plano de implementação:** `planning/2026-06-29-robusta-rebuild-plan.md`
- **Apoio visual (Fase 3):** `planning/fase3-plan-explainer.html` (os explainers das fases 1–2 foram removidos)
- **Mapa de testes:** `planning/TESTES.md` (cobertura das 7 fases + lacunas priorizadas)
- **Conclusões iniciais (Fases 3–4):** `planning/conclusoes_iniciais.md` (régua estatística,
  17 descobertas FDR, achados por replicação, auditoria por indicador e tese central)
- **Revisão web de indicadores/setups:** `planning/REVISAO_WEB_INDICARDORES.md` (o que falta
  testar, com parametrizações canônicas verificadas e priorização em 5 tiers) + apoio visual
  `planning/revisao-web-indicadores.html`

## Decisões travadas (2026-06-29)

- **Duas famílias de modelo por sweep:** Logística sobre `y_{h}d` (0/1, pseudo-R² McFadden) **e** OLS sobre `ret_{h}d` (contínuo, R² clássico). Summary em formato longo com coluna `family`.
- **Seleção de variáveis** (stepwise/Lasso/SFS dos notebooks) é **futuro** — precisa de multi-preditor.
- **Associação 2×2 (complementar):** nas linhas `logit`, o summary traz `odds_ratio`, `lift` e `fisher_p` (tabela rompimento × alta) — à prova de falha, e `odds_ratio` ≈ `exp(coef)`. NaN nas linhas `ols`.
- **Persistência do rompimento (`persist_k`) (2026-06-30):** nova dummy = rompeu **e** ficou `above` por mais `k` dias. Decisões travadas: (1) **ancoragem no dia da confirmação** (o k-ésimo dia após o rompimento) — usa só passado/presente, **sem vazamento** para o alvo; (2) **contagem**: `persist3` = rompimento + 3 dias acima = `streak==4`; `persist4` = rompimento + 4 = `streak==5`; (3) **one-shot** (um único 1 por rompimento, `streak == k+1`), não estado contínuo como no legado. Vira parâmetro `persist` do `mma` (`0` = rompimento puro), mais uma dimensão do grid; `sweep.py` não muda. Não é indicador novo.
- **Ticker único** via `yfinance`; carga parametrizada por ticker/período.
- Variável independente = **dummy de rompimento** (Close cruza a mma hoje, com tolerância).
- **Sweep** de parâmetros, 1 preditor por modelo agora; `fit_logit` aceita N preditores (stepwise futuro).
- Alvo = **retorno do Close** `Close[t+h]/Close[t]-1` (não da SMA); coluna contínua `ret_{h}d` fica ao lado do `y_{h}d` para revisão.
- **Um df-fundação** (OHLCV do yfinance) ao qual todos os cálculos **adicionam colunas** (igual ao legado), revisável linha a linha.
- **Duas saídas:** `output/analysis_mma.xlsx` (1 linha/dia, df-fundação enriquecido) e `output/summary_mma.xlsx` (1 linha/modelo; **2 abas: `summary` + `dicionário`** com a legenda das colunas). Formato **.xlsx** (engine openpyxl).
- Stack: `statsmodels`, `pandas`, `yfinance`, `pytest`, ambiente `uv`. Indicador como **plug-in**.

## Fase 0 — Planejamento

- [x] Design aprovado e documentado (spec).
- [x] Plano de implementação escrito (TDD, tarefas bite-sized).
- [x] HTML de apoio à decisão.

## Fase 1 — Implementação (rastreio por tarefa do plano)

Concluída em 2026-06-29 — **33 testes passando** (`uv run pytest`); e2e verificado em `^BVSP` (`period="10y"`, ~2483 dias, 150 modelos). Dados via `yfinance` por **janela relativa** (`period`, ex. "5y"/"10y"), não datas fixas.
Inclui as lacunas ALTA/MÉDIA de `TESTES.md` dobradas nos testes de cada fase.

- [x] T1 — Scaffolding & ambiente (git init, uv, pytest, fixtures). _smoke 2 testes_
- [x] T2 — `target.py` (rótulos binários deslocados). _5 testes_
- [x] T3 — `indicators/mma.py` + `base.py` (dummy de rompimento, plug-in). _5 testes_
- [x] T4 — `modeling.py` (logística + OLS + casos de borda). _6 testes_
- [x] T5 — `sweep.py` (grid → analysis + summary). _4 testes_
- [x] T6 — `data.py` (loader yfinance, rede isolada). _3 testes_
- [x] T7 — `run_mma.py` (entrypoint e2e → analysis_mma.xlsx + summary_mma.xlsx). _4 testes_

**Parâmetros ajustáveis:** todos centralizados em `src/robusta/config.py` (ticker, period, janelas da mma, tolerâncias, horizontes, min_events, pasta de saída). Edite lá — nenhum outro código precisa mudar.

**Rodar o pipeline real:** `$env:PYTHONPATH="src"; uv run python -m robusta.run_all` (PowerShell).
O entrypoint histórico `run_mma.py` foi **removido em 2026-07-11** — o par `analysis_mma`/`summary_mma`
sai do `run_all` (que roda os 10 indicadores e o `summary_ALL`).

## Fase 2 — Persistência do rompimento (`persist_k`)

Concluída em 2026-06-30 — **38 testes passando** (`uv run pytest`); e2e verificado em `^BVSP` (2483 dias, **216 modelos**). Detalhe das tarefas em `planning/2026-06-29-robusta-rebuild-plan.md` (Task 8). TDD, 1 commit.

- [x] Dummy `persist_k` no `mma.py` (`signal_col`/`add_columns` ganham `persist`; one-shot na confirmação, `streak == k+1`).
- [x] `config.PERSISTENCES = [0, 3, 4]` (0 = rompimento puro).
- [x] Grid `{window, tol, persist}` em `run_mma` (sweep inalterado); coluna `persist` no summary + linha no `dicionário`.
- [x] Testes (mma, config, e2e) verdes. Grid: 4×3×3×3×2 = **216 linhas** de summary.

## Fase 3 — Multi-indicador + summary unificado

Spec aprovado em 2026-07-01: `planning/2026-07-01-multi-indicator-design.md`. Decisões travadas:
onset bullish como dummy (estado→transição); só bullish nesta passada; ranking do master por
**lift (logit) / coef (ols)**; **um módulo por indicador** (isolamento, duplicação aceita); config
com `INDICATORS` + `PARAM_GRIDS`. Roster (9 novos + mma): `mme, obv, vwap, alto_volume, exaustao_atr,
rsi, macd, donchian, bollinger`. Saídas: par por indicador + `summary_ALL.xlsx` (rankeável).

Decisões adicionais (2026-07-07/08, na revisão do plano): nomes harmonizados `*_state`/`*_signal`
(mma renomeado de `_above`/`_break`); grid **só** em `config.PARAM_GRIDS` (sem `PARAM_GRID` nos
módulos); saída plana em `output/` com sufixo (sem subpastas); **persist estendido aos 10 módulos**
(bloco de streak do mma sobre o `state` de cada um) — os 8 de regime varrem
`PERSISTENCES=[0,1,2,3,4]`, `alto_volume`/`exaustao_atr` ficam `[0]` (evento pontual);
`config.PERSISTENCES` atualizado de `[0,3,4]`. **`tolerancia_erro=0.005` do legado** (2026-07-10):
vira a dimensão `tol=[0.0, 0.005]` do grid de `exaustao_atr`/`alto_volume` (limiar
`≥ mult·ref·(1−tol)` — tol SUAVIZA, oposto do tol do mma); demais divergências vs legado
(só bullish; onset em vez de estado) são decisões do spec. **Confirmação de preço `confirm=[0..4]`**
(2026-07-10) nos 2 módulos de evento: evento no dia t + `Close[t+1..t+k] ≥ Close[t]`, dummy
one-shot em t+k — a variante de persistência que faz sentido onde o persist do estado não se
aplica. Master ≈ 1.290 linhas (215 combos × 3 × 2).

Concluída em 2026-07-11 — **94 testes passando** (`uv run pytest`); e2e verificado em `^BVSP`
(`period="10y"`, 2.484 dias, 10 indicadores, **1.290 linhas** em `summary_ALL.xlsx`; **21 arquivos**
em `output/`). Ranking conferido: dentro de `logit` a coluna `lift` desce (NaN ao final); dentro de
`ols` a coluna `coef` desce (NaN ao final); em `mma`, linhas com `persist` maior têm `n_eventos`
estritamente menor que o `persist=0` do mesmo combo (sanidade do subconjunto confirmada).

- [x] Spec revisado pelo usuário → plano de implementação escrito:
      `planning/2026-07-07-multi-indicator-implementation-plan.md` (15 tasks TDD).
- [x] `runner.py` genérico + `run_all.py` (baixa preços 1×, itera roster, gera master).
- [x] 9 módulos de indicador (cópia do padrão `mma`) + testes TDD por módulo.
- [x] `config.INDICATORS` / `config.PARAM_GRIDS` + fixture `synthetic_prices_volume`.

## Fase 4 — Painel multi-ticker (B3)

Concluída em 2026-07-11 (atividade pequena, sem plano formal — decisões na conversa):

- [x] Flag `config.MULTI_TICKER` (False = ticker único, comportamento original com 21 arquivos;
      True = lista da B3). Lista lida de `config.TICKERS_FILE` (`src/entrada/tickers_liquidos.xlsx`,
      coluna `tickers`, 70 tickers SEM sufixo) via `data.load_tickers`; sufixo do yfinance
      (`config.TICKER_SUFFIX = ".SA"`) aplicado só no download; a coluna `ticker` do master guarda
      o nome limpo (PETR4).
- [x] `run_all.run_all_multi` (pura, testável): varre (ticker × 10 indicadores), carimba a coluna
      `ticker` (1ª coluna) e grava **SÓ** o `summary_ALL.xlsx` único (~90 mil linhas com 70 tickers)
      — sem os pares por indicador (decisão: 70×21 ≈ 1.470 arquivos seria inviável). Entrada
      `ticker` no `dicionário`.
- [x] Falha de download (ex.: deslistado como NATU3) **pula o ticker**, registra no console e
      lista os pulados ao final — o run não morre por 1 ticker.
- [x] `OUTPUT_DIR` movido para `src/output/` (ao lado de `src/entrada/`); o `.gitignore`
      (`output/`) já cobre o novo caminho.
- [x] Testes: 101 passando (`load_tickers` + `run_all_multi` novos; `test_config` estendido).

## Backlog do review final da Fase 3 (2026-07-11)

Review de branch inteira (18 commits): pronto para merge, zero achados Critical/Important.
Itens de backlog, por relevância:

- [x] **Artefato de onset no warm-up** (todos os 10 módulos; pior no `rsi`): o 1º dia em que o
  estado fica válido-e-True após o warm-up de NaN dispara um onset "fantasma" (comparação com NaN
  vira False). No rsi (estado = RSI≥30, verdadeiro na maioria dos dias) isso ~garante 1 evento
  espúrio por série, inflando `n_eventos`. É semântica herdada da Fase 1 (decisão do plano, não
  bug). Corrigir nos 10 módulos de uma vez (ex.: mascarar onset quando o valor em t−1 é NaN),
  de preferência junto com a validação out-of-sample.
  Corrigido em 2026-07-11 (Task 16): onset exige ref válida em t−1; persist ancorado em onset
  genuíno via `onset.shift(persist)`; confirm herdou a correção; +10 testes
  `no_phantom_onset_at_warmup`; e2e re-verificado (1.290 linhas).
- [x] **Assimetria de baseline entre os 2 módulos de evento** — DECIDIDO (2026-07-11): é
  **intencional**. `exaustao_atr` compara com o ATR de ONTEM (`shift(1)`); `alto_volume` compara
  com média que inclui o próprio dia. Simetrizar deixaria os indicadores parecidos demais — a
  diferenciação é desejada. Documentado no design doc (§4, ressalva 4). Aprofundar testes/revisões
  apenas se um dos dois se destacar no ranking.
- [f] Higiene menor: comentário órfão em `tests/test_run_all.py` + guarda `assert notna` no teste de
  ranking; comentário desatualizado no topo de `run_mma.py`; `filterwarnings` nos 2 testes de borda
  do `test_modeling.py` (3 warnings pré-existentes da Fase 1; +4 desde a Task 16 em
  test_run_all/test_run_mma/test_runner — statsmodels reagindo a menos eventos após remover os
  fantasmas, esperado e não-bloqueante); nomes antigos "break/above" em nomes
  de testes do `test_mma.py`; injetar 1 pico de volume na fixture `synthetic_prices_volume` para os
  2 testes genéricos de av/ea deixarem de passar com 0 eventos (decisão de 2026-07-11 mantida).

## Itens futuros (fora desta fase)

- [f] Validação out-of-sample (split temporal / walk-forward).
- [f] Painel multi-ticker (empilhamento).
- [f] Multi-preditor + stepwise forward/backward.
- [f] Novos indicadores (mme, obv) via plug-ins.
- [ ] Preparar GitHub remoto e revisar `.gitignore` (ref. PROJECT_BUILDING).
- [ ] `planning/ADVERSARIAL_REVIEW.md` e `planning/TESTES.md` (ref. PROJECT_BUILDING).
