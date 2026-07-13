# REVISÃO WEB — Indicadores e setups que faltam testar (2026-07-12)

> **Metodologia:** pesquisa profunda multi-fonte (5 ângulos de busca em paralelo → ~15 fontes →
> extração de alegações falsificáveis → **verificação adversarial com 3 votos por alegação**;
> alegação morre com 2/3 refutações). Só entram aqui alegações **confirmadas 3-0**; as refutadas
> estão listadas na §5 (importante: uma delas é um resultado brasileiro famoso que NÃO se sustenta).
> Fontes primárias: guia técnico da Fidelity, StockCharts ChartSchool, e três estudos acadêmicos
> peer-reviewed (ETFs brasileiros; BRICS incluindo B3; 41 mercados MSCI). Comparação feita contra
> o roster/grids reais de `config.PARAM_GRIDS` e os vereditos de `planning/conclusoes_iniciais.md`.

## 0. Nota de enquadramento — o que "testar" significa no nosso modelo

Nosso pipeline avalia **dummies de onset bullish** contra retornos futuros em horizontes fixos
(20/45/90d), sem stops nem saídas. Portanto, de cada setup de mercado só importa a **semântica de
ENTRADA** (o que liga o estado / dispara o evento). Regras de saída (stop do 9.1, exit da tartaruga,
saída na SMA-5 do Connors) **não se mapeiam** no modelo atual — ignorá-las não é omissão, é o design.

## 1. O que já temos (e o veredito empírico do painel B3)

| Indicador | Grid atual | Veredito (conclusoes_iniciais.md) |
|---|---|---|
| mma / mme | w 10/26/50/200 · tol 0/1,5/3% · persist 0–4 | w200+tol3% domina as descobertas FDR (contrário, regime-específico); mme tol3% h90 contrário replicável |
| obv | w 20/50 · persist 0–4 | nível do acaso |
| vwap | w 20/50 · tol 0/1,5% · persist 0–4 | 1 descoberta FDR (UGPA3); resto no acaso |
| alto_volume | w20 · mult 1,5/2 · tol 0/0,5% · confirm 0–4 | contrário em h90 (68% dos tickers, 2 famílias) |
| exaustao_atr | p14 · mult 1,5/2 · tol 0/0,5% · confirm 0–4 | contrário h90 com confirm 3–4 (75–77%) |
| rsi | w14 · low 30 · persist 0–4 | **melhor bullish do painel** (persist 1–4 h90: >1 em ~70%) |
| macd | 12/26/9 · persist 0–4 | **DESATIVADO** (significâncias a 1/4 do acaso) |
| donchian | N 20/55 · persist 0–4 | h20 bullish / **h90 contrário forte** (75–78%) |
| bollinger | w20 · 2σ · persist 0–4 | poucos eventos; inconclusivo |

## 2. Indicadores novos — verificados, com parametrização canônica

Ordenados por prioridade sugerida (critério: evidência específica para o Brasil + afinidade com o
que o NOSSO painel já mostrou funcionar — reversão à média em h90 — + custo de implementação).

| # | Indicador | Parametrização canônica | Semântica de COMPRA (→ nosso onset) | Confiança | Fonte |
|---|---|---|---|---|---|
| 1 | **ROC / Momentum** | `ROC = Close_t / Close_{t−k}`; k varrido 10–200 (estudo BR: **k=37** foi o vencedor) | estado = ROC > 1 (retorno de k dias positivo); onset = cruzar 1 p/ cima | alta | ResearchGate (ETFs BR) |
| 2 | **Estocástico lento** | (14, 3, 3): Fast %K = range 14d; Fast %D = SMA3(%K); Slow %K = Fast %D; Slow %D = SMA3 — "lento" = exatamente 1 camada extra de SMA3. Grid Fibonacci usado em estudo BR: %K ∈ {3,5,8,13,21}, %D ∈ {5,8,13,21,50,75,100} | clássico: %K cruza acima de %D abaixo de 20 (saída do sobrevendido — mesma família do nosso rsi vencedor) | média | Fidelity/StockCharts + UFCG/SIMEP (só o grid; ver §5) |
| 3 | **Parabolic SAR** | AF inicial 0,02, incremento 0,02 por novo extremo, teto 0,20; grid alternativo: step 0,01–0,03, max 0,10–0,20 | stop-and-reverse: onset = preço romper acima de um SAR descendente; estado = preço acima do SAR | alta | Fidelity/StockCharts |
| 4 | **Keltner Channel** | EMA 20 ± **2×ATR(10)** — atenção: o período do ATR (10) difere do da média (20); algumas plataformas usam 1,5×ATR(20) | breakout: fechamento acima da banda superior (irmão do bollinger com banda de ATR) | alta | Fidelity |
| 5 | **ADX/DMI** | 14 períodos; +DI/−DI = movimento direcional ÷ ATR; ADX = média do DMI | uso canônico é **FILTRO** (ex.: ADX>25 = tendência forte), não gatilho isolado → candidato natural à fase multi-preditor/stepwise, não a um módulo de onset | alta | Fidelity |
| 6 | Williams %R, CCI, MFI, Aroon, TRIX, Ultimate Oscillator, Vortex | catálogo padrão do ChartSchool; nenhum existe no nosso roster | osciladores/tendência diversos; segunda leva | média | StockCharts |

**Encaixe no protocolo:** 1–4 são módulos plug-in de regime idênticos ao padrão da Fase 3
(estado → onset → persist), ~1 módulo + 5–7 testes cada. O ROC merece ir primeiro: é o único com
evidência peer-reviewed **específica de Brasil** que sobreviveu a testes de data-snooping
(White RC + Hansen SPA): ROC k=37 no ETF small-cap EWZS, +22,7% a.a. long-only sobre buy-and-hold
após custos de 0,1% (2010–2016), superando médias móveis e breakouts.

## 3. Setups alternativos dos indicadores JÁ testados

### Verificados pela pesquisa

| Setup | O que é | Por que nosso grid não cobre | Custo |
|---|---|---|---|
| **Cruzamento de DUAS médias** (curta × longa) | compra quando MA curta cruza acima da longa. Grids acadêmicos: curta 5–40 × longa 80–120 (estudo BRICS c/ B3, 4.428 configs, SMA×SMA/EMA×EMA/mista); curta 10–70 × longa 70–200 (estudo BR, 1.647). Golden cross 50/200 = benchmark de mercado (fora dos dois grids acadêmicos) | testamos só **preço×média**. Nuance importante: `macd_line > 0` EQUIVALE a EMA12>EMA26 — nós testamos `macd > sinal`, nunca `macd > 0`; o cruzamento de duas médias segue genuinamente não testado, apesar do descarte do macd | módulo novo (`ma_cross`), mesmo protocolo |
| **Setup 9.1** (convenção BR, Larry Williams adaptado) | MME de **9** com sinal na **virada de inclinação da própria média** (média cai → vira p/ cima em candle fechado), não no cruzamento do preço | semântica nova: nosso onset olha preço×média; o 9.1 olha a **derivada da média**. É exatamente o "média de 9" do seu exemplo — e com semântica que não temos | módulo novo ou param `slope` no mme |
| **RSI-2 (Connors)** | RSI de período **2**, compra quando RSI(2) < **10** (agressivo: < 5); sistema completo filtra por SMA200 e sai na SMA5 | nosso rsi = w14, low30, onset na SAÍDA do sobrevendido. Connors compra **AO ENTRAR** no sobrevendido (quanto mais fundo, melhor) — semântica invertida da nossa. Alinha com o viés de reversão que o painel já mostrou | grid (`window=[2]`, `low=[5,10]`) + 1 param de semântica (`entrada` vs `saída` do sobrevendido) |
| **Filter rules** e **suporte/resistência explícitos** | compra após alta de x% desde a mínima de k dias; duas das cinco famílias canônicas do universo acadêmico de Hsu, Taylor & Wang (21.195 regras) | famílias ausentes (nosso donchian cobre só o breakout de máxima) | módulo novo (baixa prioridade) |
| **ROC grid completo** | k de 10 a 200 (passo 1 no estudo BR) | n/a (indicador novo — ver §2) | grid do módulo novo |

### Convenções de mercado NÃO verificadas pela pesquisa (a confirmar antes de investir)

Os votos de verificação destas alegações não completaram; ficam registradas como folclore de
mercado plausível, custo de teste baixíssimo (só editar `PARAM_GRIDS`):

- **Janelas 9 e 21** no mma/mme (o par 9/21 dos traders BR) — o "9" foi confirmado indiretamente
  via setup 9.1; o par como convenção, não.
- **Bollinger**: n_std 1,5/2,5 e janelas 10/50 (nosso bollinger tem 1 config só — grid mais raso do roster).
- **Volume**: média de 50 no alto_volume (hoje só 20).
- **VWAP ancorado** (em evento/data) vs o nosso rolante.
- **Donchian tartaruga**: entrada N=20 com filtro do último sinal + saída N=10 — só a ENTRADA nos
  serve, e N=20 já está no grid; o que não temos é o filtro.
- **RSI limiares 70/80** (momentum, não reversão) e **Estocástico rápido vs lento** além do (14,3,3).

## 4. Alegações REFUTADAS pela verificação (não usar como base)

1. **"Estocástico rendeu 225% a.a. nas 10 ações mais líquidas do Ibovespa (2013–2015) e superou
   todas as estratégias"** — REFUTADO 0-3 (paper UFCG/SIMEP com inconsistências internas). O grid
   Fibonacci do paper vale como referência de parametrização; o resultado de performance, não.
2. "O cruzamento de duas médias é A convenção acadêmica (vs preço×média)" — refutado; as duas
   formas são canônicas.
3. Classificação ChartSchool de Ichimoku/Keltner/SAR como categoria "overlay" distinta — refutado
   como formulado (os indicadores existem; a taxonomia citada, não).
4. Contagens exatas das famílias no universo de 6.406 regras (filter 497 / S&R 1.220 etc.) — 1-2.
5. "Regras de média móvel são a família dominante após FDR nos 12 mercados MSCI" — 1-2.

## 5. Caveat estrutural (verificado — e coerente com a nossa tese central)

- 103 regras técnicas superaram o índice brasileiro em **1995–2001**, mas o índice tornou-se
  **imprevisível nos subperíodos seguintes** (Stepwise SPA, 6.406 regras, 41 mercados).
- No estudo BRICS (Brasil: 198 ativos, 2007–2016), cruzamentos de MA bateram buy-and-hold em
  apenas **pequena fração** dos ativos, com o Brasil entre os piores — atribuído a maior
  eficiência do mercado.

Isso ecoa a conclusão registrada em `conclusoes_iniciais.md`: não há indicador óbvio; a busca é
por estruturas fracas e localizadas, com as guardas (`n_eventos`, `fisher_p`, replicação,
walk-forward) fazendo o trabalho pesado.

## 6. Proposta de priorização (para decidir a próxima fase)

| Tier | Item | Custo | Justificativa |
|---|---|---|---|
| **1 — só config** | janelas 9/21 no mma/mme; bollinger 1,5σ/2,5σ + w10/50; volume MA50; rsi low 10 c/ w2 (proxy simples do Connors) | editar `PARAM_GRIDS` | zero código; preenche os buracos de folclore BR |
| **2 — módulos novos (protocolo pronto)** | **roc** (k ∈ {10, 21, 37, 60, 120, 200}), **estocastico** (14/3/3 + Fibonacci curto), **sar** (0,02/0,20), **keltner** (20, 2×ATR10) | 1 módulo + ~6 testes cada (padrão Fase 3) | roc = melhor evidência BR; estocástico = família do nosso rsi vencedor |
| **3 — semânticas novas** | **ma_cross** (curta×longa: 9/21, 50/200 + amostra do grid acadêmico), **setup 9.1** (virada de inclinação da MME9), rsi-connors fiel (onset ao ENTRAR no sobrevendido) | módulo novo cada; 9.1 exige onset de derivada | convenções BR de maior circulação; expectativa moderada (ver caveat + descarte do macd) |
| **4 — outra fase do modelo** | **ADX>25 como FILTRO** multiplicativo sobre onsets existentes | mexe no protocolo (multi-preditor) | casa com o stepwise já planejado como futuro |
| **5 — segunda leva** | Williams %R, CCI, MFI, Aroon, TRIX, Ultimate, Vortex; filter rules; S&R explícito; VWAP ancorado | 1 módulo cada | catálogo completo, sem evidência priorizadora |

## Fontes

- Fidelity Technical Indicator Guide (PDF, primária) — parametrizações canônicas de SAR, ADX, Keltner, Estocástico.
  https://www.fidelity.com/webcontent/ap130058-research-experience-content/23.01/chartGuide/indicators.pdf
- StockCharts ChartSchool — catálogo de indicadores; RSI-2 de Connors.
  https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays
- *Profitability of Technical Trading Rules in the Brazilian Stock Market* (peer-reviewed; ETFs EWZ/EWZS/BRAZ 2010–2016; 2.220 regras; ROC k=37).
  https://www.researchgate.net/publication/324842771
- *Financial Innovation* (Springer) — cruzamentos de MA nos BRICS (Brasil: 198 ativos, 2007–2016; 4.428 configs).
  https://link.springer.com/article/10.1186/s40854-018-0087-z
- Stepwise SPA em 41 mercados (previsibilidade do índice BR decaiu pós-2001).
  https://link.springer.com/article/10.1007/s11408-023-00433-2
- UFCG/SIMEP 2017 — grid Fibonacci de Estocástico em ações do Ibovespa (**apenas o grid**; resultado de performance refutado).
