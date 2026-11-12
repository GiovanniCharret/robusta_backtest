"""Configuration module for the ML pipeline.

This module centralizes all tunable parameters for the technical indicator
model-building system. It exists to:
  1. Define a single source of truth for all hyperparameters and dataset
     choices (ticker, period, parameter grids).
  2. Allow reproducible runs without editing code — change only this file
     to retrain with different settings.
  3. Separate configuration (data and parameters) from logic (modeling,
     evaluation), making the pipeline logic agnostic to specific values.

Every constant here must be documented and must trace directly to either
the legacy ROBUSTA notebook's effective parameters or deliberate design
choices for the ML rebuild.
"""

# ============================================================================
# Data source and time window
# ============================================================================

# Primary ticker to analyze (B3 code without suffix; suffix added at download)
TICKER = "GGBR4"

# Multi-ticker POOLED panel: fit one model on all tickers' rows stacked together.
# Split is done PER ticker (train = each one's old 80%, test = recent 20%, embargo=h)
# then pooled, so no future of any ticker leaks into training. dist/slope are scale-free
# ratios, so cross-ticker pooling is meaningful.
MULTI_TICKER = True

# Tickers pooled when MULTI_TICKER is True (B3 codes without suffix)
TICKERS = ["GGBR4", "VALE3", "PETR4", "ITUB4"]

# Suffix applied to ticker when downloading from yfinance (B3 convention)
TICKER_SUFFIX = ".SA"

# Historical lookback period for price data (yfinance format: e.g., "10y", "5y")
PERIOD = "10y"

# ============================================================================
# Technical indicator parameter grids
# ============================================================================

# Moving average window lengths (days) for mma/mme indicators
# Common choices: 10 (short), 26 (medium-fast), 50 (medium), 200 (long)
WINDOWS = [10, 26, 50, 200]

# Tolerance band width for the mma break (as fraction of price)
# Reduced to [0.0] by user decision (2026-08-11): tol bands added no consistency —
# the continuous `dist` feature (Close/mma - 1) already encodes "how far above" the
# average, making discrete tol thresholds redundant. Do not re-add tol variants.
TOLS = [0.0]

# Persistence levels (k) to emit as one-shot dummies after a genuine onset.
# Reduced to [1] by user decision (2026-08-11): only the next-day break confirmation
# (onset held one more day) is kept as legitimate; persist 2-4 added no consistency.
# The raw break (`signal`, = persist 0) is always emitted regardless of this list.
PERSISTS = [1]

# ============================================================================
# Prediction and evaluation parameters
# ============================================================================

# Prediction horizons (days ahead) for forward-return labels
# 20 days: ~1 month; 45: ~2 months; 90: ~3-4 months (trading calendar)
HORIZONS = [20, 45, 90]

# Lookback window (days) for computing slope/trend features
# 5 days is typical for short-term momentum in daily data
SLOPE_LAG = 5

# Minimum number of signal onsets required to fit a model (sanity check)
# Prevents overfitting on sparse events; 5 is conservative
MIN_EVENTS = 5

# ============================================================================
# Model training and selection parameters
# ============================================================================

# Fraction of data to reserve for holdout testing (0.2 = 20% test, 80% train)
TEST_FRAC = 0.2

# Maximum Variance Inflation Factor threshold for multicollinearity checks
# VIF > 10 indicates problematic redundancy; used for feature selection
VIF_THRESHOLD = 10.0

# Maximum absolute correlation between features to retain both (redundancy)
# Correlations above threshold trigger feature removal; 0.8 is standard
CORR_THRESHOLD = 0.8

# Whether to standardize (z-score) dummy variable features before modeling
# True: standardized (mean 0, std 1); False: raw 0/1 values
STANDARDIZE_DUMMIES = True

# ============================================================================
# Supervised binning of mma_dist (experiment)
# ============================================================================

# Replace each continuous mma_dist_w{W} with one-hot bins whose cut points are
# found by a shallow DecisionTreeClassifier (target = direction), fit on TRAIN
# only. Toggle to compare binned vs continuous dist. See src/robusta_ml/binning.py.
# Default False: the experiment showed it overfits (worse OOS). Flip to True to revisit.
BIN_DIST = False

# Max leaf nodes of the per-dist classifier → at most (max_leaf-1) cuts / max_leaf bins
DIST_BINS_MAX_LEAF = 3

# Minimum fraction of TRAIN samples per leaf (guards against tiny, overfit bins)
DIST_BIN_MIN_LEAF = 0.05

# ============================================================================
# Comparação OLS vs. rede neural (MLP) — experimento didático (mlp_compare.py)
# ============================================================================

# Tamanho das camadas escondidas do MLPRegressor (sklearn). (8,) = uma camada de
# 8 neurônios — pequena de propósito: poucas features e amostra curta, então uma
# rede grande decoraria o treino. Compara a OLS (linear) com uma não-linearidade leve.
MLP_HIDDEN = (8,)

# Regularização L2 (alpha) do MLP. Penaliza pesos grandes para conter o overfit —
# essencial aqui, senão a rede infla o R² de treino e despenca no teste.
MLP_ALPHA = 0.01

# Máximo de iterações do otimizador (solver='lbfgs', bom para amostras pequenas).
MLP_MAX_ITER = 2000

# Semente do MLP (pesos iniciais aleatórios) — fixa para tornar a comparação reprodutível.
MLP_RANDOM_STATE = 42

# ============================================================================
# Varredura de janelas de mma — experimento didático (sweep_windows.py)
# ============================================================================

# Janelas varridas UMA A UMA (um modelo por janela) para checar se ALGUMA escapa do R²≈0.
# [3..200] denso: janelas vizinhas são ~99% correlacionadas, então NÃO entram juntas num modelo
# só (a poda de VIF colapsaria) — cada uma gera seu próprio OLS + árvore. Ver sweep_windows.py.
SWEEP_WINDOWS = list(range(3, 201))

# Profundidade da DecisionTreeRegressor rasa ajustada por janela (2º modelo, ao lado do OLS).
# Rasa de propósito: particiona a dist em poucos cortes; funda demais decoraria o treino.
SWEEP_TREE_MAX_DEPTH = 3

# ============================================================================
# Afastamento EXTREMO da mma — hipótese do usuário (extremos.py)
# ============================================================================

# Janelas usadas no estudo de eventos extremos. Inclui 90 e 200 (as que o usuário citou:
# "geralmente 90 ou 200"); as curtas servem à estrutura a termo (quantas janelas estão
# extremas ao mesmo tempo). Independente de WINDOWS, que rege o pipeline OLS.
EXTREMOS_WINDOWS = [26, 50, 90, 200]

# Janela do desvio-padrão MÓVEL usado para normalizar a dist (z = dist / desvio móvel).
# 252 ≈ um ano de pregão: "afastar demais" é relativo à dispersão típica recente, não a um
# número fixo. Só usa passado, então não vaza futuro.
EXTREMOS_VOL_LAG = 252

# Nº de faixas (decis = 10) em que o z-score é fatiado. Cortes = quantis do TREINO.
EXTREMOS_N_FAIXAS = 10

# Reamostragens do bootstrap por blocos (IC do retorno médio por faixa).
# Blocos do tamanho do horizonte corrigem a sobreposição dos retornos futuros, que
# tornaria o IC ingênuo otimista demais.
EXTREMOS_N_BOOT = 2000

# Semente do bootstrap — resultado reprodutível entre execuções.
EXTREMOS_SEMENTE = 42

# Tickers do estudo de extremos. GGBR4, USIM5 e CSNA3 são as três siderúrgicas da B3 — MESMO
# SEGMENTO de propósito: é uma replicação TRANSVERSAL. Se o gradiente dos decis aparecer nas três,
# é estrutura setorial; se só na GGBR4, foi sorte de um papel. Cada ticker roda seu próprio estudo
# (não é pooling), e uma aba comparativa põe os três lado a lado.
# Rodada de 22/08/2026: siderurgia + bancos NA MESMA JANELA, para comparar setores de volatilidade
# muito diferente (siderúrgicas ~50% ao ano, bancos 33%-41%). Ver o pré-registro em planning/PLAN.md.
EXTREMOS_TICKERS = ["GGBR4", "USIM5", "CSNA3", "ITUB4", "BBDC4", "BBAS3", "SANB11"]

# Agrupamento setorial, só para o placar comparativo impresso no fim da execução.
EXTREMOS_GRUPOS = {"siderurgia": ["GGBR4", "USIM5", "CSNA3"],
                   "bancos": ["ITUB4", "BBDC4", "BBAS3", "SANB11"]}

# Início FIXO da janela de teste (pré-registro de 22/08/2026). Data em calendário, e não corte
# percentual: os históricos começam em anos diferentes, então a fração daria a cada papel uma janela
# distinta e as derivas não seriam comparáveis. 2021-01-01 porque a ORDENAÇÃO A do usuário é datada
# do fim de 2020 — a previsão precisa anteceder a janela medida.
EXTREMOS_INICIO_TESTE = "2021-01-01"

# As duas ordenações previstas pelo usuário, do MELHOR para o PIOR (qualidade de gestão + baixa
# alavancagem). Registradas em planning/PLAN.md ANTES de qualquer resultado ser observado.
# A = como ele via as empresas no fim de 2020 (previsão real, antecede a janela de teste).
# B = como as vê hoje (contaminada pelo desfecho; serve de controle interno).
EXTREMOS_ORDENACAO_A = ["PETR4", "VALE3", "BBDC4", "ITUB4", "NATU3", "BRKM5", "MRVE3", "KLBN11"]
EXTREMOS_ORDENACAO_B = ["ITUB4", "VALE3", "PETR4", "BBDC4", "KLBN11", "MRVE3", "NATU3", "BRKM5"]

# Janelas varridas na busca do gradiente dos decis (sweep_decis.py). Vai de 3 a 200 como a varredura
# linear, para que as duas sejam comparáveis: lá o coeficiente de determinação ficou em ~0 no
# espectro inteiro; aqui a pergunta é onde o GRADIENTE dos decis é máximo.
SWEEP_DECIS_WINDOWS = list(range(3, 201))

# Histórico baixado SÓ para este estudo (item 5.2 do backlog). "max" = tudo que a fonte tem.
# Deliberadamente separado de PERIOD ("10y", que rege o pipeline OLS): eventos extremos são raros
# e vinham de 1 único episódio no teste com 10 anos; mais história = mais episódios independentes,
# que é a única saída real para o n≈1. Mudar o PERIOD global alteraria silenciosamente o pipeline.
EXTREMOS_PERIOD = "max"

# ============================================================================
# Busca do setup por papel (setup_por_papel.py) — 28/08/2026
# ============================================================================
#
# A premissa que muda aqui: até agora um par único (janela 90, horizonte 45) valia para todos os
# papéis. A hipótese nova é que cada papel tem o seu. Testar isso exige separar ESCOLHA de
# AVALIAÇÃO — a janela sai do gradiente medido no treino, o número reportado é o do teste.

# O papel do primeiro teste. Um por vez, de propósito: se o método não se sustentar num papel com
# 26 anos de histórico, não vale espalhar para os outros.
SETUP_TICKER = "GGBR4"

# Horizontes varridos. Inclui os CURTOS (1 a 10 pregões), que antes eram descartados como reversão
# de curtíssimo prazo ligada à microestrutura do mercado. Passaram a interessar, e sem eles as
# janelas curtas ficariam em desvantagem estrutural: medir uma média de 3 dias contra um retorno de
# 45 pregões é descasamento de escala, não teste.
SETUP_HORIZONS = [1, 3, 5, 10, 20, 45, 90]

# A janela em uso hoje na tela, carregada como referência para responder "houve ganho?".
SETUP_JANELA_REFERENCIA = 90

# Quantos episódios independentes o decil extremo precisa ter NO TREINO para a janela entrar na
# disputa. A peneira vive do lado do treino porque acontece antes da escolha; usá-la no teste seria
# selecionar olhando a resposta. Oito é exigente o bastante para excluir os casos degenerados (a
# janela 200 sobrava com 3 episódios) sem eliminar a ponta curta.
SETUP_MIN_EPISODIOS_TREINO = 8

# Divisões da VALIDAÇÃO ENCADEADA (setup_por_papel.py). Cada par é o intervalo de teste de uma
# divisão; o treino de cada uma é ACUMULADO — tudo que veio antes dela, menos o embargo.
#
# Por que existe: com uma divisão só, o teste cobre 1.410 dos 6.691 pregões da GGBR4, e 79% da
# história nunca verifica nada. É essa escassez, e não a falta de dados, que deixa as janelas longas
# com dois episódios. Somando cinco divisões o teste passa de ~1.400 para ~5.000 pregões.
#
# Começa em 2006 porque antes disso o treino não alcança os 750 pregões úteis que a peneira de
# qualidade exige, descontado o aquecimento de 451 (média de 200 mais desvio móvel de 252). Os
# pregões de 2000 a 2005 não se perdem: continuam alimentando o treino das divisões seguintes.
SETUP_DIVISOES = [("2006-01-01", "2010-01-01"), ("2010-01-01", "2014-01-01"),
                  ("2014-01-01", "2018-01-01"), ("2018-01-01", "2022-01-01"),
                  ("2022-01-01", "2027-01-01")]

# Tamanho do TREINO MÓVEL, em pregões (setup_por_papel.py). ~2.500 pregões = cerca de dez anos.
#
# Por que existe: no treino acumulado, os cortes de decil usados para ler 2026 ainda carregam a
# volatilidade de 2008. Se o efeito só se sustenta por causa disso, o resultado é um artefato de
# calibração antiga, e no treino acumulado ele ficaria invisível. O móvel recalibra a régua a cada
# divisão usando apenas o passado recente — é a pergunta "cortes de 2006 ainda valem em 2026?".
#
# Dez anos é o menor tamanho que ainda respeita a peneira de qualidade: descontado o aquecimento de
# 451 pregões (média de 200 mais desvio móvel de 252), sobram ~2.050 úteis, bem acima dos 750
# exigidos. A primeira divisão recebe menos, porque a série começa em 2000 — e ainda assim passa.
SETUP_TREINO_MOVEL = 2500

# Teste de permutação (permutacao.py) — item 5.1 do icebox.
#
# PERM_N_MARGINAL é generoso porque o teste marginal é barato: mede um setup só. PERM_N_BUSCA é
# menor porque cada permutação ali refaz a busca inteira, 1.386 combinações, e o custo multiplica.
# Quinhentas rotações dão resolução de duas casas no valor-p, suficiente para a decisão em jogo.
PERM_N_MARGINAL = 2000
PERM_N_BUSCA = 500

# Deslocamento mínimo da rotação circular, em pregões. Girar 3 posições numa série de retornos de
# 90 pregões deixa o alinhamento praticamente intacto, e essa permutação entraria na distribuição
# nula fingindo ser independente — enviesando o teste a favor da hipótese. Um ano de pregões separa
# o suficiente para que nenhum retorno rotacionado ainda se sobreponha ao original.
PERM_DESLOCAMENTO_MINIMO = 252

# Setups testados nomeadamente pelo teste de permutação, além dos escolhidos pela regra.
# Existe porque a escolha automática entrega um por horizonte, e o usuário quer avaliar
# combinações específicas que a regra não elege — a (99, 3) entre elas.
PERM_SETUPS = [(99, 3), (37, 90)]

# Piso econômico para a lista de candidatos: o critério de escolha é a PROTEÇÃO, e o excesso não
# ordena nada, mas um gatilho cujo decil extremo rende igual a qualquer dia não interessa como
# gatilho. Um por cento é o piso declarado pelo usuário. Atenção ao ler: o excesso escala com o
# horizonte, então o mesmo piso é frouxo em 90 pregões e severo em 1 — a lista sai enviesada para
# os horizontes longos, e isso é consequência do piso, não do fenômeno.
PERM_EXCESSO_MINIMO = 0.01

# Quantos candidatos da lista recebem teste de permutação individual.
PERM_TOP_N = 12

# Piso de episódios independentes para uma combinação entrar no ranking (rank_protecao.py).
#
# Por que 30: sem piso, a ordenação premia campeões de borda. Na NATU3 as janelas 190-200, com 15
# episódios e 93% de proteção, venciam a janela 8 com 94 episódios e 75% — e as primeiras estão no
# fim da grade varrida, que é o sintoma clássico de ótimo que não existe. Trinta episódios ainda
# comportam um segundo nó de árvore partindo a amostra ao meio.
RANK_MIN_EPISODIOS = 30

# Quantas combinações entram em cada ponta da lista de setups (rank_protecao.py). O ranking por
# papel tem 60 linhas — uma por papel —, então comparar pontas exige descer ao nível do setup.
RANK_N_PONTAS = 200

# Piso de escores para o corte do decil ser confiável (rank_protecao.py, modo --cortes).
#
# Por que existe: um decil estimado em 50 observações é o quinto menor de cinquenta. Medido em
# 06/09/2026, o corte da GGBR4 na janela 200 saía **+0,465** com dois anos de história e **−2,010**
# com a história completa — troca de sinal, e um corte positivo faria o "decil mais afastado para
# baixo" incluir dias com o preço ACIMA da média. Abaixo deste piso o corte sai ausente, com motivo.
CORTE_MIN_ESCORES = 500

# ============================================================================
# Output and logging
# ============================================================================

# Directory for writing analysis results (xlsx summaries, plots, diagnostics)
# Relative to project root; created if missing
OUTPUT_DIR = "src/output"

# ============================================================================
# Parâmetros da tela de publicação — MOVIDOS PARA OUTRO REPOSITÓRIO
# ============================================================================
#
# As constantes DIST_JANELA, DIST_HORIZONTE, DIST_INDICE e DIST_TOP_N viviam aqui enquanto a tela
# diária morava em `src/distribuicao/`. Em 23/08/2026 ela virou o repositório irmão
# `charretia_previsor_movimentos_b3`, e os valores passaram a viver no `nucleo/config.py` de lá.
#
# Este bloco fica como aviso: ao mudar aqui algo que a tela também usa — `data.py`, `target.py`,
# `features_mma.py`, `qualidade_dados.py` ou as cinco funções de faixa de `extremos.py` — a cópia
# daquele repositório NÃO acompanha sozinha. Recopie e atualize o commit de origem no README de lá.


# ============================================================================
# Faixa extrema (faixa_extrema.py) — a terceira versão da tela, achado W
# ============================================================================

# As nove janelas do teste conjunto de 12/10/2026, fixadas ANTES de olhar o resultado. Não são "as
# melhores": são uma amostra espalhada entre 5 e 200 pregões, e o número de um papel é a média
# entre elas. Trocar a lista depois de ver o resultado desfaria o que o teste vale.
FAIXA_EXTREMA_JANELAS = [5, 10, 20, 30, 45, 60, 90, 130, 200]

# Os dois cortes publicados. O indício é uma escada — quanto mais fundo o corte, maior o excesso
# sobre a taxa-base — e o percentil de 30% serviu de controle no teste (ficou em zero).
FAIXA_EXTREMA_PERCENTIS = [0.025, 0.05]

# Os horizontes em que o indício aparece com mais força, e os que o usuário usa para montar posição.
FAIXA_EXTREMA_HORIZONTES = [20, 45]


# ============================================================================
# Bancos e elétricas (setores_v4.py) — a quarta versão da tela, hipótese em observação
# ============================================================================

# Os papéis exatos do teste por setor de 04/11/2026: os dez de Energia Elétrica e os oito de
# Intermediários Financeiros que passaram na peneira. A lista é TRAVADA — é a hipótese que a v4
# acompanha nos pregões futuros. ROXO34 e XPBR31 ficaram fora porque não passaram na peneira.
SETORES_V4 = {
    "Energia Elétrica": ["AXIA3", "CMIG4", "CPFE3", "CPLE3", "EGIE3", "ENEV3", "ENGI11", "EQTL3",
                         "ISAE4", "TAEE11"],
    "Intermediários Financeiros": ["BBAS3", "BBDC3", "BBDC4", "BPAC11", "BRSR6", "ITSA4", "ITUB4",
                                   "SANB11"],
}

# O corte da hipótese: o decil 0 da v2 (os 10% de dias mais afastados para baixo). No teste por
# setor ele teve valor-p bruto de 0,007 nas elétricas e 0,016 nos bancos, sem sobreviver à correção.
SETORES_PERCENTIL = 0.10

# O horizonte da hipótese, o mesmo em que o sinal foi mais forte nos dois setores.
SETORES_HORIZONTE = 45
