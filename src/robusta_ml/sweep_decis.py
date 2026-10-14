"""
Varredura do GRADIENTE DOS DECIS ao longo das janelas da média móvel aritmética.

Por que este módulo existe: a varredura anterior (`sweep_windows.py`) mediu o coeficiente de
determinação por janela e não achou nada — porque aquela métrica é cega para efeitos que vivem nas
caudas. O estudo de extremos (`extremos.py`) mostrou que o sinal está no **gradiente dos decis**: o
decil mais afastado para baixo rende acima da média do papel, e o mais afastado para cima rende
abaixo. Medindo esse gradiente em 84 combinações, 71 saíram positivas fora da amostra.

Este módulo faz com o gradiente o que `sweep_windows.py` fez com o coeficiente de determinação:
varre as janelas uma a uma e mostra **onde** o efeito é máximo e **se a curva é suave** (indício de
estrutura real) ou serrilhada (indício de ruído). Duas descobertas motivaram a varredura:
  - as janelas longas (90, 200) têm gradiente mais forte que as curtas (26, 50) — o contrário do
    que a leitura anterior sugeria, porque aquela olhava só o decil extremo isolado, onde a janela
    longa tem poucos dias e a estimativa fica ruidosa;
  - o gradiente cresce com o horizonte em todas as janelas.

O gradiente é a correlação de postos de Spearman entre o índice do decil e o retorno futuro médio,
com o sinal invertido para que **positivo signifique "decil mais negativo rende mais"**.

Mantém a mesma disciplina anti-vazamento do resto do projeto: cortes de decil calculados só no
treino, desvio-padrão móvel causal, e embargo igual ao horizonte entre treino e teste.
"""

from pathlib import Path                                    # caminhos de saída
import numpy as np                                          # arrays e NaN
import pandas as pd                                         # DataFrames do relatório
import matplotlib                                           # backend sem display
matplotlib.use("Agg")                                       # renderiza direto para arquivo
import matplotlib.pyplot as plt                             # curvas do gradiente
from scipy.stats import spearmanr, beta                     # correlação de postos e intervalo exato
from robusta_ml import config                               # fonte única dos parâmetros
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.target import add_forward_returns           # alvos ret_{h}d
from robusta_ml.features_mma import build_features          # distância até a média
from robusta_ml.ml_model import temporal_split              # split por fração
from robusta_ml.extremos import (add_dist_zscore, quantis_do_treino, atribui_faixa,
                                 divide_por_calendario, conta_episodios,
                                 ic_bootstrap_blocos)       # primitivas já testadas do estudo de caudas


def _gradiente(faixa, y, posicoes):
    """
    Gradiente dos decis numa fatia: correlação de postos entre índice do decil e retorno médio.

    Por que existe: é a estatística central deste módulo, e centralizá-la garante que treino e
    teste sejam medidos exatamente do mesmo jeito. O sinal é invertido de propósito para que
    **positivo signifique "decil mais negativo rende mais"** — a direção da hipótese.

    Entrada: faixa (Series com o decil de cada dia), y (Series de retorno futuro), posicoes
    (índices posicionais do conjunto a medir).
    Fase 1: retorno MÉDIO de cada decil dentro da fatia (é a curva que queremos resumir).
    Fase 2: com menos de três decis ocupados não há curva para medir → NaN.
    Fase 3: correlação de postos entre o índice do decil e esse retorno médio, com sinal invertido.
    Saída: float entre −1 e 1, ou NaN.
    """
    # Fase 1: média do retorno futuro por decil, dentro da fatia pedida.
    medias = y.iloc[posicoes].groupby(faixa.iloc[posicoes]).mean()
    # Fase 2: curva curta demais não tem gradiente interpretável.
    if len(medias) < 3:
        return float("nan")
    # Fase 3: correlação de postos entre decil e retorno; sinal invertido (ver docstring).
    rho, _p = spearmanr(medias.index.values, medias.values)
    # Saída: NaN vira NaN; caso contrário o gradiente com o sinal da hipótese.
    return float("nan") if np.isnan(rho) else -float(rho)


def _linha_vazia(w, h, n_tr=0, n_te=0):
    """
    Linha em branco da varredura, para combinações que não têm amostra utilizável.

    Por que existe: três situações interrompem o cálculo (janela maior que o histórico, treino
    vazio, teste vazio) e todas precisam produzir uma linha com as MESMAS colunas das demais —
    senão o DataFrame final sai com colunas faltando conforme o papel. Centralizar aqui garante
    que acrescentar uma coluna à varredura não deixe as linhas em branco para trás.

    Entrada: w (janela), h (horizonte), n_tr/n_te (tamanhos já conhecidos, quando houver).
    Saída: dict com todas as medidas ausentes, explicitamente.
    """
    # Todas as medidas ausentes: NaN para as contínuas, zero para as contagens.
    return {"window": int(w), "horizonte": int(h), "grad_train": float("nan"),
            "grad_test": float("nan"), "n_train": n_tr, "n_test": n_te,
            "excesso_decil0": float("nan"), "n_decil0": 0, "episodios_decil0": 0,
            "episodios_decil0_train": 0, "ic_lo": float("nan"), "ic_hi": float("nan"),
            "episodios_positivos": 0, "prot_episodios": float("nan"),
            "prot_lo": float("nan"), "freq_pos_base": float("nan")}


def sweep_gradiente(prices, windows, horizons, slope_lag, vol_lag, n_faixas,
                    test_frac=0.2, data_inicio_teste=None, n_boot=0, semente=42):
    """
    Varre as janelas medindo o gradiente dos decis em treino e teste, por horizonte.

    Por que existe: responder "em qual janela da média móvel o gradiente é máximo, e a curva ao
    longo das janelas é suave ou serrilhada?". Pura (sem rede nem disco), roda offline nos testes.

    Entrada: prices (OHLCV), windows (janelas a varrer), horizons, slope_lag, vol_lag (janela do
    desvio-padrão móvel que normaliza a distância), n_faixas (10 = decis), test_frac e
    data_inicio_teste (o segundo, quando dado, fixa a janela de teste por calendário), n_boot e
    semente (do intervalo de confiança; n_boot=0 **desliga** o bootstrap, que é o gargalo da
    varredura — com 198 janelas ele custa minutos, e o intervalo só interessa nos setups
    efetivamente escolhidos, medidos numa segunda passada curta).

    Fase 1: construir a distância até a média para TODAS as janelas de uma vez (uma chamada só a
            `build_features`, em vez de uma por janela — a mesma conta repetida centenas de vezes
            seria o gargalo da varredura), normalizar em escore padronizado e anexar os alvos.
    Fase 2: para cada janela e horizonte:
        2.1: limpar NaN (aquecimento da média e do desvio móvel, mais a cauda sem retorno futuro).
        2.2: dividir treino/teste com embargo igual ao horizonte (por data ou por fração).
        2.3: cortes de decil calculados SÓ no treino, aplicados aos dois conjuntos.
        2.4: medir o gradiente em treino e em teste, e o excesso do decil extremo sobre a média
             do próprio conjunto de teste (a outra métrica que vínhamos acompanhando).
        2.6: medir a PROTEÇÃO: dos episódios independentes do decil extremo, quantos terminaram
             positivos, com o limite inferior exato dessa proporção, mais a taxa-base do papel.
        2.5: contar dias e EPISÓDIOS independentes do decil extremo nos dois conjuntos, e — se
             pedido — o intervalo de confiança da média do decil extremo no teste. Sem essas
             contagens não dá para comparar um setup de muitos episódios com retorno mediano
             contra um de raríssimos episódios com retorno grande.
    Saída: DataFrame com uma linha por (janela, horizonte).
    """
    # Fase 1: todas as janelas numa única construção de features (evita repetir a mesma conta).
    df, _feats = build_features(prices.copy(), list(windows), [0.0], [1], slope_lag)
    df = add_dist_zscore(df, list(windows), vol_lag)
    df = add_forward_returns(df, horizons)

    # Acumulador das linhas da varredura.
    linhas = []
    # Fase 2: cada janela, cada horizonte.
    for w in windows:
        # Coluna do escore padronizado desta janela.
        col_z = f"mma_dist_z_w{w}"
        for h in horizons:
            # Fase 2.1: só as duas colunas necessárias, sem NaN (aquecimento + cauda).
            d = df[[col_z, f"ret_{h}d"]].dropna().astype(float)
            # Amostra vazia (janela maior que o histórico): linha em branco, sem quebrar a varredura.
            if len(d) < 3 * n_faixas:
                linhas.append(_linha_vazia(w, h))
                continue
            # Fase 2.2: split com embargo = horizonte; por calendário quando comparamos papéis.
            if data_inicio_teste is not None:
                tr, te = divide_por_calendario(d.index, data_inicio_teste, embargo=h)
            else:
                tr, te = temporal_split(len(d), embargo=h, test_frac=test_frac)
            # Conjuntos vazios (corte fora do histórico do papel): linha em branco.
            if len(tr) == 0 or len(te) == 0:
                linhas.append(_linha_vazia(w, h, len(tr), len(te)))
                continue
            # Fase 2.3: cortes de decil vindos SÓ do treino, aplicados a treino e teste.
            z = d[col_z]
            faixa = atribui_faixa(z, quantis_do_treino(z, tr, n_faixas))
            y = d[f"ret_{h}d"]
            # Fase 2.4: gradiente nos dois conjuntos.
            g_tr, g_te = _gradiente(faixa, y, tr), _gradiente(faixa, y, te)
            # Excesso do decil extremo sobre a média do próprio teste (a métrica anterior).
            no_extremo = te[(faixa.iloc[te] == 0).values]
            excesso = (float(y.iloc[no_extremo].mean()) - float(y.iloc[te].mean())
                       if len(no_extremo) else float("nan"))
            # Fase 2.5: os mesmos dias extremos do lado do treino, para peneirar a ESCOLHA.
            no_extremo_tr = tr[(faixa.iloc[tr] == 0).values]
            # Fase 2.6: proteção contra perda, medida no nível do EPISÓDIO. Cada episódio vale uma
            # observação (o retorno médio dele saiu positivo, sim ou não), e é sobre esse número —
            # o honesto — que o intervalo é calculado. Medir no nível do dia contaria trinta dias
            # da mesma crise como trinta provas independentes.
            grupos = agrupa_episodios(no_extremo, h)
            ep_pos = sum(1 for g in grupos if float(y.iloc[g].mean()) > 0.0)
            prot = (ep_pos / len(grupos)) if len(grupos) else float("nan")
            prot_lo = _limite_inferior_proporcao(ep_pos, len(grupos)) if len(grupos) else float("nan")
            # A taxa-base do papel no mesmo teste: em quantos dias QUAISQUER o retorno saiu positivo.
            # Sem ela, "protege de perder" num papel que subiu no período não significa nada.
            freq_base = float((y.iloc[te] > 0).mean())
            # Intervalo de confiança da média do decil extremo — só quando pedido.
            ic_lo, ic_hi = ((float("nan"), float("nan")) if n_boot <= 0 or len(no_extremo) == 0
                            else ic_bootstrap_blocos(y.iloc[no_extremo].to_numpy(), h, n_boot, semente))
            # Linha desta combinação.
            linhas.append({"window": int(w), "horizonte": int(h), "grad_train": g_tr,
                           "grad_test": g_te, "n_train": len(tr), "n_test": len(te),
                           "excesso_decil0": excesso, "n_decil0": int(len(no_extremo)),
                           "episodios_decil0": conta_episodios(no_extremo, h),
                           "episodios_decil0_train": conta_episodios(no_extremo_tr, h),
                           "ic_lo": ic_lo, "ic_hi": ic_hi,
                           "episodios_positivos": ep_pos, "prot_episodios": prot,
                           "prot_lo": prot_lo, "freq_pos_base": freq_base})
    # Saída: uma linha por (janela, horizonte), ordenada para leitura.
    return pd.DataFrame(linhas).sort_values(["horizonte", "window"]).reset_index(drop=True)


def melhor_setup(tabela, janela_referencia, min_episodios_treino):
    """
    Escolhe a janela de cada horizonte OLHANDO SÓ O TREINO e relata o que ela fez no teste.

    Por que existe: a premissa nova do projeto é que cada papel tem o seu próprio setup (janela ×
    horizonte), em vez do par único (90, 45) herdado da tela. Testar isso é fácil de fazer errado:
    varrer 198 janelas e reportar a melhor produz um número bonito até em dados aleatórios, porque
    o máximo de 198 medidas ruidosas é grande por construção. A única forma honesta é **separar a
    escolha da avaliação**: a janela sai do gradiente medido no TREINO, e o número que vale é o que
    ela produziu no TESTE, sem retoque. Se a janela escolhida no treino não se sustentar fora da
    amostra, a resposta é que o setup por papel não é identificável — e isso também é resultado.

    Entrada: tabela (saída de `sweep_gradiente`, uma linha por janela × horizonte),
    janela_referencia (a janela em uso hoje, para saber se houve ganho), min_episodios_treino
    (quantos episódios independentes o decil extremo precisa ter NO TREINO para a janela entrar na
    disputa — um gradiente de treino altíssimo apoiado em dois episódios é ruído com aparência de
    sinal, e a peneira tem de vir antes da escolha para não contaminá-la).
    Fase 1: por horizonte, separar as candidatas (gradiente de treino medido e episódios bastantes).
    Fase 2: escolher a de maior gradiente NO TREINO — é o único critério de seleção.
    Fase 3: buscar as três referências de leitura: a janela em uso hoje, a mediana de todas as
            janelas (o que se conseguiria sem escolher nada) e o máximo do teste.
    Fase 4: montar a linha. O máximo do teste entra como **teto do superajuste**: é o que teríamos
            reportado se tivéssemos escolhido olhando a resposta, e serve só para dimensionar o
            quanto da diferença é escolha e o quanto é sorte. Nunca é afirmação.
    Saída: DataFrame com uma linha por horizonte.
    """
    # Acumulador das linhas, uma por horizonte.
    linhas = []
    # Fase 1: cada horizonte é uma decisão independente (a janela pode mudar com o horizonte).
    for h in sorted(tabela["horizonte"].unique()):
        # Só as linhas deste horizonte.
        s = tabela[tabela["horizonte"] == h]
        # Candidatas: gradiente de treino medido E episódios suficientes do lado do treino.
        cand = s[s["grad_train"].notna()
                 & (s["episodios_decil0_train"] >= min_episodios_treino)]
        # Sem nenhuma candidata não há escolha a fazer neste horizonte.
        if cand.empty:
            continue
        # Fase 2: a escolha, e só ela — maior gradiente no treino.
        esc = cand.loc[cand["grad_train"].idxmax()]
        # Fase 3: as referências de leitura.
        ref = s[s["window"] == janela_referencia]
        # Linhas com gradiente de teste medido, para a mediana e para o teto.
        validas = s[s["grad_test"].notna()]
        # O teto do superajuste: a janela que teria sido escolhida olhando a resposta.
        teto = validas.loc[validas["grad_test"].idxmax()] if len(validas) else None
        # Fase 4: a linha deste horizonte.
        linhas.append({
            "horizonte": int(h),
            # o que a seleção escolheu, e com que força no treino
            "janela_treino": int(esc["window"]),
            "grad_train": float(esc["grad_train"]),
            # o que essa janela produziu FORA da amostra — o número que vale
            "grad_test": float(esc["grad_test"]),
            "excesso_decil0": float(esc["excesso_decil0"]),
            "n_decil0": int(esc["n_decil0"]),
            "episodios_decil0": int(esc["episodios_decil0"]),
            "ic_lo": float(esc["ic_lo"]),
            "ic_hi": float(esc["ic_hi"]),
            # a janela em uso hoje, para responder "houve ganho?"
            "janela_referencia": int(janela_referencia),
            "grad_test_referencia": (float(ref.iloc[0]["grad_test"]) if len(ref)
                                     else float("nan")),
            "excesso_referencia": (float(ref.iloc[0]["excesso_decil0"]) if len(ref)
                                   else float("nan")),
            # o que se conseguiria sem escolher janela nenhuma
            "grad_test_mediana": float(validas["grad_test"].median()) if len(validas) else float("nan"),
            # o teto do superajuste (leitura, jamais afirmação)
            "melhor_janela_teste": int(teto["window"]) if teto is not None else -1,
            "melhor_grad_teste": float(teto["grad_test"]) if teto is not None else float("nan"),
            # quantas janelas sobreviveram à peneira de episódios
            "n_candidatas": int(len(cand)),
        })
    # Saída: uma linha por horizonte, na ordem dos horizontes.
    return pd.DataFrame(linhas)


def divide_por_janela_calendario(indice, inicio, fim, embargo, janela_treino=None):
    """
    Divisão treino/teste com o teste FECHADO nos dois lados, para a validação encadeada.

    Por que existe: `extremos.divide_por_calendario` abre o teste do corte até o fim da série, o que
    é certo quando há uma divisão só. Na validação encadeada há várias, sucessivas, e um teste
    aberto faria a primeira divisão engolir todas as outras. Aqui o teste é o intervalo
    [inicio, fim), e o treino vem antes de `inicio`, menos o embargo.

    O treino tem dois modos. ACUMULADO (`janela_treino=None`): cada divisão treina em toda a
    história anterior a ela. MÓVEL (`janela_treino=N`): treina apenas nos N pregões imediatamente
    anteriores. O segundo existe para responder se cortes de decil calibrados em 2006 ainda valem
    em 2026 — no acumulado, a calibração de 2026 ainda carrega vinte anos de história, e um efeito
    que só se sustente por causa disso ficaria invisível.

    Entrada: indice (DatetimeIndex das linhas já limpas), inicio e fim (as bordas do teste desta
    divisão), embargo (linhas descartadas entre treino e teste, igual ao horizonte, porque o
    retorno futuro do fim do treino invadiria o começo do teste), janela_treino (None = acumulado;
    inteiro = quantos pregões o treino móvel retém).
    Fase 1: posições das duas bordas do teste dentro do índice.
    Fase 2: treino termina `embargo` linhas antes da borda de entrada.
    Fase 3: no modo móvel, recuar o começo do treino para reter só os últimos N pregões. Os dois
            modos terminam no MESMO ponto — o que muda é onde o treino começa.
    Saída: tupla (train_idx, test_idx) de índices posicionais, sem sobreposição.
    """
    # Fase 1: quantas linhas ficam antes de cada borda — são as posições de corte.
    p_inicio = int((indice < pd.Timestamp(inicio)).sum())
    p_fim = int((indice < pd.Timestamp(fim)).sum())
    # Fase 2: o embargo abre o buraco entre o fim do treino e o começo do teste.
    fim_treino = max(0, p_inicio - embargo)
    # Fase 3: no modo móvel o treino começa N pregões antes do seu fim; no acumulado, no zero.
    comeco_treino = max(0, fim_treino - janela_treino) if janela_treino else 0
    # Saída: o treino no modo pedido, o teste no intervalo fechado.
    return np.arange(comeco_treino, fim_treino), np.arange(p_inicio, p_fim)


def sweep_gradiente_encadeado(prices, windows, horizons, slope_lag, vol_lag, n_faixas,
                              divisoes, n_boot=0, semente=42, janela_treino=None):
    """
    Varre as janelas com VALIDAÇÃO ENCADEADA: várias divisões sucessivas, episódios somados.

    Por que existe: com uma divisão só, o teste da GGBR4 cobre 1.410 dos 6.691 pregões — 79% da
    história nunca verifica nada, serve apenas para calibrar cortes de decil. É por isso que as
    janelas longas sobram com dois episódios: não falta história, falta janela de teste. Aqui a
    história ociosa vira evidência: cada divisão tem seu próprio treino (acumulado, tudo que veio
    antes dela) e seus próprios cortes de decil, e os episódios de todas elas são somados no fim.
    A disciplina anti-vazamento fica mais estrita, não menos — os cortes são recalculados por
    divisão, então nenhum corte enxerga o futuro da sua própria divisão.

    De brinde, responde a ressalva de dependência de época aberta em 22/08/2026: as colunas
    `episodios_por_divisao` e `positivos_por_divisao` mostram o resultado época a época. Se o efeito
    só existe na última divisão, é regime recente; se atravessa todas, é estrutura.

    Entrada: prices (OHLCV), windows, horizons, slope_lag, vol_lag, n_faixas, divisoes (lista de
    pares (inicio, fim) em ordem cronológica), n_boot e semente (do intervalo de confiança da média;
    n_boot=0 desliga), janela_treino (None = treino acumulado; inteiro = treino móvel de N pregões,
    para testar se cortes calibrados só no passado recente sustentam o mesmo resultado).
    Fase 1: construir a distância até a média para todas as janelas de uma vez, normalizar em escore
            padronizado e anexar os alvos.
    Fase 2: para cada janela e horizonte, percorrer as divisões, cada uma com cortes próprios,
            acumulando as posições do decil extremo e as posições de teste.
    Fase 3: agrupar em episódios sobre a união das divisões. Agrupar no conjunto todo, e não por
            divisão, é o certo: dois dias extremos em lados opostos de uma fronteira de divisão
            ainda têm retornos futuros sobrepostos, logo ainda são o mesmo episódio.
    Fase 4: medir proteção, excesso, gradiente e intervalo sobre o conjunto somado.
    Saída: DataFrame com uma linha por (janela, horizonte), com as MESMAS colunas de
    `sweep_gradiente` mais `n_divisoes` (quantas divisões o cálculo de fato usou),
    `divisoes_oferecidas` (quantas a peneira de qualidade entregou), `pregoes_medidos`,
    `inicio_medido`/`fim_medido` (as bordas da janela de tempo medida),
    `episodios_por_divisao` e `positivos_por_divisao`.

    As quatro colunas da janela medida existem porque uma divisão pode cair DEPOIS da peneira, por
    falta de treino anterior: a PRIO3 recebe três divisões aprovadas e usa duas, porque a de 2010
    não tem história antes dela para calibrar os cortes. Sem essas colunas, a taxa-base sai na
    planilha sem o período que a sustenta, e comparar dois papéis vira comparar duas épocas.
    """
    # Fase 1: uma única construção de features para todas as janelas.
    df, _feats = build_features(prices.copy(), list(windows), [0.0], [1], slope_lag)
    df = add_dist_zscore(df, list(windows), vol_lag)
    df = add_forward_returns(df, horizons)

    # Acumulador das linhas da varredura.
    linhas = []
    # Fase 2: cada janela, cada horizonte.
    for w in windows:
        # Coluna do escore padronizado desta janela.
        col_z = f"mma_dist_z_w{w}"
        for h in horizons:
            # Só as duas colunas necessárias, sem NaN (aquecimento + cauda sem retorno futuro).
            d = df[[col_z, f"ret_{h}d"]].dropna().astype(float)
            # Amostra vazia: linha em branco, com as colunas extras da validação encadeada.
            if len(d) < 3 * n_faixas:
                linhas.append({**_linha_vazia(w, h), "n_divisoes": 0,
                               "divisoes_oferecidas": len(divisoes), "pregoes_medidos": 0,
                               "inicio_medido": "", "fim_medido": "",
                               "episodios_por_divisao": "", "positivos_por_divisao": ""})
                continue
            z, y = d[col_z], d[f"ret_{h}d"]
            # Acumuladores das divisões: posições extremas, posições de teste, faixas atribuídas.
            ext_todas, teste_todas, faixa_todas = [], [], []
            # Gradientes medidos divisão a divisão, para depois virarem média.
            grads_tr, grads_te, ep_div = [], [], []
            # Último treino visto — é o que representa o treino na coluna herdada.
            ultimo_tr, ultima_faixa = np.array([], dtype=int), None
            for inicio, fim in divisoes:
                # Cada divisão: treino acumulado até a borda, teste fechado no intervalo.
                tr, te = divide_por_janela_calendario(d.index, inicio, fim, embargo=h,
                                                      janela_treino=janela_treino)
                # Divisão sem treino ou sem teste utilizável é pulada, sem quebrar a varredura.
                if len(tr) < 3 * n_faixas or len(te) == 0:
                    continue
                # Cortes de decil desta divisão, vindos SÓ do treino dela.
                faixa = atribui_faixa(z, quantis_do_treino(z, tr, n_faixas))
                # As posições do decil extremo dentro do teste desta divisão.
                ext = te[(faixa.iloc[te] == 0).values]
                # Guardar tudo para a medição somada.
                ext_todas.append(ext); teste_todas.append(te)
                faixa_todas.append(faixa.iloc[te])
                grads_tr.append(_gradiente(faixa, y, tr)); grads_te.append(_gradiente(faixa, y, te))
                ep_div.append(ext)
                ultimo_tr, ultima_faixa = tr, faixa
            # Nenhuma divisão utilizável: linha em branco.
            if not teste_todas:
                linhas.append({**_linha_vazia(w, h), "n_divisoes": 0,
                               "divisoes_oferecidas": len(divisoes), "pregoes_medidos": 0,
                               "inicio_medido": "", "fim_medido": "",
                               "episodios_por_divisao": "", "positivos_por_divisao": ""})
                continue
            # Fase 3: unir as divisões e agrupar em episódios sobre o conjunto todo.
            ext_uni = np.sort(np.concatenate(ext_todas)) if ext_todas else np.array([], dtype=int)
            te_uni = np.sort(np.concatenate(teste_todas))
            faixa_uni = pd.concat(faixa_todas).sort_index()
            grupos = agrupa_episodios(ext_uni, h)
            # Fase 4: proteção sobre os episódios somados.
            ep_pos = sum(1 for g in grupos if float(y.iloc[g].mean()) > 0.0)
            prot = (ep_pos / len(grupos)) if len(grupos) else float("nan")
            prot_lo = _limite_inferior_proporcao(ep_pos, len(grupos)) if len(grupos) else float("nan")
            freq_base = float((y.iloc[te_uni] > 0).mean())
            # Excesso do decil extremo sobre a média de todo o teste somado.
            excesso = (float(y.iloc[ext_uni].mean()) - float(y.iloc[te_uni].mean())
                       if len(ext_uni) else float("nan"))
            # Gradiente somado: medido sobre a união, com a faixa que cada divisão atribuiu.
            posicoes_uni = np.searchsorted(d.index, faixa_uni.index)
            g_te = _gradiente(faixa_uni.reset_index(drop=True),
                              y.iloc[posicoes_uni].reset_index(drop=True),
                              np.arange(len(posicoes_uni)))
            # Intervalo da média, quando pedido.
            ic_lo, ic_hi = ((float("nan"), float("nan")) if n_boot <= 0 or len(ext_uni) == 0
                            else ic_bootstrap_blocos(y.iloc[ext_uni].to_numpy(), h, n_boot, semente))
            # Abertura por época: episódios e acertos de cada divisão, na ordem cronológica.
            por_div = [agrupa_episodios(e, h) for e in ep_div]
            s_ep = "|".join(str(len(g)) for g in por_div)
            s_pos = "|".join(str(sum(1 for b in g if float(y.iloc[b].mean()) > 0.0))
                             for g in por_div)
            # A linha desta combinação.
            linhas.append({
                "window": int(w), "horizonte": int(h),
                # gradiente de treino: média entre as divisões (os treinos se sobrepõem, então
                # somá-los contaria os mesmos dias várias vezes — a média é a leitura honesta).
                "grad_train": float(np.nanmean(grads_tr)) if grads_tr else float("nan"),
                "grad_test": g_te,
                "n_train": len(ultimo_tr), "n_test": len(te_uni),
                "excesso_decil0": excesso, "n_decil0": int(len(ext_uni)),
                "episodios_decil0": len(grupos),
                # Episódios extremos no treino da ÚLTIMA divisão — o maior deles, já que
                # o treino é acumulado. Serve só à peneira do critério anterior.
                "episodios_decil0_train": conta_episodios(
                    ultimo_tr[(ultima_faixa.iloc[ultimo_tr] == 0).values], h),
                "ic_lo": ic_lo, "ic_hi": ic_hi,
                "episodios_positivos": ep_pos, "prot_episodios": prot,
                "prot_lo": prot_lo, "freq_pos_base": freq_base,
                "n_divisoes": len(por_div),
                # Sobre QUE janela de tempo a taxa-base foi medida. Sem isso, 60,4% da PRIO3 e
                # 53,3% da GGBR4 parecem comparáveis, quando o primeiro cobre 2018-2026 e o segundo
                # cobre vinte anos: das cinco divisões, a PRIO3 usa duas (06/09/2026).
                "divisoes_oferecidas": len(divisoes),
                "pregoes_medidos": len(te_uni),
                "inicio_medido": str(d.index[te_uni[0]].date()),
                "fim_medido": str(d.index[te_uni[-1]].date()),
                "episodios_por_divisao": s_ep, "positivos_por_divisao": s_pos})
    # Saída: uma linha por (janela, horizonte), ordenada para leitura.
    return pd.DataFrame(linhas).sort_values(["horizonte", "window"]).reset_index(drop=True)


def agrupa_episodios(posicoes, gap):
    """
    Agrupa os dias de evento em EPISÓDIOS independentes, devolvendo os grupos.

    Por que existe: `extremos.conta_episodios` já devolvia quantos episódios existem, e isso bastava
    enquanto o número servia só de ressalva. Com o critério novo — "com que confiança o evento não
    vira negativo" — cada episódio virou uma **observação**, e é preciso saber quais dias formam
    cada um para perguntar se aquele episódio terminou positivo. Aplica exatamente a mesma regra da
    contagem (salto maior que `gap` abre episódio novo), e o teste amarra as duas: o número de
    grupos daqui é sempre igual ao que a contagem de lá devolve.

    Entrada: posicoes (índices posicionais dos dias de evento), gap (horizonte em dias — dois dias
    separados por menos que isso têm retornos futuros sobrepostos, logo não são independentes).
    Fase 1: sem eventos, nenhum grupo.
    Fase 2: ordenar e percorrer, fechando o grupo corrente sempre que o salto passa de `gap`.
    Saída: lista de arrays, um por episódio, na ordem temporal.
    """
    # Fase 1: sem eventos, nenhum grupo.
    p = np.sort(np.asarray(posicoes))
    if p.size == 0:
        return []
    # Fase 2: os pontos de corte são os saltos maiores que o gap.
    cortes = np.flatnonzero(np.diff(p) > gap) + 1
    # np.split devolve os pedaços entre os cortes — um por episódio.
    return np.split(p, cortes)


def _limite_inferior_proporcao(k, n, alpha=0.05):
    """
    Limite inferior do intervalo de confiança exato (Clopper-Pearson) de uma proporção.

    Por que existe: o critério de escolha passou a ser a **confiança** de que o evento não vira
    negativo, e confiança sobre uma proporção medida em poucas observações é justamente onde a
    intuição erra. Dois acertos em dois episódios parecem 100%, mas o limite inferior é 0,16 — não
    autorizam conclusão nenhuma. Usar o intervalo exato faz a exigência de amostra agir sozinha,
    sem regra extra de mínimo de episódios: setups degenerados se eliminam pela largura.

    Entrada: k (episódios positivos), n (episódios no total), alpha (0,05 → confiança de 95%).
    Fase 1: sem observações não há proporção; nenhum acerto dá limite inferior zero.
    Fase 2: o limite inferior exato é o quantil alpha/2 de uma distribuição beta(k, n-k+1).
    Saída: float entre 0 e 1.
    """
    # Fase 1: casos de borda.
    if n <= 0:
        return float("nan")
    if k <= 0:
        return 0.0
    # Fase 2: quantil da beta — a forma fechada do intervalo exato para uma proporção.
    return float(beta.ppf(alpha / 2, k, n - k + 1))


def setup_mais_protegido(tabela, barra_prot=0.5):
    """
    Escolhe, por horizonte, o setup que protege de perder com o MAIOR número de episódios.

    Por que existe: é a inversão do critério anterior, e a inversão é do usuário. `melhor_setup`
    perseguia o efeito mais forte, e o efeito mais forte mora exatamente onde há um ou dois
    episódios — a busca terminava sempre num lugar onde nada pode ser medido. O critério novo troca
    o alvo: não interessa o tamanho do excesso, interessa a confiança de que o evento **não vira
    negativo**; e entre os setups que passam dessa barra, vence o que reúne mais episódios
    independentes, porque é ele que comporta receber novos parâmetros depois (um segundo nó da
    árvore) sem que a amostra se desmanche.

    Entrada: tabela (saída de `sweep_gradiente`, já com as colunas de proteção), barra_prot (piso
    absoluto do limite inferior; 0,5 = "mais provável que não, com confiança de 95%"). A barra
    efetiva de cada linha é a MAIOR entre esse piso e a taxa-base do papel — proteger menos que a
    taxa-base é proteger menos que não fazer nada.
    Fase 1: por horizonte, separar os setups que passam da barra.
    Fase 2: entre eles, o de maior número de episódios; empate desfeito pela proteção maior.
    Fase 3: montar a linha, trazendo junto a taxa-base do papel no mesmo período — sem ela,
            "protege de perder" num papel que subiu no período é conquista de ninguém.
    Saída: DataFrame com uma linha por horizonte que tenha ao menos um setup aprovado.
    """
    # Acumulador das linhas, uma por horizonte.
    linhas = []
    # Fase 1: cada horizonte é uma decisão independente.
    for h in sorted(tabela["horizonte"].unique()):
        # Só as linhas deste horizonte, com proteção medida.
        s = tabela[(tabela["horizonte"] == h) & tabela["prot_lo"].notna()]
        # A barra efetiva de cada linha: a MAIOR entre a moeda honesta (`barra_prot`) e a
        # taxa-base do próprio papel no mesmo período. A segunda parte é o que impede a armadilha
        # da taxa-base: num papel que sobe em 55% dos dias quaisquer, proteger em 52% dos episódios
        # é proteger MENOS que não fazer nada, por mais confiante que seja a medida.
        barra = s["freq_pos_base"].clip(lower=barra_prot)
        # Os que passam da barra de confiança.
        ok = s[s["prot_lo"] > barra]
        # Nenhum aprovado neste horizonte: não há escolha a registrar.
        if ok.empty:
            continue
        # Fase 2: mais episódios primeiro; empate vai para a proteção maior.
        esc = ok.sort_values(["episodios_decil0", "prot_lo"], ascending=False).iloc[0]
        # Fase 3: a linha, com a taxa-base ao lado para leitura honesta.
        linhas.append({
            "horizonte": int(h),
            "janela": int(esc["window"]),
            # o que decidiu a escolha
            "episodios_decil0": int(esc["episodios_decil0"]),
            "episodios_positivos": int(esc["episodios_positivos"]),
            "prot_episodios": float(esc["prot_episodios"]),
            "prot_lo": float(esc["prot_lo"]),
            # o que a mesma medida dá em qualquer dia, sem condicionar em nada
            "freq_pos_base": float(esc["freq_pos_base"]),
            # o que o critério anterior olhava, agora só como leitura lateral
            "excesso_decil0": float(esc["excesso_decil0"]),
            "grad_test": float(esc["grad_test"]),
            "n_decil0": int(esc["n_decil0"]),
            # quantos setups passaram da barra neste horizonte
            "n_aprovados": int(len(ok)),
        })
    # Saída: uma linha por horizonte com aprovados.
    return pd.DataFrame(linhas)


# Legenda das colunas (convenção do projeto: documentar toda coluna de saída).
SWEEP_DECIS_DICIONARIO = [
    ("ticker", "Papel analisado. Cada um tem seus próprios cortes de decil, calculados no treino."),
    ("window", "Janela da média móvel aritmética varrida, um valor por linha."),
    ("horizonte", "Horizonte do retorno futuro, em dias (o alvo ret_{h}d)."),
    ("grad_test", "GRADIENTE DOS DECIS fora da amostra: correlação de postos entre o índice do decil "
                  "e o retorno futuro médio, com sinal invertido. POSITIVO = o decil mais afastado "
                  "para baixo rende mais, que é a direção da hipótese. É a métrica central."),
    ("grad_train", "O mesmo gradiente medido dentro da amostra (treino). Comparar com grad_test: se "
                   "o gradiente só existe no treino, é ilusão."),
    ("excesso_decil0", "Retorno médio do decil mais negativo MENOS o retorno médio de todo o teste. "
                       "É a métrica que vínhamos usando antes; mede só a ponta, não a curva inteira, "
                       "e por isso tem menos poder estatístico que o gradiente."),
    ("n_train / n_test", "Número de dias em cada conjunto, após remover aquecimento e cauda."),
]


def main() -> None:
    """
    I/O da varredura: baixa os papéis, varre as janelas e grava planilha + gráficos do gradiente.

    Por que existe: `sweep_gradiente` é pura; este invólucro isola o download e a escrita em disco.
    Roda os papéis de `config.EXTREMOS_TICKERS`, na mesma janela de calendário, para que a curva de
    um papel seja comparável à do outro.

    Fase 1: diretório de saída.
    Fase 2: por papel, baixar e varrer todas as janelas de `config.SWEEP_DECIS_WINDOWS`.
    Fase 3: empilhar, gravar a planilha e imprimir onde o gradiente é máximo.
    Fase 4: um gráfico por horizonte, com uma curva por papel — é ele que mostra se a relação com a
            janela é suave (estrutura) ou serrilhada (ruído).
    """
    # Fase 1: diretório de saída.
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    janelas = config.SWEEP_DECIS_WINDOWS
    print(f"VARREDURA DO GRADIENTE DOS DECIS — {len(janelas)} janelas de {janelas[0]} a {janelas[-1]}")
    print(f"papéis: {', '.join(config.EXTREMOS_TICKERS)} | teste a partir de {config.EXTREMOS_INICIO_TESTE}")

    # Fase 2: varrer cada papel.
    partes = []
    for t in config.EXTREMOS_TICKERS:
        prices = load_prices(f"{t}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD)
        tab = sweep_gradiente(prices, janelas, config.HORIZONS, config.SLOPE_LAG,
                              config.EXTREMOS_VOL_LAG, config.EXTREMOS_N_FAIXAS,
                              config.TEST_FRAC, config.EXTREMOS_INICIO_TESTE)
        tab.insert(0, "ticker", t)
        partes.append(tab)
        print(f"  {t}: {len(prices)} pregões varridos")
    # Fase 3: empilhar tudo.
    todos = pd.concat(partes, ignore_index=True)

    # Onde o gradiente é máximo, por horizonte — a pergunta que motivou a varredura.
    print(f"\n{'='*78}\nGRADIENTE MÉDIO ENTRE OS PAPÉIS, POR JANELA E HORIZONTE")
    for h in config.HORIZONS:
        s = todos[todos["horizonte"] == h]
        media = s.groupby("window")["grad_test"].mean()
        # Janela de gradiente máximo e a média em faixas largas, para ver a tendência.
        wmax = int(media.idxmax())
        print(f"\n  horizonte {h} dias — máximo em w={wmax} (gradiente {media.max():+.3f})")
        for lo, hi in ((3, 25), (26, 50), (51, 100), (101, 150), (151, 200)):
            faixa = media[(media.index >= lo) & (media.index <= hi)]
            if len(faixa):
                print(f"    janelas {lo:>3}–{hi:<3}: gradiente médio = {faixa.mean():+.3f}  "
                      f"| positivo em {int((faixa > 0).sum())}/{len(faixa)} janelas")
    # Proporção geral de gradientes positivos (o número que resume a varredura).
    val = todos["grad_test"].dropna()
    print(f"\n  no total: {int((val > 0).sum())}/{len(val)} combinações com gradiente positivo "
          f"({100 * (val > 0).mean():.1f}%)")

    # Gravar a planilha com a legenda.
    caminho = out / "sweep_decis.xlsx"
    with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
        todos.to_excel(writer, sheet_name="gradiente", index=False)
        todos.pivot_table(index="window", columns=["horizonte"], values="grad_test",
                          aggfunc="mean").to_excel(writer, sheet_name="media_por_janela")
        pd.DataFrame(SWEEP_DECIS_DICIONARIO, columns=["coluna", "descrição"]).to_excel(
            writer, sheet_name="dicionário", index=False)

    # Fase 4: um gráfico por horizonte — curva de cada papel mais a média entre eles.
    for h in config.HORIZONS:
        s = todos[todos["horizonte"] == h]
        fig, ax = plt.subplots(figsize=(12, 5))
        for t in config.EXTREMOS_TICKERS:
            st = s[s["ticker"] == t]
            ax.plot(st["window"], st["grad_test"], linewidth=0.9, alpha=0.55, label=t)
        media = s.groupby("window")["grad_test"].mean()
        ax.plot(media.index, media.values, linewidth=2.6, color="black", label="média")
        ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("janela da média móvel aritmética")
        ax.set_ylabel("gradiente dos decis (fora da amostra)")
        ax.set_title(f"Gradiente dos decis por janela — horizonte de {h} dias")
        ax.legend(ncol=4, fontsize=8)
        png = out / f"sweep_decis_{h}d.png"
        fig.savefig(png, dpi=120, bbox_inches="tight"); plt.close(fig)
        print(f"  gráfico salvo em {png}")

    # Leitura honesta da curva.
    print("\nComo ler: curva SUAVE ao longo das janelas indica estrutura (janelas vizinhas são quase "
          "a mesma informação, então devem dar resultados parecidos). Curva SERRILHADA indica ruído.")
    print(f"Planilha salva em {caminho}")


if __name__ == "__main__":
    # Executar a varredura quando chamado como script.
    main()
