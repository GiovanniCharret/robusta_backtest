"""
Perfil das DUAS caudas do afastamento — o núcleo analítico da triagem.

Por que este módulo existe: até aqui medimos quase sempre a cauda de baixo (o decil mais afastado
para baixo, que rende acima da média). Para saber se existe um lado VENDIDO é preciso medir a cauda
de cima em **retorno absoluto**, e não apenas em relação à média do próprio papel.

A distinção é a razão de ser deste módulo, e é fácil de errar: num papel cuja deriva é positiva, o
decil mais alto pode render **abaixo da média do papel e ainda assim ser positivo**. Render menos
que a própria média **não é cair**. Operar vendido com base nessa confusão seria um erro caro, então
a coluna `d9_negativo_absoluto` responde à pergunta certa de forma explícita.

O módulo também é a peça que a tela diária vai reutilizar: para cada papel, "em que decil ele está
hoje" e "o que historicamente aconteceu depois dos dias naquele decil", com o número de episódios
independentes e o intervalo de confiança ao lado — evidência junto do sinal, nunca sinal sozinho.

Mantém a disciplina anti-vazamento do projeto: cortes de decil só do treino, desvio-padrão móvel
causal, embargo igual ao horizonte.
"""

import numpy as np                                          # arrays e NaN
import pandas as pd                                         # DataFrames do perfil
from robusta_ml.target import add_forward_returns           # alvos ret_{h}d
from robusta_ml.features_mma import build_features          # distância até a média
from robusta_ml.ml_model import temporal_split              # split por fração
from robusta_ml.extremos import (add_dist_zscore, quantis_do_treino, atribui_faixa,
                                 divide_por_calendario, conta_episodios, ic_bootstrap_blocos)


def _cauda(y, faixa, posicoes, alvo, h, n_boot, semente):
    """
    Estatísticas de UMA cauda (um decil), medidas em retorno absoluto.

    Por que existe: as duas caudas pedem exatamente as mesmas medidas, e calcular cada uma no seu
    próprio bloco de código convidaria a divergirem — o que inviabilizaria a comparação entre elas.

    Entrada: y (retornos futuros), faixa (decil de cada dia), posicoes (índices do conjunto de
    teste), alvo (índice do decil desejado), h (horizonte, usado como bloco e como gap de episódio),
    n_boot e semente (bootstrap).
    Fase 1: selecionar as posições do conjunto que caem no decil pedido.
    Fase 2: sem dias no decil, devolver medidas vazias sem quebrar o relatório.
    Fase 3: média, frequência de retornos positivos, contagem de dias, episódios independentes e
            intervalo de confiança por blocos (que devolve ausência de intervalo quando degenera).
    Saída: dict com as seis medidas.
    """
    # Fase 1: dias do conjunto que estão no decil pedido.
    pos = posicoes[(faixa.iloc[posicoes] == alvo).values]
    # Fase 2: decil vazio — devolver medidas neutras.
    if len(pos) == 0:
        return {"media": float("nan"), "freq_pos": float("nan"), "n": 0,
                "episodios": 0, "ic_lo": float("nan"), "ic_hi": float("nan")}
    # Retornos futuros observados após esses dias.
    v = y.iloc[pos].values.astype(float)
    # Fase 3: intervalo por blocos do tamanho do horizonte (corrige retornos sobrepostos).
    lo, hi = ic_bootstrap_blocos(v, bloco=h, n_boot=n_boot, semente=semente)
    # Saída: as medidas desta cauda.
    return {"media": float(v.mean()), "freq_pos": float((v > 0).mean()), "n": int(len(v)),
            "episodios": conta_episodios(pos, h), "ic_lo": lo, "ic_hi": hi}


def perfil_extremos(prices, windows, horizons, slope_lag, vol_lag, n_faixas,
                    test_frac=0.2, data_inicio_teste=None, n_boot=1000, semente=42):
    """
    Perfila as duas caudas de um papel, por janela e horizonte, em retorno absoluto.

    Por que existe: é a base de decisão da triagem — diz, para cada combinação, se a cauda de baixo
    sobe, se a cauda de cima **cai de verdade** (e não apenas rende menos que a média), e com quanta
    evidência por trás. Pura: sem rede nem disco, testável offline.

    Entrada: prices (OHLCV) e os parâmetros do estudo de caudas; `data_inicio_teste` fixa a janela
    de teste por calendário quando vários papéis precisam ser comparáveis entre si.

    Fase 1: construir a distância até a média para todas as janelas de uma vez, normalizar em
            escore padronizado e anexar os retornos futuros.
    Fase 2: por janela e horizonte: limpar NaN, dividir treino/teste com embargo igual ao horizonte,
            cortar os decis SÓ com o treino e aplicá-los aos dois conjuntos.
    Fase 3: medir a taxa-base do teste, o gradiente dos decis, e as duas caudas (decil 0 e o mais
            alto ocupado) com `_cauda`.
    Fase 4: marcar explicitamente se a cauda de cima é negativa em ABSOLUTO — a coluna que decide
            se existe um lado vendido sustentável.
    Saída: DataFrame com uma linha por (janela, horizonte).
    """
    # Fase 1: features de todas as janelas numa só construção + escore padronizado + alvos.
    df, _feats = build_features(prices.copy(), list(windows), [0.0], [1], slope_lag)
    df = add_dist_zscore(df, list(windows), vol_lag)
    df = add_forward_returns(df, horizons)

    # Acumulador das linhas do perfil.
    linhas = []
    # Fase 2: cada janela, cada horizonte.
    for w in windows:
        col_z = f"mma_dist_z_w{w}"
        for h in horizons:
            # Limpar aquecimento (média + desvio móvel) e cauda sem retorno futuro conhecido.
            d = df[[col_z, f"ret_{h}d"]].dropna().astype(float)
            # Amostra insuficiente para formar decis: linha vazia, sem quebrar a varredura.
            if len(d) < 3 * n_faixas:
                continue
            # Split com embargo = horizonte; por calendário quando comparamos papéis.
            if data_inicio_teste is not None:
                tr, te = divide_por_calendario(d.index, data_inicio_teste, embargo=h)
            else:
                tr, te = temporal_split(len(d), embargo=h, test_frac=test_frac)
            # Sem treino ou sem teste não há o que medir.
            if len(tr) == 0 or len(te) == 0:
                continue
            # Cortes de decil vindos SÓ do treino, aplicados aos dois conjuntos.
            z, y = d[col_z], d[f"ret_{h}d"]
            faixa = atribui_faixa(z, quantis_do_treino(z, tr, n_faixas))
            # Índice do decil mais alto efetivamente ocupado (pode ser < n_faixas-1 se houve empates).
            alto = int(faixa.iloc[te].max()) if faixa.iloc[te].notna().any() else 0

            # Fase 3: taxa-base do teste (o retorno médio sem condicionar em nada).
            base = float(y.iloc[te].mean())
            # Gradiente dos decis: correlação de postos entre índice do decil e retorno médio.
            medias = y.iloc[te].groupby(faixa.iloc[te]).mean()
            if len(medias) >= 3:
                from scipy.stats import spearmanr
                rho, _p = spearmanr(medias.index.values, medias.values)
                gradiente = float("nan") if np.isnan(rho) else -float(rho)
            else:
                gradiente = float("nan")
            # As duas caudas, medidas do mesmo jeito.
            d0 = _cauda(y, faixa, te, 0, h, n_boot, semente)
            d9 = _cauda(y, faixa, te, alto, h, n_boot, semente)

            # Fase 4 e Saída: a linha, com a marca explícita do lado vendido.
            linhas.append({
                "window": int(w), "horizonte": int(h), "base_test": base, "gradiente": gradiente,
                "d0_media": d0["media"], "d0_freq_pos": d0["freq_pos"], "d0_n": d0["n"],
                "d0_episodios": d0["episodios"], "d0_ic_lo": d0["ic_lo"], "d0_ic_hi": d0["ic_hi"],
                "d0_excesso": d0["media"] - base,
                "d9_media": d9["media"], "d9_freq_pos": d9["freq_pos"], "d9_n": d9["n"],
                "d9_episodios": d9["episodios"], "d9_ic_lo": d9["ic_lo"], "d9_ic_hi": d9["ic_hi"],
                "d9_excesso": d9["media"] - base,
                # A coluna que responde a pergunta do lado vendido: CAI, e não apenas "rende menos".
                "d9_negativo_absoluto": bool(d9["media"] < 0) if not np.isnan(d9["media"]) else False,
            })
    # Saída: uma linha por (janela, horizonte).
    return pd.DataFrame(linhas)
