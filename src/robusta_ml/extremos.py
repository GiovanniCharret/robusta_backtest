"""
Estudo do AFASTAMENTO EXTREMO da mma — testa a hipótese empírica do usuário.

A afirmação em teste (usuário, 22/08/2026): "quando uma empresa se afasta demais da mmaX (90 ou
200), algo relevante está acontecendo. Para a GGBR4 — ótima empresa — se ela se afasta
negativamente, é sinal de que algo no macro aconteceu, ou um mero ruído que abre oportunidade."

Por que este módulo existe (e por que o R²≈0 do pipeline NÃO refutou essa hipótese):
  1. O OLS mede a MÉDIA CONDICIONAL sobre TODOS os dias; a afirmação é sobre as CAUDAS (~2% dos
     dias). ~50 linhas em ~2.500 não movem o R² global — a métrica está cega para o fenômeno.
  2. A frase descreve uma MISTURA (macro vs. ruído). Se metade dos eventos continua caindo e metade
     reverte, a média condicional é exatamente zero e o R² é zero, COM estrutura enorme presente.
  3. "Afastar demais" é não-linear (U / taco de hóquei); reta ajustada sobre U dá inclinação ~0.

A troca central: sai o R², entra o RETORNO MÉDIO FUTURO POR FAIXA, com intervalo de confiança.

Combina cinco ideias aprovadas pelo usuário (companion planning/html/IDEIAS_MMA_EXTREMOS.html):
  1.1 z-score da dist (define a régua de "demais"), 2.1 curva de decis (cortes = quantis do TREINO,
  que é o item 1.2), 2.3 assimetria (faixa extrema negativa vs. positiva), 3.1 inclinação da mma
  como separador de regime (o teste direto da tese: tendência de fundo de pé = ruído/oportunidade;
  tendência virada = macro), 3.4 estrutura a termo (quantas janelas estão extremas ao mesmo tempo).

Duas salvaguardas contra autoengano, embutidas por causa do tamanho da amostra:
  - EPISÓDIOS, não dias: eventos extremos vêm em blocos (uma crise gera 30 dias seguidos), então
    dias contíguos são agrupados num só episódio. É o "n" honesto.
  - BOOTSTRAP POR BLOCOS para o IC: retornos futuros sobrepostos tornam o IC ingênuo otimista.

Escopo travado pelo usuário: só mma, só GGBR4.
"""

from pathlib import Path                                    # caminhos de saída
import numpy as np                                          # arrays, quantis, bootstrap
import pandas as pd                                         # DataFrames do relatório
import matplotlib                                           # backend sem display
matplotlib.use("Agg")                                       # renderiza direto para arquivo
import matplotlib.pyplot as plt                             # curva de decis
from robusta_ml import config                               # fonte única dos parâmetros
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.target import add_forward_returns           # alvos ret_{h}d
from robusta_ml.features_mma import build_features          # dist e slope da mma (já testados)
from robusta_ml.ml_model import temporal_split              # mesmo split anti-vazamento do pipeline


def add_dist_zscore(df, windows, vol_lag):
    """
    Acrescenta `mma_dist_z_w{w}` = dist normalizada pela sua própria dispersão recente (item 1.1).

    Por que existe: "afastar demais" é RELATIVO. Uma distância de −12% num período calmo é um
    evento; em 2020 é terça-feira. Dividir a dist pelo desvio-padrão móvel dela mesma torna o
    limiar auto-calibrado — é a operacionalização honesta da palavra "demais", e continua 100%
    derivado da mma (nenhum indicador novo entra).

    Entrada: df (com as colunas mma_dist_w{w}), windows (janelas), vol_lag (janela do desvio móvel).
    Fase 1: para cada janela, calcular o desvio-padrão móvel da dist sobre as últimas vol_lag
            barras — usa apenas passado e o próprio t, então não vaza futuro.
    Fase 2: dividir a dist pelo desvio; onde o desvio é 0 (série chapada), o resultado vira NaN
            para não gerar infinito.
    Fase 3: concatenar todas as colunas **de uma vez**. Acrescentá-las uma a uma fragmentava a
            estrutura interna do pandas e disparava `PerformanceWarning` na varredura de 145
            janelas — corrigido em 07/09/2026.
    Saída: um df novo, com uma coluna mma_dist_z_w{w} por janela.
    """
    # Acumulador das colunas novas, na ordem das janelas pedidas.
    novas = {}
    # Fase 1 e 2: uma coluna z por janela.
    for w in windows:
        # Coluna de distância contínua já produzida por build_features.
        dist = df[f"mma_dist_w{w}"]
        # Desvio-padrão móvel da própria distância (janela causal: passado + t).
        desvio = dist.rolling(vol_lag).std()
        # Desvio zero viraria divisão por zero → NaN explícito (linha descartada depois).
        desvio = desvio.replace(0.0, np.nan)
        # z = quantos desvios típicos a distância de hoje representa.
        novas[f"mma_dist_z_w{w}"] = dist / desvio
    # Fase 3: uma concatenação só, alinhada pelo índice (o mesmo, por construção).
    if novas:
        df = pd.concat([df, pd.DataFrame(novas, index=df.index)], axis=1)
    # Saída: df enriquecido.
    return df


def quantis_do_treino(x, train_idx, n_faixas):
    """
    Cortes de faixa (quantis) calculados SÓ nas linhas de treino (itens 1.2 e 2.1).

    Por que existe: fatiar por quantil fixa a TAXA DE EVENTOS antes de olhar o resultado (10% dos
    dias por decil), em vez de escolher um limiar a dedo olhando a resposta — que seria p-hacking.
    E calcular no treino evita que o limiar seja informado pelo futuro (mesma disciplina do
    standardize e do binning).

    Entrada: x (Series do z-score), train_idx (posições de treino), n_faixas (10 = decis).
    Fase 1: recortar só as linhas de treino e descartar NaN (warm-up).
    Fase 2: calcular os n_faixas-1 cortes internos (quantis 1/n, 2/n, …).
    Fase 3: remover cortes duplicados (série com pouca variação geraria bordas repetidas).
    Saída: lista ordenada de cortes internos (float).
    """
    # Fase 1: só treino, sem NaN.
    amostra = x.iloc[train_idx].dropna()
    # Sem amostra suficiente não há cortes a calcular.
    if len(amostra) == 0:
        return []
    # Fase 2: quantis internos (exclui 0 e 1, que são os extremos da própria amostra).
    qs = [i / n_faixas for i in range(1, n_faixas)]
    cortes = [float(amostra.quantile(q)) for q in qs]
    # Fase 3: descartar duplicados preservando a ordem (série pouco variada).
    unicos = []
    for c in cortes:
        if not unicos or c > unicos[-1]:
            unicos.append(c)
    # Saída: cortes internos únicos e crescentes.
    return unicos


def atribui_faixa(x, cortes):
    """
    Converte o z-score no índice da faixa (0 = mais negativa), aplicando cortes já calculados.

    Por que existe: separar o CÁLCULO dos cortes (só treino) da APLICAÇÃO deles (treino + teste) é
    o que mantém a disciplina anti-vazamento — a mesma separação de `fit` e `transform`.

    Entrada: x (Series do z-score), cortes (bordas internas vindas do treino).
    Fase 1: sem cortes, tudo cai na faixa 0 (degenerado, mas não quebra).
    Fase 2: np.searchsorted põe cada valor à direita do corte que o precede → índice da faixa.
    Fase 3: preservar NaN como NaN (linha sem z válido não pertence a faixa nenhuma).
    Saída: Series float com o índice da faixa (NaN onde x é NaN).
    """
    # Fase 1: caso degenerado sem cortes.
    if not cortes:
        return pd.Series(np.where(x.notna(), 0.0, np.nan), index=x.index)
    # Fase 2: índice da faixa por busca binária nas bordas.
    faixa = np.searchsorted(np.asarray(cortes, dtype=float), x.values, side="right").astype(float)
    # Fase 3: onde o z é NaN, a faixa também é NaN.
    faixa[np.isnan(x.values)] = np.nan
    # Saída: Series alinhada ao índice original.
    return pd.Series(faixa, index=x.index)


def conta_episodios(posicoes, gap):
    """
    Conta EPISÓDIOS independentes, não dias (a salvaguarda central contra o "n" inflado).

    Por que existe: eventos extremos vêm em blocos — uma crise gera 30 dias seguidos abaixo do
    limiar. Contá-los como 30 observações independentes infla a confiança de forma grosseira.
    Dias separados por menos que `gap` (o horizonte, cujos retornos futuros se sobrepõem) contam
    como UM episódio. É o número honesto para julgar se o resultado é conclusivo.

    Entrada: posicoes (array de índices posicionais dos dias de evento), gap (horizonte em dias).
    Fase 1: amostra vazia → zero episódios.
    Fase 2: ordenar e percorrer; cada salto maior que `gap` abre um novo episódio.
    Saída: int com o número de episódios independentes.
    """
    # Fase 1: sem eventos, sem episódios.
    p = np.sort(np.asarray(posicoes))
    if p.size == 0:
        return 0
    # Fase 2: começa com 1 episódio e conta os saltos grandes.
    return 1 + int((np.diff(p) > gap).sum())


def ic_bootstrap_blocos(y, bloco, n_boot, semente, alpha=0.05):
    """
    Intervalo de confiança da MÉDIA por bootstrap de blocos (corrige retornos sobrepostos).

    Por que existe: os retornos futuros de dias vizinhos se sobrepõem (ret_90d de hoje e de amanhã
    compartilham 89 dias), então as observações não são independentes e o IC ingênuo fica otimista
    demais. Reamostrar BLOCOS contíguos do tamanho do horizonte preserva essa dependência local.

    Entrada: y (array dos retornos da faixa, em ordem temporal), bloco (tamanho ≈ horizonte),
    n_boot (reamostragens), semente (reprodutibilidade), alpha (0.05 → IC de 95%).
    Fase 1: amostra vazia → (NaN, NaN).
    Fase 2: DEGENERAÇÃO — sem espaço para pelo menos TRÊS blocos, cada reamostra é montada com um
            ou dois pedaços quase idênticos. Nesse regime a distribuição reamostrada é grosseira
            demais e chega a NÃO CONTER a própria média amostral (defeito observado em 22/08/2026,
            com blocos de 90 dias sobre amostras de ~110 dias: o intervalo saía inteiramente acima
            ou abaixo do ponto que deveria cercar). Um intervalo assim engana quem lê — parece
            precisão altíssima e significa o oposto: ausência de replicação independente.
            Devolve NaN explícito, que é a informação honesta.
    Fase 3: n_boot vezes, montar uma série do mesmo tamanho colando blocos de início aleatório e
            guardar a média de cada reamostra.
    Fase 4: percentis alpha/2 e 1-alpha/2 das médias reamostradas.
    Saída: tupla (limite inferior, limite superior), ou (NaN, NaN) se não há amostra ou replicação.
    """
    # Fase 1: sem dados, sem intervalo.
    y = np.asarray(y, dtype=float)
    y = y[~np.isnan(y)]
    if y.size == 0:
        return (float("nan"), float("nan"))
    # Gerador determinístico (mesma semente → mesmo IC).
    rng = np.random.default_rng(semente)
    n = y.size
    # Tamanho efetivo do bloco (nunca maior que a própria amostra).
    b = max(1, min(int(bloco), n))
    # Fase 2: exigir espaço para pelo menos TRÊS blocos na amostra. Abaixo disso o bootstrap não
    # tem variação independente suficiente e o intervalo deixa de ser confiável (pode até excluir
    # a média amostral). Sem intervalo é melhor que intervalo errado.
    if n < 3 * b:
        return (float("nan"), float("nan"))
    # Nº de blocos necessários para cobrir n observações.
    n_blocos = int(np.ceil(n / b))
    # Fase 3: acumular as médias das reamostras.
    medias = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        # Inícios aleatórios dos blocos (com reposição).
        inicios = rng.integers(0, n - b + 1, size=n_blocos)
        # Colar os blocos e truncar no tamanho original.
        amostra = np.concatenate([y[s:s + b] for s in inicios])[:n]
        # Média desta reamostra.
        medias[i] = amostra.mean()
    # Fase 4 e Saída: percentis das médias reamostradas.
    return (float(np.percentile(medias, 100 * alpha / 2)),
            float(np.percentile(medias, 100 * (1 - alpha / 2))))


def _estatisticas(y, bloco, n_boot, semente):
    """
    Bloco de estatísticas de uma fatia: n, média, mediana, taxa de acerto e IC (helper interno).

    Por que existe: as mesmas cinco medidas são pedidas para cada faixa, cada regime e cada nível de
    amplitude; centralizar evita repetir o cálculo (e evita divergir entre as tabelas).
    Entrada: y (array de retornos), bloco/n_boot/semente (parâmetros do IC).
    Saída: dict com n, media, mediana, pct_positivo, ic_lo, ic_hi.
    """
    # Limpar NaN antes de qualquer medida.
    y = np.asarray(y, dtype=float)
    y = y[~np.isnan(y)]
    # Fatia vazia: devolver zeros/NaN sem quebrar o relatório.
    if y.size == 0:
        return {"n": 0, "media": float("nan"), "mediana": float("nan"),
                "pct_positivo": float("nan"), "ic_lo": float("nan"), "ic_hi": float("nan")}
    # IC por blocos (corrige a sobreposição dos retornos).
    lo, hi = ic_bootstrap_blocos(y, bloco, n_boot, semente)
    # Saída: as cinco medidas + o tamanho da fatia.
    return {"n": int(y.size), "media": float(y.mean()), "mediana": float(np.median(y)),
            "pct_positivo": float((y > 0).mean()), "ic_lo": lo, "ic_hi": hi}


def divide_por_calendario(indice, data_inicio_teste, embargo):
    """
    Split treino/teste por DATA fixa, em vez de por fração — para comparar papéis entre si.

    Por que existe: o corte percentual (`temporal_split`) dá a cada papel uma janela de teste
    diferente, porque os históricos começam em anos diferentes. Ao comparar a DERIVA entre empresas,
    isso invalidaria a comparação: a deriva de uma cobriria 2021-2026 e a de outra 2022-2026,
    períodos com condições de mercado distintas. Fixar a data iguala a régua para todos.

    Entrada: indice (DatetimeIndex das linhas já limpas), data_inicio_teste (string ou Timestamp),
    embargo (dias descartados entre treino e teste, = horizonte).
    Fase 1: achar a primeira posição cuja data alcança o corte.
    Fase 2: teste = daí até o fim; treino = do início até `embargo` linhas antes do corte.
    Saída: tupla (train_idx, test_idx) de índices posicionais, sem sobreposição.
    """
    # Fase 1: quantas linhas ficam ANTES do corte — essa contagem é a posição onde o teste começa.
    inicio = int((indice < pd.Timestamp(data_inicio_teste)).sum())
    # Fase 2: treino termina `embargo` linhas antes, para o retorno futuro do treino não invadir o teste.
    fim_treino = max(0, inicio - embargo)
    # Saída: os dois conjuntos de posições.
    return np.arange(0, fim_treino), np.arange(inicio, len(indice))


def run_extremos(prices, windows, horizons, slope_lag, vol_lag, n_faixas,
                 test_frac, n_boot, semente, data_inicio_teste=None):
    """
    Orquestra o estudo completo: por horizonte, produz as tabelas de decis, regime, amplitude e assimetria.

    Por que existe: é o ponto de integração das cinco ideias aprovadas, mantendo a disciplina
    anti-vazamento do resto do projeto (cortes e regime definidos no TREINO, aplicados ao teste).
    Pura — sem rede nem disco — para rodar offline nos testes.

    Entrada: prices (OHLCV), windows (janelas do estudo), horizons, slope_lag, vol_lag (desvio
    móvel), n_faixas (10 = decis), test_frac, n_boot/semente (bootstrap).

    Fase 1: construir dist/slope da mma (build_features) e o z-score da dist (item 1.1).
    Fase 2: acrescentar os retornos futuros ret_{h}d.
    Fase 3: por horizonte h:
        3.1: limpar NaN, reindexar, e dividir treino/teste com embargo=h (mesmo split do pipeline).
        3.2: por janela, achar os cortes de faixa NO TREINO e aplicá-los a treino e teste (2.1);
             medir n/média/mediana/%positivo/IC de cada faixa nos dois conjuntos.
        3.3: assimetria — comparar a faixa 0 (extremo negativo) com a última (extremo positivo) (2.3).
        3.4: regime — dentro da faixa 0, separar por sinal do mma_slope: subindo (tendência de fundo
             de pé → ruído/oportunidade) vs. descendo (tendência virada → macro) (3.1).
        3.5: amplitude — por dia, contar em quantas janelas o z está na faixa 0 ao mesmo tempo, e
             medir o retorno futuro condicionado a essa contagem (3.4).
        3.6: episódios independentes da faixa 0 por janela (o "n" honesto).
        3.7: montar o df de INSPEÇÃO — as mesmas linhas que alimentaram as tabelas, com as datas
             preservadas, a faixa de cada dia por janela e a marca treino/embargo/teste.
    Saída: dict[h] → {"decis", "regime", "amplitude", "assimetria" (DataFrames), "episodios" (dict),
    "df" (DataFrame de inspeção, indexado por data)}.
    """
    # Fase 1: dist e slope da mma (build_features já é testado) + z-score da dist.
    df, _feats = build_features(prices.copy(), windows, [0.0], [1], slope_lag)
    df = add_dist_zscore(df, windows, vol_lag)
    # Fase 2: alvos de retorno futuro.
    df = add_forward_returns(df, horizons)

    # Colunas efetivamente usadas: z e slope de cada janela.
    cols_z = [f"mma_dist_z_w{w}" for w in windows]
    cols_s = [f"mma_slope_w{w}" for w in windows]

    # Dicionário de saída: um relatório por horizonte.
    reports = {}
    # Fase 3: cada horizonte, isoladamente.
    for h in horizons:
        # 3.1: limpar NaN (warm-up do desvio móvel + cauda sem retorno). O índice de DATAS é
        # preservado de propósito (todo acesso abaixo é posicional, via .iloc), para que o df de
        # inspeção devolvido no fim permita revisar dia a dia quais datas formaram cada episódio.
        d = df[cols_z + cols_s + [f"ret_{h}d"]].dropna().astype(float)
        # Split temporal com embargo = h. Por DATA quando comparamos papéis entre si (todos precisam
        # da mesma janela de calendário); por fração quando é um estudo de papel único.
        if data_inicio_teste is not None:
            tr, te = divide_por_calendario(d.index, data_inicio_teste, embargo=h)
        else:
            tr, te = temporal_split(len(d), embargo=h, test_frac=test_frac)
        # Alvo deste horizonte.
        y = d[f"ret_{h}d"]

        # Acumuladores das quatro tabelas.
        linhas_decis, linhas_regime, linhas_assim, episodios = [], [], [], {}
        # Marca, por janela, quais linhas estão na faixa extrema (para a amplitude adiante).
        extremos_por_janela = {}
        # Guarda a faixa de CADA dia por janela, para compor o df de inspeção no fim.
        faixas_por_janela = {}

        # 3.2: uma varredura por janela.
        for w in windows:
            z = d[f"mma_dist_z_w{w}"]
            # Cortes vindos SÓ do treino (item 1.2 embutido no 2.1).
            cortes = quantis_do_treino(z, tr, n_faixas)
            # Aplicar os mesmos cortes a treino e teste.
            faixa = atribui_faixa(z, cortes)
            # Guardar a máscara da faixa extrema (0) para a estrutura a termo.
            extremos_por_janela[w] = (faixa == 0).values
            # Guardar a faixa de cada dia (vai para o df de inspeção).
            faixas_por_janela[w] = faixa
            # Nº real de faixas ocupadas (pode ser < n_faixas se houve cortes duplicados).
            n_ocupadas = len(cortes) + 1
            # Estatísticas de cada faixa, em treino e em teste.
            for f in range(n_ocupadas):
                # Posições de treino e de teste que caem nesta faixa.
                pos_tr = tr[(faixa.iloc[tr] == f).values]
                pos_te = te[(faixa.iloc[te] == f).values]
                # Medidas dos dois conjuntos (o par treino×teste é o que revela overfit).
                est_tr = _estatisticas(y.iloc[pos_tr].values, h, n_boot, semente)
                est_te = _estatisticas(y.iloc[pos_te].values, h, n_boot, semente)
                # Bordas legíveis da faixa (−inf e +inf nas pontas).
                lo_z = -np.inf if f == 0 else cortes[f - 1]
                hi_z = np.inf if f == n_ocupadas - 1 else cortes[f]
                # Linha da tabela de decis.
                linhas_decis.append({
                    "window": w, "faixa": f, "z_de": lo_z, "z_ate": hi_z,
                    "n_train": est_tr["n"], "media_train": est_tr["media"],
                    "n_test": est_te["n"], "media_test": est_te["media"],
                    "mediana_test": est_te["mediana"], "pct_positivo_test": est_te["pct_positivo"],
                    "ic_lo_test": est_te["ic_lo"], "ic_hi_test": est_te["ic_hi"],
                    "episodios_test": conta_episodios(pos_te, h),
                })
            # 3.3: assimetria — faixa extrema negativa (0) vs. extrema positiva (última).
            f_alta = n_ocupadas - 1
            neg_te = y.iloc[te[(faixa.iloc[te] == 0).values]].values
            pos_te_alta = y.iloc[te[(faixa.iloc[te] == f_alta).values]].values
            est_neg, est_pos = _estatisticas(neg_te, h, n_boot, semente), _estatisticas(pos_te_alta, h, n_boot, semente)
            linhas_assim.append({
                "window": w, "n_extremo_neg": est_neg["n"], "media_extremo_neg": est_neg["media"],
                "n_extremo_pos": est_pos["n"], "media_extremo_pos": est_pos["media"],
                "diferenca_neg_menos_pos": est_neg["media"] - est_pos["media"],
            })
            # 3.4: regime — dentro da faixa extrema negativa, separar pelo sinal do slope da mma.
            slope = d[f"mma_slope_w{w}"]
            for rotulo, mascara in (("mma subindo", slope >= 0), ("mma descendo", slope < 0)):
                # Dias de teste que são extremos E estão no regime.
                pos = te[((faixa.iloc[te] == 0) & mascara.iloc[te]).values]
                est = _estatisticas(y.iloc[pos].values, h, n_boot, semente)
                linhas_regime.append({
                    "window": w, "regime": rotulo, **est,
                    "episodios": conta_episodios(pos, h),
                })
            # 3.6: episódios independentes da faixa extrema (o "n" honesto desta janela).
            episodios[w] = conta_episodios(te[(faixa.iloc[te] == 0).values], h)

        # 3.5: amplitude — em quantas janelas o dia está extremo ao mesmo tempo.
        amplitude = np.sum([extremos_por_janela[w] for w in windows], axis=0)
        linhas_ampl = []
        for k in range(len(windows) + 1):
            # Dias de teste com exatamente k janelas extremas simultâneas.
            pos = te[(amplitude[te] == k)]
            est = _estatisticas(y.iloc[pos].values, h, n_boot, semente)
            linhas_ampl.append({"janelas_extremas": k, **est, "episodios": conta_episodios(pos, h)})

        # 3.7: df de INSPEÇÃO — exatamente as linhas que alimentaram as tabelas acima, com as datas
        # preservadas. Traz o preço e a dist bruta (matéria-prima do z) além do que o estudo usou,
        # mais a faixa de cada dia e a marca do conjunto, para revisão dia a dia — é assim que se
        # enxerga QUAIS datas formaram cada episódio.
        insp = df.loc[d.index, ["Close"] + [f"mma_w{w}" for w in windows]
                      + [f"mma_dist_w{w}" for w in windows] + cols_z + cols_s
                      + [f"ret_{h}d"]].copy()
        # Faixa (decil) de cada dia, por janela.
        for w in windows:
            insp[f"faixa_w{w}"] = faixas_por_janela[w]
        # Quantas janelas estavam extremas naquele dia (a amplitude do item 3.4).
        insp["janelas_extremas"] = amplitude
        # Marca do conjunto: treino, embargo (descartado) ou teste — posicional, como o split.
        conjunto = np.full(len(d), "embargo", dtype=object)
        conjunto[tr] = "treino"
        conjunto[te] = "teste"
        insp["conjunto"] = conjunto

        # Agregar as quatro tabelas deste horizonte + o df de inspeção.
        reports[h] = {
            "decis": pd.DataFrame(linhas_decis),
            "regime": pd.DataFrame(linhas_regime),
            "amplitude": pd.DataFrame(linhas_ampl),
            "assimetria": pd.DataFrame(linhas_assim),
            "episodios": episodios,
            "df": insp,
        }
    # Saída: dicionário por horizonte.
    return reports


def tabela_comparativa(reports_por_ticker):
    """
    Põe vários tickers lado a lado — uma linha por (ticker, horizonte, janela) — para replicação transversal.

    Por que existe: rodar o mesmo estudo em papéis do MESMO SEGMENTO é o teste mais forte disponível
    contra o acaso. Se o gradiente dos decis aparece nos três, é estrutura setorial; se aparece em um
    só, foi sorte daquele papel. Esta função é o resumo que torna a comparação legível de uma vez.

    Entrada: reports_por_ticker (dict ticker → saída de run_extremos).
    Fase 1: percorrer ticker → horizonte → janela.
    Fase 2: para cada combinação, extrair o decil extremo (faixa 0) e calcular a TAXA-BASE do
            próprio papel (média de teste ponderada por todas as faixas daquela janela) — sem essa
            base, um papel que só subiu pareceria ter sinal.
    Fase 3: montar a linha com excesso sobre a base, episódios, IC e se ele exclui o zero.
    Saída: DataFrame ordenado por horizonte, janela e ticker.
    """
    # Acumulador das linhas do comparativo.
    linhas = []
    # Fase 1: varrer tickers e horizontes.
    for ticker, rep in reports_por_ticker.items():
        for h, r in rep.items():
            d = r["decis"]
            # Índice da assimetria por janela, para anexar na mesma linha.
            assim = r["assimetria"].set_index("window")["diferenca_neg_menos_pos"].to_dict()
            for w in sorted(d["window"].unique()):
                # Todas as faixas desta janela (para a base) e o decil extremo (faixa 0).
                s = d[d["window"] == w]
                extremo = s[s["faixa"] == 0].iloc[0]
                # Fase 2: taxa-base = média de teste ponderada pelo nº de dias de cada faixa.
                n_tot = s["n_test"].sum()
                base = float((s["media_test"] * s["n_test"]).sum() / n_tot) if n_tot else float("nan")
                # IC exclui o zero? (NaN = degenerado, tratado como "não conclusivo").
                lo, hi = float(extremo["ic_lo_test"]), float(extremo["ic_hi_test"])
                exclui = bool(lo > 0 or hi < 0) if not (np.isnan(lo) or np.isnan(hi)) else False
                # Fase 3: linha do comparativo.
                linhas.append({
                    "ticker": ticker, "horizonte": h, "window": int(w),
                    "media_extremo_test": float(extremo["media_test"]), "base_test": base,
                    "excesso": float(extremo["media_test"]) - base,
                    "n_dias": int(extremo["n_test"]), "episodios": int(extremo["episodios_test"]),
                    "ic_lo": lo, "ic_hi": hi, "ic_exclui_zero": exclui,
                    "assimetria": float(assim.get(w, float("nan"))),
                })
    # Saída: ordenada para leitura (horizonte → janela → ticker).
    return pd.DataFrame(linhas).sort_values(["horizonte", "window", "ticker"]).reset_index(drop=True)


def teste_ordenacao(tab, ordenacoes):
    """
    Testa se uma ordenação PREVISTA de empresas acerta a ordem da DERIVA realizada.

    Por que existe: é a verificação do pré-registro de 22/08/2026. A hipótese do usuário é que
    qualidade de gestão e alavancagem determinam a deriva (quanto o papel rende sem sinal nenhum),
    e não a força da reversão à média. Comparar a ordenação escrita ANTES contra a deriva medida
    DEPOIS é o que separa previsão de racionalização.

    Entrada: tab (saída de `tabela_comparativa`, que traz `base_test` = a deriva de cada papel) e
    ordenacoes (dict nome → lista de tickers, do melhor para o pior, conforme previsto).
    Fase 1: por horizonte, calcular a deriva média de cada papel (média entre as janelas — a deriva
            não depende da janela da média móvel, então a média entre elas só reduz ruído).
    Fase 2: converter a ordenação prevista em postos (1 = melhor) e a deriva realizada em postos.
    Fase 3: correlação de postos de Spearman entre as duas, com p-valor.
    Saída: DataFrame com uma linha por (ordenação, horizonte): rho, p_valor, n_tickers e a ordem
    realizada, para inspeção.
    """
    # scipy vem junto com statsmodels; import local para não pesar o módulo inteiro.
    from scipy.stats import spearmanr
    # Acumulador das linhas do resultado.
    linhas = []
    # Fase 1: varrer cada horizonte presente na tabela.
    for h in sorted(tab["horizonte"].unique()):
        # Deriva média de cada papel neste horizonte (média entre as janelas).
        deriva = tab[tab["horizonte"] == h].groupby("ticker")["base_test"].mean()
        # Fase 2 e 3: comparar cada ordenação prevista contra a deriva realizada.
        for nome, ordem in ordenacoes.items():
            # Só os papéis presentes nos dois lados (defensivo contra ticker faltando).
            presentes = [t for t in ordem if t in deriva.index]
            # Posto previsto: 1 para o primeiro da lista (melhor).
            posto_previsto = [ordem.index(t) + 1 for t in presentes]
            # Deriva realizada dos mesmos papéis, na mesma ordem.
            deriva_real = [deriva[t] for t in presentes]
            # Spearman: como a deriva ALTA deve corresponder ao posto BAIXO (1 = melhor), a
            # correlação esperada é NEGATIVA; invertemos o sinal para que +1 signifique "acertou".
            rho, p = spearmanr(posto_previsto, deriva_real)
            linhas.append({
                "ordenacao": nome, "horizonte": int(h), "rho": -float(rho), "p_valor": float(p),
                "n_tickers": len(presentes),
                "ordem_realizada": ", ".join(deriva.sort_values(ascending=False).index.tolist()),
            })
    # Saída: uma linha por (ordenação, horizonte).
    return pd.DataFrame(linhas)


# Legenda das colunas das abas (convenção do projeto: documentar toda coluna de saída).
EXTREMOS_DICIONARIO = [
    ("window", "Janela da mma (o afastamento é medido em relação a esta média)."),
    ("faixa", "Índice do decil do z-score da distância. 0 = mais NEGATIVA (preço muito abaixo da "
              "média) … última = mais positiva. Cortes = quantis do TREINO."),
    ("z_de / z_ate", "Bordas da faixa em desvios-padrão da própria distância (z = dist / desvio "
                     "móvel de 252 dias). É a definição de 'afastar demais'."),
    ("n_train / n_test", "Nº de DIAS na faixa em cada conjunto. Atenção: dias não são independentes."),
    ("media_train / media_test", "Retorno futuro MÉDIO após os dias daquela faixa. O par treino×teste "
                                 "é o que revela overfit: taco de hóquei só no treino = ilusão."),
    ("mediana_test", "Mediana do retorno futuro no teste (robusta a outliers, ao contrário da média)."),
    ("pct_positivo_test", "Fração dos dias da faixa cujo retorno futuro foi positivo (taxa de acerto)."),
    ("ic_lo_test / ic_hi_test", "IC 95% da média por BOOTSTRAP DE BLOCOS (blocos = horizonte), que "
                                "corrige a sobreposição dos retornos futuros. Se o IC cruza o zero, "
                                "não há efeito distinguível de acaso. VAZIO/NaN = degenerado: a "
                                "fatia cabe num único bloco, ou seja, ZERO replicação independente "
                                "— ausência de intervalo, não intervalo apertado."),
    ("episodios / episodios_test", "Nº de EPISÓDIOS independentes (dias contíguos a menos de h de "
                                   "distância contam como um só). É o 'n' HONESTO: 4 ou 5 episódios "
                                   "tornam o resultado ilustrativo, não conclusivo."),
    ("regime", "Dentro da faixa extrema negativa: 'mma subindo' (slope>=0, tendência de fundo de pé "
               "→ hipótese de ruído/oportunidade) vs 'mma descendo' (slope<0 → hipótese de macro)."),
    ("janelas_extremas", "Quantas janelas estão extremas NO MESMO DIA (estrutura a termo). 1 = só "
                         "uma média acusou; todas = afastamento generalizado."),
    ("diferenca_neg_menos_pos", "Assimetria: retorno médio após extremo NEGATIVO menos o retorno "
                                "médio após extremo POSITIVO. A tese prevê diferença > 0."),
    ("— df de inspeção —", "As colunas abaixo estão em extremos_features_{TICKER}.xlsx, uma aba por "
                           "horizonte: são as linhas EXATAS que alimentaram as tabelas acima."),
    ("mma_dist_w{w}", "Distância bruta do fechamento à média: Close/mma − 1. Matéria-prima do z."),
    ("mma_dist_z_w{w}", "A distância em desvios-padrão dela mesma (dist ÷ desvio móvel de 252d). "
                        "É por esta coluna que os decis são cortados."),
    ("mma_slope_w{w}", "Inclinação da própria média (mma/mma.shift(lag) − 1). Sinal >= 0 = tendência "
                       "de fundo de pé; < 0 = tendência virada. Base do corte de regime."),
    ("faixa_w{w}", "Decil daquele DIA naquela janela. Filtre por faixa_w200 == 0 para listar os dias "
                   "extremos negativos e suas datas."),
    ("conjunto", "treino / embargo / teste. O embargo são as h linhas descartadas entre treino e "
                 "teste (o ret_{h}d do fim do treino invadiria o teste)."),
]


def _estuda_um_ticker(ticker, out):
    """
    Roda o estudo completo de UM ticker: baixa, calcula, imprime, grava xlsx + PNGs + df de inspeção.

    Por que existe (separado de `main`): a replicação transversal roda o MESMO estudo em vários
    papéis do mesmo segmento. Isolar o trabalho de um ticker evita duplicar o bloco de I/O por
    papel e garante que os três recebam tratamento idêntico — se o procedimento diferisse entre
    eles, a comparação não valeria nada.

    Entrada: ticker (código B3 sem sufixo), out (diretório de saída).
    Fase 1: baixar o histórico completo (EXTREMOS_PERIOD).
    Fase 2: rodar `run_extremos` com os parâmetros de config.
    Fase 3: imprimir o essencial e gravar as abas + gráficos por horizonte.
    Fase 4: gravar o df de inspeção (uma aba por horizonte).
    Saída: o dict de relatórios de `run_extremos` (para compor o comparativo entre tickers).
    """
    # Fase 1: EXTREMOS_PERIOD ("max"), e não PERIOD ("10y"): eventos extremos são raros, então este
    # estudo precisa de todo o histórico disponível para acumular episódios independentes.
    prices = load_prices(f"{ticker}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD)
    print(f"\n{'='*78}\nAFASTAMENTO EXTREMO DA mma — {ticker} "
          f"(janelas {config.EXTREMOS_WINDOWS}, z sobre desvio móvel de {config.EXTREMOS_VOL_LAG}d)")
    print(f"histórico: {len(prices)} pregões, de {prices.index.min().date()} a {prices.index.max().date()}")
    # Fase 2: rodar o estudo com os parâmetros de config.
    rep = run_extremos(prices, config.EXTREMOS_WINDOWS, config.HORIZONS, config.SLOPE_LAG,
                       config.EXTREMOS_VOL_LAG, config.EXTREMOS_N_FAIXAS, config.TEST_FRAC,
                       config.EXTREMOS_N_BOOT, config.EXTREMOS_SEMENTE,
                       config.EXTREMOS_INICIO_TESTE)

    # Fase 3: gravar tudo.
    with pd.ExcelWriter(out / f"extremos_{ticker}.xlsx", engine="openpyxl") as writer:
        for h in config.HORIZONS:
            r = rep[h]
            print(f"\n[h={h}d] ---------------------------------------------")
            # Faixa extrema negativa de cada janela: o número que testa a tese.
            for _, linha in r["decis"][r["decis"]["faixa"] == 0].iterrows():
                w = int(linha["window"])
                print(f"  w={w:>3}  extremo neg (decil 0): treino {linha['media_train']:+.4f} | "
                      f"teste {linha['media_test']:+.4f} "
                      f"[IC95 {linha['ic_lo_test']:+.4f}, {linha['ic_hi_test']:+.4f}] "
                      f"n={int(linha['n_test'])} dias, {int(linha['episodios_test'])} episódios")
            # Regime: o separador macro vs. ruído.
            for _, linha in r["regime"].iterrows():
                print(f"    w={int(linha['window']):>3} {linha['regime']:<13} "
                      f"média={linha['media']:+.4f} n={int(linha['n'])} "
                      f"({int(linha['episodios'])} episódios)")
            # Gravar as quatro abas deste horizonte.
            r["decis"].to_excel(writer, sheet_name=f"decis_{h}d", index=False)
            r["regime"].to_excel(writer, sheet_name=f"regime_{h}d", index=False)
            r["amplitude"].to_excel(writer, sheet_name=f"amplitude_{h}d", index=False)
            r["assimetria"].to_excel(writer, sheet_name=f"assimetria_{h}d", index=False)

            # Gráfico: retorno médio futuro × decil, uma linha por janela, treino vs teste.
            fig, axes = plt.subplots(1, len(config.EXTREMOS_WINDOWS),
                                     figsize=(4.2 * len(config.EXTREMOS_WINDOWS), 4), sharey=True)
            # Garantir iterabilidade mesmo com uma única janela.
            axes = np.atleast_1d(axes)
            for ax, w in zip(axes, config.EXTREMOS_WINDOWS):
                sub = r["decis"][r["decis"]["window"] == w]
                ax.plot(sub["faixa"], sub["media_train"], marker="o", label="treino", linewidth=1.3)
                ax.plot(sub["faixa"], sub["media_test"], marker="s", label="teste", linewidth=1.3)
                ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
                ax.set_title(f"w={w}"); ax.set_xlabel("decil do z da dist (0 = mais negativo)")
            axes[0].set_ylabel(f"retorno médio futuro ({h}d)")
            axes[0].legend()
            fig.suptitle(f"{ticker} — retorno futuro por faixa de afastamento (h={h}d)")
            png = out / f"extremos_{ticker}_{h}d.png"
            fig.savefig(png, dpi=120, bbox_inches="tight"); plt.close(fig)
        # Legenda das colunas (convenção do projeto).
        pd.DataFrame(EXTREMOS_DICIONARIO, columns=["coluna", "descrição"]).to_excel(
            writer, sheet_name="dicionário", index=False)
    # Fase 4: gravar o df de inspeção (uma aba por horizonte), com o índice de datas.
    df_path = out / f"extremos_features_{ticker}.xlsx"
    with pd.ExcelWriter(df_path, engine="openpyxl") as writer:
        for h in config.HORIZONS:
            # Uma aba por horizonte: o recorte de linhas muda (a cauda sem retorno futuro cresce com h).
            rep[h]["df"].to_excel(writer, sheet_name=f"h{h}d")
    # Confirmar onde ficaram os artefatos deste ticker.
    print(f"  → extremos_{ticker}.xlsx, extremos_features_{ticker}.xlsx e 3 PNGs em {out}")
    # Saída: os relatórios, para compor o comparativo entre tickers.
    return rep


def main() -> None:
    """
    I/O do estudo: roda o MESMO estudo nos tickers de config e grava o comparativo transversal.

    Por que existe: `run_extremos` é pura; este shell isola o download (yfinance) e a escrita em
    disco. Roda os três papéis de `EXTREMOS_TICKERS` (siderúrgicas: GGBR4, USIM5, CSNA3) — mesmo
    segmento de propósito, porque a replicação entre papéis é o teste mais forte contra o acaso:
    se o gradiente dos decis aparece nos três, é estrutura setorial; se em um só, foi sorte.

    Fase 1: garantir o diretório de saída.
    Fase 2: rodar o estudo completo de cada ticker (`_estuda_um_ticker`), guardando os relatórios.
    Fase 3: montar e gravar a tabela comparativa; imprimir o placar de replicação.
    """
    # Fase 1: diretório de saída.
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    # Fase 2: um estudo independente por ticker (sem pooling — cada papel tem seus próprios cortes).
    reports = {t: _estuda_um_ticker(t, out) for t in config.EXTREMOS_TICKERS}

    # Fase 3: comparativo transversal.
    tab = tabela_comparativa(reports)
    comp_path = out / "extremos_comparacao.xlsx"
    with pd.ExcelWriter(comp_path, engine="openpyxl") as writer:
        tab.to_excel(writer, sheet_name="comparacao", index=False)
        pd.DataFrame(EXTREMOS_DICIONARIO, columns=["coluna", "descrição"]).to_excel(
            writer, sheet_name="dicionário", index=False)

    # Placar do efeito de reversão (excesso sobre a deriva do próprio papel).
    n_tk = len(config.EXTREMOS_TICKERS)
    print(f"\n{'='*78}\nEFEITO DE REVERSÃO — quantos papéis rendem acima da própria deriva")
    for h in config.HORIZONS:
        s = tab[tab["horizonte"] == h]
        print(f"  horizonte {h:>2} dias: {int((s['excesso'] > 0).sum())}/{len(s)} combinações com "
              f"excesso positivo | excesso médio = {s['excesso'].mean():+.4f}")

    # Placar POR GRUPO setorial: o teste de 22/08/2026 é se o efeito acompanha a volatilidade do setor.
    if getattr(config, "EXTREMOS_GRUPOS", None):
        print(f"\n{'='*78}\nEFEITO POR GRUPO SETORIAL (excesso sobre a deriva do próprio papel)")
        for grupo, membros in config.EXTREMOS_GRUPOS.items():
            s = tab[tab["ticker"].isin(membros)]
            print(f"\n  {grupo.upper()} ({', '.join(membros)}):")
            for h in config.HORIZONS:
                sh = s[s["horizonte"] == h]
                print(f"    horizonte {h:>2} dias: excesso médio = {sh['excesso'].mean():+.4f}  "
                      f"| {int((sh['excesso'] > 0).sum())}/{len(sh)} positivos")
            por_papel = s.groupby("ticker")["excesso"].mean().sort_values(ascending=False)
            print("    por papel: " + "  ".join(f"{t}={v:+.4f}" for t, v in por_papel.items()))

    # O TESTE DO PRÉ-REGISTRO das ordenações — só faz sentido se os tickers da rodada forem
    # exatamente os oito daquele pré-registro; com outro conjunto, a comparação não se aplica.
    if set(config.EXTREMOS_ORDENACAO_A) != set(config.EXTREMOS_TICKERS):
        print(f"\nTeste de ordenação não se aplica a esta rodada (tickers diferentes dos "
              f"pré-registrados). Comparativo salvo em {comp_path}")
        return
    ordem = teste_ordenacao(tab, {"A (fim de 2020)": config.EXTREMOS_ORDENACAO_A,
                                  "B (hoje)": config.EXTREMOS_ORDENACAO_B})
    print(f"\n{'='*78}\nTESTE DO PRÉ-REGISTRO — a ordenação prevista acerta a ordem da deriva?")
    print("  (correlação de postos de Spearman; +1 = acertou a ordem, 0 = nada, −1 = inverteu)")
    for h in config.HORIZONS:
        print(f"\n  horizonte {h} dias:")
        for _, r in ordem[ordem["horizonte"] == h].iterrows():
            print(f"    ordenação {r['ordenacao']:<16} correlação de postos = {r['rho']:+.3f}  "
                  f"p-valor = {r['p_valor']:.4f}")
        realizada = ordem[ordem["horizonte"] == h].iloc[0]["ordem_realizada"]
        print(f"    deriva realizada, do melhor ao pior: {realizada}")
    # Deriva de cada papel, que é a matéria-prima do teste acima.
    print("\n  deriva medida por papel (retorno médio sem sinal nenhum):")
    for h in config.HORIZONS:
        d = tab[tab["horizonte"] == h].groupby("ticker")["base_test"].mean().sort_values(ascending=False)
        print(f"    {h:>2} dias: " + "  ".join(f"{t}={v:+.3f}" for t, v in d.items()))
    # Gravar o teste do pré-registro junto do comparativo.
    with pd.ExcelWriter(comp_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        ordem.to_excel(writer, sheet_name="teste_ordenacao", index=False)
    # Critério de decisão, fixado no pré-registro (repetido aqui para não ser esquecido na leitura).
    print("\nCritério fixado ANTES de rodar (planning/PLAN.md): A prevê tão bem quanto B = poder "
          "preditivo real; só B prevê = contaminação; nenhuma prevê = hipótese refutada.")
    print("Ressalva também fixada antes: os papéis não são independentes (mesmo mercado, mesmo ciclo "
          "de commodities), então o p-valor é otimista — correlação abaixo de ~0,7 não é evidência forte.")
    print(f"Comparativo salvo em {comp_path}")


if __name__ == "__main__":
    # Executar o estudo (download + relatório) quando chamado como script.
    main()
