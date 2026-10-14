"""
Teste de permutação sobre o candidato do Achado P — item 5.1 do icebox, prioridade alta.

Por que este módulo existe: o candidato que sobrou (decil extremo, janela 37, horizonte de 90
pregões, 18 de 20 episódios positivos) veio de uma busca em 1.386 combinações. Todo intervalo de
confiança que reportamos supõe uma medição única, e essa não foi. A pergunta que falta é direta:
**com que frequência um resultado assim aparece quando não existe relação nenhuma?**

**Como a hipótese nula é construída — e por que não é embaralhamento.** Embaralhar os retornos dia a
dia destruiria a autocorrelação: retornos de 90 pregões de dias vizinhos compartilham 89 dias, e uma
série embaralhada não se parece com nenhum mercado. O teste ficaria fácil demais de passar, e a
significância seria um artefato. Em vez disso, **rotaciona-se** a série de retornos por um
deslocamento circular aleatório. Isso preserva tudo — a distribuição dos retornos, a dependência
entre dias vizinhos, os agrupamentos de crise — e destrói exatamente uma coisa: o **alinhamento**
entre estar no decil extremo e o que veio depois. É a hipótese nula certa para a afirmação testada.

Detalhe que torna o teste barato: os cortes de decil dependem só do escore padronizado, nunca do
retorno. Sob rotação, portanto, **os episódios são sempre os mesmos** — mesma quantidade, mesma
duração, mesmas datas. Só muda o retorno que cai em cima deles. Os grupos são calculados uma vez e
reaproveitados em todas as permutações.

**Dois testes, e o segundo é o que vale.** O marginal mede o candidato como se ele tivesse sido
fixado de antemão. O corrigido pela busca refaz a busca inteira dentro de cada permutação e compara
o **máximo da grade** com o máximo observado — porque foi assim que o candidato apareceu. O valor-p
corrigido é sempre maior, e é o honesto.
"""

import numpy as np                                          # rotação e estatísticas
import pandas as pd                                         # séries e índices
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.qualidade_dados import (apara_inicio,
                                        avalia_qualidade_por_divisao)  # peneira
from robusta_ml.target import add_forward_returns           # alvos ret_{h}d
from robusta_ml.features_mma import build_features          # distância até a média
from robusta_ml.extremos import (add_dist_zscore, quantis_do_treino,
                                 atribui_faixa)             # primitivas já testadas
from robusta_ml.sweep_decis import (divide_por_janela_calendario, agrupa_episodios,
                                    _limite_inferior_proporcao)


def rotaciona(y, k):
    """
    Deslocamento circular da série de retornos — a permutação que preserva o mercado.

    Por que existe: é a operação que define a hipótese nula deste módulo. Embaralhar dia a dia
    destruiria a dependência entre dias vizinhos, que nos retornos sobrepostos é enorme, e produziria
    uma série que não se parece com mercado nenhum — o teste passaria fácil demais. A rotação move a
    série inteira de bloco, preservando distribuição e autocorrelação, e quebra só o alinhamento
    entre o dia de evento e o retorno que veio depois dele.

    Entrada: y (array de retornos, em ordem temporal), k (deslocamento em posições).
    Fase 1: colar a cauda a partir de k com a cabeça até k.
    Saída: array do mesmo tamanho, com os mesmos valores em ordem girada.
    """
    # Fase 1: a emenda circular — o único ponto onde a dependência local é quebrada.
    return np.concatenate([y[k:], y[:k]])


def protecao_dos_grupos(grupos, y):
    """
    A estatística do teste: fração de episódios cujo retorno médio saiu positivo.

    Por que existe: é exatamente a medida do Achado O, isolada para poder ser recalculada milhares
    de vezes sobre séries rotacionadas. Medir por episódio, e não por dia, é o que impede que trinta
    dias da mesma crise contem como trinta provas.

    Entrada: grupos (lista de arrays de posições, um por episódio), y (array de retornos).
    Fase 1: sem episódios não há proporção.
    Fase 2: a média de cada episódio, e a fração das que são positivas.
    Saída: float em [0, 1], ou NaN.
    """
    # Fase 1: amostra vazia.
    if not len(grupos):
        return float("nan")
    # Fase 2: um voto por episódio.
    return sum(1 for g in grupos if float(y[g].mean()) > 0.0) / len(grupos)


def _deslocamentos(n, n_perm, semente, deslocamento_minimo):
    """
    Sorteia os deslocamentos da rotação, evitando os que quase não mexem na série (helper interno).

    Por que existe: um deslocamento de 3 posições numa série de retornos de 90 pregões deixa o
    alinhamento praticamente intacto, e essa permutação entraria no nulo como se fosse independente
    — enviesando o teste a favor da hipótese. Exclui-se uma faixa nas duas pontas do círculo.

    Entrada: n (tamanho da série), n_perm, semente, deslocamento_minimo.
    Saída: array de inteiros com os deslocamentos sorteados.
    """
    # Gerador determinístico: mesma semente, mesmo nulo.
    rng = np.random.default_rng(semente)
    # A faixa útil exclui as duas pontas, onde a rotação quase não desloca nada.
    return rng.integers(deslocamento_minimo, n - deslocamento_minimo, size=n_perm)


def teste_permutacao(grupos, y, n_perm, semente, deslocamento_minimo):
    """
    Teste MARGINAL: o candidato medido como se tivesse sido fixado de antemão.

    Por que existe: responde "se não houvesse relação nenhuma entre estar no decil extremo e o que
    vem depois, com que frequência eu veria uma proteção tão alta quanto a observada?". Vale como
    piso — ele ignora que o candidato veio de uma busca, e por isso o valor-p que devolve é
    otimista. O número honesto é o de `teste_permutacao_busca`.

    Entrada: grupos (episódios do setup), y (array de retornos alinhado às posições dos grupos),
    n_perm, semente, deslocamento_minimo.
    Fase 1: a estatística observada, com os retornos no lugar certo.
    Fase 2: a mesma estatística em cada rotação — a distribuição sob a hipótese nula.
    Fase 3: o valor-p conservador, com o +1 no numerador e no denominador: uma amostra finita nunca
            autoriza dizer "zero", e essa correção impede que o teste afirme impossibilidade.
    Saída: tupla (observado, distribuição nula como array, valor-p).
    """
    # Fase 1: a medida real.
    obs = protecao_dos_grupos(grupos, y)
    # Fase 2: a mesma medida sob cada rotação.
    nulo = np.array([protecao_dos_grupos(grupos, rotaciona(y, int(k)))
                     for k in _deslocamentos(len(y), n_perm, semente, deslocamento_minimo)])
    # Fase 3: valor-p conservador.
    p = (1 + int((nulo >= obs).sum())) / (1 + len(nulo))
    return obs, nulo, p


def teste_permutacao_busca(mapa_grupos, y, n_perm, semente, deslocamento_minimo):
    """
    Teste CORRIGIDO PELA BUSCA: compara o máximo da grade com o máximo que a grade dá no nulo.

    Por que existe: o candidato não foi escolhido de antemão — ele é o melhor de 1.386 combinações,
    e o melhor de 1.386 medidas ruidosas é alto por construção. O teste marginal ignora isso e
    entrega um valor-p otimista. Aqui a busca inteira é refeita DENTRO de cada permutação: rotaciona
    uma vez, recalcula a proteção de todas as combinações, guarda a maior. A distribuição nula passa
    a ser a do máximo, que é a coisa com que o resultado observado deve ser comparado.

    Entrada: mapa_grupos (dicionário (janela, horizonte) → lista de episódios), y (array de retornos),
    n_perm, semente, deslocamento_minimo.
    Fase 1: o máximo observado sobre a grade.
    Fase 2: por rotação, o máximo da grade inteira sob aquela rotação.
    Fase 3: o valor-p conservador do máximo.
    Saída: tupla (observado, distribuição nula como array, valor-p).
    """
    # As listas de episódios, na ordem em que serão percorridas.
    todos = list(mapa_grupos.values())
    # Fase 1: o melhor que a grade entrega com os retornos no lugar certo.
    obs = max(protecao_dos_grupos(g, y) for g in todos if len(g))
    # Fase 2: uma rotação por permutação, e o máximo da grade inteira dentro dela.
    nulo = []
    for k in _deslocamentos(len(y), n_perm, semente, deslocamento_minimo):
        yr = rotaciona(y, int(k))
        nulo.append(max(protecao_dos_grupos(g, yr) for g in todos if len(g)))
    nulo = np.array(nulo)
    # Fase 3: valor-p conservador do máximo.
    p = (1 + int((nulo >= obs).sum())) / (1 + len(nulo))
    return obs, nulo, p



def teste_permutacao_busca_global(mapa, ys, n_perm, semente, deslocamento_minimo,
                                  bruto=False):
    """
    Teste corrigido pela busca INTEIRA: o máximo sobre as 1.386 combinações, janelas e horizontes.

    Por que existe: `teste_permutacao_busca` corrige pelo tamanho da busca dentro de um horizonte.
    Mas o candidato foi escolhido comparando também entre horizontes, e ignorar isso subestimaria a
    correção. Aqui um único deslocamento é sorteado por permutação e aplicado à série de **todos**
    os horizontes ao mesmo tempo — é a permutação que corresponde à busca realmente feita.

    **A estatística tem de ser o limite inferior, não a proteção crua.** Medido pela proteção crua o
    teste sai inútil: entre 1.386 combinações sempre existe alguma com dois episódios que acerta os
    dois, então o máximo é 100% tanto no observado quanto em quase toda permutação, e o valor-p
    reflete a saturação e não a evidência. O limite inferior exato da proporção penaliza a amostra
    pequena por construção — dois acertos em dois valem 0,16 — e é o resumo certo de "a melhor
    evidência que a busca conseguiu encontrar".

    Entrada: mapa ({(janela, horizonte): grupos}), ys ({horizonte: array de retornos}), n_perm,
    semente, deslocamento_minimo, bruto (True mede pela proteção crua em vez do limite inferior;
    existe só para demonstrar a saturação descrita acima).
    Fase 1: por combinação, uma tabela do limite inferior para cada número possível de acertos. O
            número de episódios é fixo sob rotação, então essa tabela é calculada uma vez e
            consultada milhares de vezes, em vez de recalcular a função beta a cada permutação.
    Fase 2: o máximo observado sobre a grade inteira.
    Fase 3: por permutação, um deslocamento, todas as séries giradas por ele, e o máximo global.
    Fase 4: o valor-p conservador do máximo.
    Saída: tupla (observado, distribuição nula como array, valor-p).
    """
    # Fase 1: por horizonte, a lista de combinações com a sua tabela de limites inferiores.
    por_h = {}
    for (w, h), grupos in mapa.items():
        # Combinações sem episódio nenhum não entram na disputa do máximo.
        if not len(grupos):
            continue
        n = len(grupos)
        # A tabela: limite inferior para cada número possível de acertos, de 0 a n. O número de
        # episódios não muda sob rotação, então isto é calculado uma vez por combinação.
        tabela = (np.arange(n + 1) / n if bruto
                  else np.array([_limite_inferior_proporcao(k, n) for k in range(n + 1)]))
        por_h.setdefault(h, []).append((grupos, tabela))

    def _melhor(series):
        """O máximo da grade inteira sob um conjunto de séries (helper local da varredura)."""
        # Percorre cada combinação, conta os episódios positivos e consulta a tabela.
        return max(tab[sum(1 for g in grupos if float(series[h][g].mean()) > 0.0)]
                   for h, lista in por_h.items() for grupos, tab in lista)

    # Fase 2: o melhor que a grade entrega com os retornos no lugar certo.
    obs = _melhor(ys)
    # O deslocamento é sorteado sobre a MENOR série, para valer em todas sem estourar índice.
    menor = min(len(v) for v in ys.values())
    # Fase 3: uma rotação por permutação, aplicada a todos os horizontes de uma vez.
    nulo = np.array([_melhor({h: rotaciona(v, int(k)) for h, v in ys.items()})
                     for k in _deslocamentos(menor, n_perm, semente, deslocamento_minimo)])
    # Fase 4: valor-p conservador do máximo global.
    p = (1 + int((nulo >= obs).sum())) / (1 + len(nulo))
    return obs, nulo, p


def grupos_por_combinacao(prices, windows, horizons, slope_lag, vol_lag, n_faixas, divisoes,
                          janela_treino=None):
    """
    Constrói os EPISÓDIOS do decil extremo de cada combinação, uma vez só, para reuso nas rotações.

    Por que existe: o teste de permutação precisa dos grupos, e `sweep_gradiente_encadeado` devolve
    apenas as medidas. Recalcular a divisão dentro de cada permutação seria proibitivo — e é
    desnecessário, porque os cortes de decil dependem só do escore padronizado, nunca do retorno:
    sob rotação os episódios são sempre os mesmos. Aplica exatamente a mesma lógica de divisão da
    varredura encadeada, e um teste amarra as duas contagens.

    Cada horizonte tem o seu alvo, logo a sua própria série de retorno e o seu próprio índice depois
    da limpeza. Por isso a saída traz um dicionário de séries, uma por horizonte: a rotação é
    aplicada com o MESMO deslocamento em todas elas, o que mantém o máximo da grade comparável entre
    horizontes sem forçar todos a compartilhar um índice que não é o deles.

    Entrada: os mesmos parâmetros de `sweep_gradiente_encadeado`.
    Fase 1: features e alvos, uma vez.
    Fase 2: por combinação, percorrer as divisões com cortes próprios e acumular o decil extremo.
    Fase 3: agrupar em episódios sobre a união das divisões.
    Saída: tupla (mapa {(janela, horizonte): grupos}, {horizonte: y}, {horizonte: taxa-base},
    {(janela, horizonte): excesso}). O excesso vem junto porque o usuário filtra os candidatos por
    um piso econômico — proteção é o critério, mas um gatilho com excesso nulo não interessa.
    """
    # Fase 1: uma construção de features para todas as janelas.
    df, _feats = build_features(prices.copy(), list(windows), [0.0], [1], slope_lag)
    df = add_dist_zscore(df, list(windows), vol_lag)
    df = add_forward_returns(df, horizons)

    # Acumuladores: grupos, série e taxa-base por horizonte, e o excesso por combinação.
    mapa, ys, bases, excessos = {}, {}, {}, {}
    # Fase 2: cada combinação.
    for h in horizons:
        # O REFERENCIAL do horizonte: os pregões que têm retorno futuro conhecido. Cada janela tem
        # um aquecimento diferente e portanto um índice limpo diferente; as posições dos episódios
        # precisam valer num referencial único, senão não há como rotacionar uma série só para toda
        # a grade. Este é o menor referencial que contém as linhas válidas de qualquer janela.
        serie = df[f"ret_{h}d"].dropna()
        ys[int(h)] = serie.to_numpy()
        for w in windows:
            # Só as duas colunas necessárias, sem NaN.
            d = df[[f"mma_dist_z_w{w}", f"ret_{h}d"]].dropna().astype(float)
            if len(d) < 3 * n_faixas:
                mapa[(int(w), int(h))] = []; excessos[(int(w), int(h))] = float("nan")
                continue
            z, y = d[f"mma_dist_z_w{w}"], d[f"ret_{h}d"]
            # As posições extremas de cada divisão, acumuladas.
            ext_todas, te_todas = [], []
            for inicio, fim in divisoes:
                tr, te = divide_por_janela_calendario(d.index, inicio, fim, embargo=h,
                                                      janela_treino=janela_treino)
                # Divisão sem treino ou sem teste utilizável é pulada.
                if len(tr) < 3 * n_faixas or len(te) == 0:
                    continue
                # Cortes desta divisão, vindos só do treino dela.
                faixa = atribui_faixa(z, quantis_do_treino(z, tr, n_faixas))
                # As posições saem do índice DESTA combinação e são traduzidas para o referencial
                # do horizonte, pelas datas — é a tradução que torna a rotação única possível.
                ext = te[(faixa.iloc[te] == 0).values]
                ext_todas.append(np.searchsorted(serie.index, d.index[ext]))
                te_todas.append(np.searchsorted(serie.index, d.index[te]))
            # Sem divisão utilizável, combinação vazia.
            if not ext_todas:
                mapa[(int(w), int(h))] = []; excessos[(int(w), int(h))] = float("nan")
                continue
            # Fase 3: episódios sobre a união das divisões.
            ext = np.sort(np.concatenate(ext_todas))
            mapa[(int(w), int(h))] = agrupa_episodios(ext, h)
            # O excesso: retorno médio do decil extremo menos o de todo o teste, no referencial comum.
            te_uni = np.sort(np.concatenate(te_todas))
            vetor = serie.to_numpy()
            excessos[(int(w), int(h))] = (float(vetor[ext].mean()) - float(vetor[te_uni].mean())
                                          if len(ext) else float("nan"))
            # A taxa-base deste horizonte, medida no referencial comum.
            bases[int(h)] = float((serie.to_numpy()[np.sort(np.concatenate(te_todas))] > 0).mean())
    # Saída: o mapa, as séries que serão rotacionadas, as taxas-base e os excessos.
    return mapa, ys, bases, excessos


# Legenda das colunas da planilha (convenção do projeto: documentar toda coluna de saída).
PERMUTACAO_DICIONARIO = [
    ("teste", "marginal = o setup medido como se tivesse sido fixado de antemão. corrigido pela "
              "busca = o máximo das 1.386 combinações comparado com o máximo que a mesma busca "
              "produz sob a hipótese nula. O segundo é o honesto."),
    ("horizonte / janela", "O setup testado. -1 na linha corrigida, que não pertence a um setup "
                           "só: ela resume a grade inteira."),
    ("episodios", "Episódios independentes que sustentam o observado."),
    ("observado", "A proteção medida: fração de episódios cujo retorno médio saiu positivo."),
    ("nulo_medio / nulo_p95", "Média e percentil 95 da mesma medida sob rotação circular do "
                              "retorno. O percentil 95 é o limiar informal: observado abaixo dele "
                              "é indistinguível do acaso."),
    ("valor_p", "(1 + quantas permutações alcançaram o observado) / (1 + permutações). O +1 impede "
                "que uma amostra finita afirme impossibilidade."),
    ("n_permutacoes", "Quantas rotações compuseram a distribuição nula."),
]


def main() -> None:
    """
    Entrada e saída do teste: baixa o papel, monta os episódios, permuta e grava.

    Por que existe: as funções acima são puras (sem rede nem disco) para rodarem offline nos testes;
    este invólucro concentra o que toca o mundo externo.

    Fase 1: baixar o papel e montar os episódios de todas as combinações, uma vez só.
    Fase 2: reconstruir a escolha de cada horizonte com a MESMA regra do Achado O, reaproveitando
            `setup_mais_protegido` em vez de reimplementar o critério.
    Fase 3: teste marginal por horizonte — o setup medido como se tivesse sido fixado de antemão.
    Fase 4: teste corrigido pela busca inteira — o máximo da grade contra o máximo do nulo.
    Fase 5: gravar planilha e o histograma do nulo com o observado marcado.
    """
    import sys                                               # papel pela linha de comando
    from pathlib import Path                                 # caminho de saída
    import matplotlib                                        # backend sem display
    matplotlib.use("Agg")                                    # renderiza direto para arquivo
    import matplotlib.pyplot as plt                          # histograma do nulo
    from robusta_ml import config                            # fonte única dos parâmetros
    from robusta_ml.sweep_decis import setup_mais_protegido  # a regra de escolha, reaproveitada

    # Fase 1: diretório, download e montagem dos episódios.
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    # O papel vem da linha de comando quando informado; senão, o padrão da configuração.
    # Existe para replicar o estudo em outro papel sem editar o arquivo de configuracao,
    # que é a fonte de verdade e nao deve mudar a cada rodada exploratoria.
    ticker = sys.argv[1] if len(sys.argv) > 1 else config.SETUP_TICKER
    print(f"TESTE DE PERMUTAÇÃO — {ticker}")
    print("  hipótese nula: rotação circular do retorno — preserva distribuição e dependência,")
    print("  destrói só o alinhamento com o dia de evento")
    prices = load_prices(f"{ticker}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD)
    total = len(config.SWEEP_DECIS_WINDOWS) * len(config.SETUP_HORIZONS)
    # A cabeça anterior à listagem do papel, que o provedor preenche com valor constante, é
    # aparada antes de qualquer medida — ela reprovava papéis bons por um defeito que é do dado.
    n_bruto = len(prices)
    prices = apara_inicio(prices)
    if len(prices) < n_bruto:
        print(f"  aparados {n_bruto - len(prices)} pregões anteriores à listagem "
              f"(série começa em {prices.index[0].date()})")

    # Qualidade avaliada POR DIVISÃO, não sobre a série inteira: a peneira global esconde época
    # degradada, e descartar a época ruim preserva a história boa sem herdar a ruim.
    qualidade = avalia_qualidade_por_divisao(prices, config.SETUP_DIVISOES)
    divisoes = [(r["inicio"], r["fim"]) for r in qualidade if r["aprovado"]]
    for r in qualidade:
        if not r["aprovado"]:
            print(f"  DIVISÃO DESCARTADA {r['inicio'][:4]}-{r['fim'][:4]}: "
                  f"{'; '.join(r['motivos'])}")
    print(f"  {len(divisoes)} de {len(qualidade)} divisões aprovadas")

    print(f"  {len(prices)} pregões | montando os episódios das {total} combinações...", flush=True)
    mapa, ys, bases, excessos = grupos_por_combinacao(
        prices, config.SWEEP_DECIS_WINDOWS, config.SETUP_HORIZONS, config.SLOPE_LAG,
        config.EXTREMOS_VOL_LAG, config.EXTREMOS_N_FAIXAS, divisoes)

    # Fase 2: a mesma tabela que a regra de escolha consome, montada a partir dos episódios.
    linhas = []
    for (w, h), grupos in mapa.items():
        # Sem episódios não há o que medir nesta combinação.
        if not len(grupos):
            continue
        y = ys[h]
        # Episódios positivos e a proporção, exatamente como no Achado O.
        pos = sum(1 for g in grupos if float(y[g].mean()) > 0.0)
        dias = int(sum(len(g) for g in grupos))
        linhas.append({"window": w, "horizonte": h, "episodios_decil0": len(grupos),
                       "episodios_positivos": pos, "prot_episodios": pos / len(grupos),
                       "prot_lo": _limite_inferior_proporcao(pos, len(grupos)),
                       "freq_pos_base": bases[h], "n_decil0": dias,
                       "excesso_decil0": excessos[(w, h)], "grad_test": float("nan")})
    grade = pd.DataFrame(linhas)
    escolha = setup_mais_protegido(grade)

    # Fase 2.5: a LISTA DE CANDIDATOS — as melhores proteções que passam do piso econômico.
    # Ordenada pelo limite inferior, que é a proteção já descontada do tamanho da amostra; a
    # proteção crua sozinha coroaria combinações de dois episódios.
    print("\n" + "=" * 100)
    print(f"MELHORES PROTEÇÕES com excesso acima de {100 * config.PERM_EXCESSO_MINIMO:.0f}%")
    lista = grade[grade["excesso_decil0"] > config.PERM_EXCESSO_MINIMO].nlargest(
        config.PERM_TOP_N, "prot_lo")
    print(f"  {len(grade[grade['excesso_decil0'] > config.PERM_EXCESSO_MINIMO])} das {len(grade)} "
          f"combinações passam do piso; as {len(lista)} melhores por limite inferior:")
    print(f"{'horiz':>6} {'janela':>7} {'episodios':>10} {'positivos':>10} {'protecao':>9} "
          f"{'limite inf':>11} {'taxa-base':>10} {'excesso':>9}")
    for _, r in lista.iterrows():
        print(f"{int(r['horizonte']):>6} {int(r['window']):>7} {int(r['episodios_decil0']):>10} "
              f"{int(r['episodios_positivos']):>10} {100 * r['prot_episodios']:>8.1f}% "
              f"{100 * r['prot_lo']:>10.1f}% {100 * r['freq_pos_base']:>9.1f}% "
              f"{100 * r['excesso_decil0']:>8.2f}%")

    # Fase 3: teste marginal. Recebe os escolhidos pela regra, os pedidos nomeadamente e a lista.
    alvos = ([(int(r["janela"]), int(r["horizonte"]), "regra") for _, r in escolha.iterrows()]
             + [(w, h, "pedido") for w, h in config.PERM_SETUPS]
             + [(int(r["window"]), int(r["horizonte"]), "lista") for _, r in lista.iterrows()])
    # Sem repetir: a mesma combinação pode chegar por mais de um caminho.
    vistos, unicos = set(), []
    for w, h, origem in alvos:
        if (w, h) not in vistos and len(mapa.get((w, h), [])):
            vistos.add((w, h)); unicos.append((w, h, origem))
    print("\n" + "=" * 100)
    print("TESTE MARGINAL — o setup como se tivesse sido fixado de antemão")
    print(f"{'horiz':>6} {'janela':>7} {'origem':>8} {'episodios':>10} {'protecao':>10} "
          f"{'nulo medio':>11} {'nulo 95%':>9} {'valor-p':>9} {'excesso':>9}")
    resultados = []
    for w, h, origem in sorted(unicos, key=lambda t: (t[1], t[0])):
        obs, nulo, p = teste_permutacao(mapa[(w, h)], ys[h], config.PERM_N_MARGINAL,
                                        config.EXTREMOS_SEMENTE, config.PERM_DESLOCAMENTO_MINIMO)
        medio, p95 = float(np.nanmean(nulo)), float(np.nanpercentile(nulo, 95))
        ep, exc = len(mapa[(w, h)]), excessos[(w, h)]
        print(f"{h:>6} {w:>7} {origem:>8} {ep:>10} {100 * obs:>9.1f}% "
              f"{100 * medio:>10.1f}% {100 * p95:>8.1f}% {p:>9.4f} {100 * exc:>8.2f}%")
        resultados.append({"teste": f"marginal ({origem})", "horizonte": h, "janela": w,
                           "episodios": ep, "observado": obs, "nulo_medio": medio,
                           "nulo_p95": p95, "valor_p": p, "excesso": exc,
                           "n_permutacoes": config.PERM_N_MARGINAL})

    # Fase 4: corrigido pela busca inteira — janelas E horizontes.
    print("\n" + "=" * 100)
    print(f"TESTE CORRIGIDO PELA BUSCA — o máximo das {len(mapa)} combinações contra o do nulo")
    print(f"  ({config.PERM_N_BUSCA} permutações, cada uma refazendo a busca toda)...", flush=True)
    obs_b, nulo_b, p_b = teste_permutacao_busca_global(mapa, ys, config.PERM_N_BUSCA,
                                                       config.EXTREMOS_SEMENTE,
                                                       config.PERM_DESLOCAMENTO_MINIMO)
    # A leitura pela proteção crua, só para mostrar por que ela não serve: satura em 100% dos dois
    # lados, porque entre 1.386 combinações sempre há uma com dois episódios que acerta os dois.
    obs_c, nulo_c, p_c = teste_permutacao_busca_global(mapa, ys, config.PERM_N_BUSCA,
                                                       config.EXTREMOS_SEMENTE,
                                                       config.PERM_DESLOCAMENTO_MINIMO, bruto=True)
    print(f"  [pela proteção crua, que satura: observado {100 * obs_c:.1f}%, "
          f"nulo médio {100 * float(nulo_c.mean()):.1f}%, valor-p {p_c:.4f} — inútil]")
    print(f"  estatística: limite inferior de 95% da proporção de episódios positivos")
    print(f"  máximo observado: {100 * obs_b:.1f}%")
    print(f"  máximo do nulo:   média {100 * float(nulo_b.mean()):.1f}%, "
          f"percentil 95 {100 * float(np.percentile(nulo_b, 95)):.1f}%, "
          f"máximo {100 * float(nulo_b.max()):.1f}%")
    print(f"  VALOR-P CORRIGIDO: {p_b:.4f}")
    resultados.append({"teste": "corrigido pela busca (proteção crua, saturada)",
                       "horizonte": -1, "janela": -1, "episodios": -1, "observado": obs_c,
                       "nulo_medio": float(nulo_c.mean()),
                       "nulo_p95": float(np.percentile(nulo_c, 95)), "valor_p": p_c,
                       "n_permutacoes": config.PERM_N_BUSCA})
    resultados.append({"teste": "corrigido pela busca", "horizonte": -1, "janela": -1,
                       "episodios": -1, "observado": obs_b, "nulo_medio": float(nulo_b.mean()),
                       "nulo_p95": float(np.percentile(nulo_b, 95)), "valor_p": p_b,
                       "n_permutacoes": config.PERM_N_BUSCA})

    # Fase 5: planilha e histograma.
    caminho = out / f"permutacao_{ticker}.xlsx"
    with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
        pd.DataFrame(resultados).to_excel(writer, sheet_name="resultados", index=False)
        lista.to_excel(writer, sheet_name="candidatos", index=False)
        pd.DataFrame({"maximo_do_nulo": nulo_b}).to_excel(writer, sheet_name="nulo_busca",
                                                          index=False)
        pd.DataFrame(PERMUTACAO_DICIONARIO, columns=["coluna", "descrição"]).to_excel(
            writer, sheet_name="dicionário", index=False)
    print(f"\nPlanilha salva em {caminho}")

    # O histograma: onde o observado cai dentro do que a busca produz por acaso.
    fig, eixo = plt.subplots(figsize=(10, 5))
    eixo.hist(100 * nulo_b, bins=30, color="#c9ccd1", edgecolor="white")
    eixo.axvline(100 * obs_b, color="#b03030", linewidth=2.2)
    eixo.annotate(f"observado {100 * obs_b:.1f}%\nvalor-p {p_b:.4f}", (100 * obs_b, 0),
                  xytext=(8, 30), textcoords="offset points", color="#b03030", fontsize=10)
    eixo.set_xlabel("melhor limite inferior encontrado na grade inteira (%)")
    eixo.set_ylabel("permutações")
    eixo.set_title(f"{ticker} — o que a busca encontra quando não há relação nenhuma\n"
                   f"{config.PERM_N_BUSCA} rotações circulares, {len(mapa)} combinações cada",
                   fontsize=12)
    eixo.grid(alpha=0.25, linewidth=0.6)
    png = out / f"permutacao_{ticker}.png"
    fig.tight_layout(); fig.savefig(png, dpi=110, bbox_inches="tight"); plt.close(fig)
    print(f"Gráfico salvo em {png}")


if __name__ == "__main__":
    # Executar o teste quando chamado como script.
    main()
