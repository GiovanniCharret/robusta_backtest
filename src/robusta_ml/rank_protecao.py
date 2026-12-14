"""
Varredura da PROTEÇÃO em todos os papéis líquidos — a base do ranking final antes da aplicação.

Por que este módulo existe: os achados O a U mediram proteção em quatro papéis, um de cada vez, e
cada rodada produzia planilhas e painéis próprios. Para decidir o que a aplicação vai vigiar é
preciso a mesma medida nos **70 papéis líquidos**, na mesma régua, num arquivo só. Este módulo faz
exatamente isso e nada mais: não escolhe setup, não rankeia, não desenha. Ele coleta.

A separação é deliberada. O ranking depende de decisões que ainda estão em aberto — ordenar pelo
melhor setup de cada papel ou por um setup fixo comum a todos, com ou sem piso de excesso — e
recalcular a grade a cada mudança dessas custaria uma hora. A grade é indiferente a elas, então é
coletada uma vez e o ranking se faz por cima, de graça.

Duas decisões já fixadas, e o porquê de cada uma:

- **O horizonte de 1 pregão fica fora.** O sinal nasce no fechamento e a execução só acontece na
  abertura seguinte; o retorno de um pregão é consumido pela própria entrada. Foi decisão do
  usuário em 05/09/2026, e é a única exclusão de horizonte que existe.
- **A grade de janelas continua inteira (3 a 200).** Não se poda o que foi mal — o denominador é
  metade da informação, e 198 janelas por papel custam 53 segundos.

Cada papel passa pelas duas correções do Achado U antes de qualquer medida: a apara da cabeça
anterior à listagem e a peneira de qualidade **por divisão**, que descarta a época ruim em vez do
papel inteiro. Papéis reprovados em todas as divisões entram no relatório com o motivo, em vez de
sumirem em silêncio — a lição da triagem de 22/08.
"""

import sys                                                  # papel único pela linha de comando
from pathlib import Path                                    # caminhos de entrada e saída
import pandas as pd                                         # tabelas
from tqdm import tqdm                                       # barra de andamento das varreduras
from robusta_ml import config                               # fonte única dos parâmetros
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.qualidade_dados import (apara_inicio,
                                        avalia_qualidade_por_divisao)   # as correções do Achado U
from robusta_ml.sweep_decis import sweep_gradiente_encadeado            # a varredura pura
from robusta_ml.features_mma import build_features                      # distância até a média
from robusta_ml.extremos import add_dist_zscore, quantis_do_treino      # escore e cortes
import numpy as np                                                      # quantis


# Onde vive a lista dos papéis líquidos. Desde 13/12/2026 é a lista "pro" do usuário (134 papéis, com
# grupo, controladora e receita dolarizada na aba `tickers`); a de `scripts legados/` (100 papéis) fica
# como legado e não é mais lida. A v3 da tela mede os papéis desta lista.
ARQUIVO_TICKERS = Path("src/entrada/tickers_liquidos_pro.xlsx")

# Horizontes varridos. Sem o de 1 pregão, pelo motivo do cabeçalho.
HORIZONTES = [h for h in config.SETUP_HORIZONS if h > 1]


def carrega_tickers(caminho=ARQUIVO_TICKERS):
    """
    Lê a lista de papéis líquidos da planilha de entrada.

    Por que existe: isolar a leitura do arquivo do resto, para que um caminho errado falhe cedo e
    com mensagem clara, em vez de no meio de uma varredura de uma hora.

    Entrada: caminho (Path da planilha, com uma coluna `tickers`).
    Fase 1: ler e extrair a coluna, descartando vazios.
    Saída: lista de strings com os códigos dos papéis.
    """
    # Fase 1: uma coluna, sem vazios, na ordem do arquivo. A coluna chama-se `ticker` desde a
    # lista de 100 papéis (12/10/2026); a de 70 usava `tickers`, e as duas grafias são aceitas para
    # uma planilha antiga não quebrar a leitura.
    planilha = pd.read_excel(caminho)
    coluna = "ticker" if "ticker" in planilha.columns else "tickers"
    return planilha[coluna].dropna().astype(str).str.strip().str.upper().tolist()


def varre_papel(ticker, janelas, horizontes):
    """
    Mede a proteção de UM papel, aplicando antes as duas correções de qualidade do Achado U.

    Por que existe: é a unidade de trabalho da coleta, e precisa devolver **também** o motivo de um
    papel não ter sido medido. Papel que some em silêncio entre a peneira e o resultado foi o
    defeito que a triagem de 22/08 levou meio dia para descobrir.

    Entrada: ticker (código sem sufixo), janelas, horizontes.
    Fase 1: baixar e aparar a cabeça anterior à listagem.
    Fase 2: avaliar qualidade por divisão e ficar só com as aprovadas.
    Fase 3: sem nenhuma divisão aprovada, devolver o diagnóstico e nenhuma medida.
    Fase 4: varrer a grade nas divisões que sobraram.
    Saída: tupla (DataFrame da grade ou None, dicionário de diagnóstico).
    """
    # Fase 1: download e apara.
    prices = load_prices(f"{ticker}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD)
    n_bruto = len(prices)
    prices = apara_inicio(prices)
    # Fase 2: qualidade por divisão.
    qualidade = avalia_qualidade_por_divisao(prices, config.SETUP_DIVISOES)
    divisoes = [(r["inicio"], r["fim"]) for r in qualidade if r["aprovado"]]
    # O diagnóstico acompanha o papel medido ou não — é ele que explica ausências.
    diag = {"ticker": ticker, "pregoes_brutos": n_bruto, "pregoes_aparados": n_bruto - len(prices),
            "inicio": str(prices.index[0].date()) if len(prices) else "",
            "divisoes_aprovadas": len(divisoes), "divisoes_totais": len(qualidade),
            "motivos": " | ".join(f"{r['inicio'][:4]}-{r['fim'][:4]}: {'; '.join(r['motivos'])}"
                                  for r in qualidade if not r["aprovado"])}
    # Fase 3: nada aprovado, nada a medir.
    if not divisoes:
        diag["medido"] = False
        return None, diag
    # Fase 4: a varredura, só nas divisões limpas.
    tab = sweep_gradiente_encadeado(prices, janelas, horizontes, config.SLOPE_LAG,
                                    config.EXTREMOS_VOL_LAG, config.EXTREMOS_N_FAIXAS, divisoes)
    tab.insert(0, "ticker", ticker)
    diag["medido"] = True
    return tab, diag



def _ultima_divisao(texto):
    """
    Extrai o número da ÚLTIMA divisão de uma das colunas em formato "a|b|c" (helper interno).

    Por que existe: as contagens por época vêm como texto para caberem numa célula, e a última
    posição é sempre a divisão mais recente — inclusive nos papéis que perderam a primeira divisão
    na peneira, cujo texto tem menos entradas. Ler pela direita é o que torna os papéis comparáveis.

    Entrada: texto (string "a|b|c", possivelmente vazia ou ausente).
    Saída: int da última entrada, ou 0 quando não há nada legível.
    """
    # Texto ausente ou vazio não tem última divisão.
    if not isinstance(texto, str) or not texto.strip():
        return 0
    # Última entrada da lista separada por barras.
    return int(texto.split("|")[-1])


def monta_ranking(grade, min_episodios=30):
    """
    Ordena os papéis pela melhor proteção que cada um sustenta com amostra suficiente.

    Por que existe: a grade tem 1.188 linhas por papel e o que interessa antes da aplicação é uma
    linha por papel, comparável. A chave de ordenação é o **limite inferior** da proporção de
    episódios positivos, e não a proteção crua: crua, um papel com quinze episódios e 93% venceria
    outro com noventa e quatro episódios e 75%, que é o caso real da NATU3 (janelas 190-200 contra
    a janela 8). O piso de episódios elimina esses campeões de borda antes da ordenação.

    A coluna da **última época** existe por causa da própria NATU3: ela mostra 83,5% de proteção
    agregada e **6,8% em 2022-2027**. Um ranking que exibisse só o agregado a colocaria bem e
    esconderia que o sinal inverteu no período recente — que é justamente o que a aplicação
    precisaria saber. Por isso vêm duas leituras da época recente: a do setup escolhido, que é
    específica mas pode ter dois episódios, e a agregada sobre a grade inteira do papel, que é
    estável.

    Entrada: grade (DataFrame empilhado de `sweep_gradiente_encadeado`, com a coluna `ticker`),
    min_episodios (piso de episódios independentes para uma combinação ser elegível).
    Fase 1: descartar linhas sem medida e as que não passam da barra — a maior entre 0,5 e a
            taxa-base do próprio papel naquele horizonte.
    Fase 2: aplicar o piso de amostra.
    Fase 3: por papel, escolher a linha de maior limite inferior.
    Fase 4: anexar as duas leituras da época recente e ordenar.
    Saída: DataFrame com uma linha por papel, do mais protegido ao menos.
    """
    # Grade vazia devolve tabela vazia, sem quebrar quem chama.
    if grade.empty:
        return pd.DataFrame()
    g = grade.dropna(subset=["prot_lo"]).copy()
    # Fase 1: a barra é a maior entre a moeda honesta e a taxa-base do papel naquele horizonte.
    g = g[g["prot_lo"] > g["freq_pos_base"].clip(lower=0.5)]
    # Fase 2: piso de amostra, que elimina os campeões de borda.
    g = g[g["episodios_decil0"] >= min_episodios]
    if g.empty:
        return pd.DataFrame()
    # Fase 3: a melhor linha de cada papel.
    escolhidas = g.loc[g.groupby("ticker")["prot_lo"].idxmax()]

    # Fase 4: montar a saída, papel a papel.
    linhas = []
    for _, r in escolhidas.iterrows():
        # A época recente do setup escolhido — específica, mas às vezes com poucos episódios.
        pos_setup = _ultima_divisao(r["positivos_por_divisao"])
        ep_setup = _ultima_divisao(r["episodios_por_divisao"])
        # A época recente do papel inteiro: soma sobre TODAS as combinações medidas dele. É a
        # leitura estável, e foi ela que expôs a inversão da NATU3.
        todas = grade[grade["ticker"] == r["ticker"]]
        pos_papel = int(todas["positivos_por_divisao"].map(_ultima_divisao).sum())
        ep_papel = int(todas["episodios_por_divisao"].map(_ultima_divisao).sum())
        linhas.append({
            "ticker": r["ticker"],
            # o setup escolhido e o que ele entrega
            "horizonte": int(r["horizonte"]), "janela": int(r["window"]),
            "episodios": int(r["episodios_decil0"]),
            "positivos": int(r["episodios_positivos"]),
            "protecao": float(r["prot_episodios"]),
            "prot_lo": float(r["prot_lo"]),
            "taxa_base": float(r["freq_pos_base"]),
            # o ganho sobre não fazer nada, que é o que a proteção significa
            "ganho_pp": float(r["prot_episodios"] - r["freq_pos_base"]),
            "excesso": float(r["excesso_decil0"]),
            # a época recente, nas duas leituras
            "ult_epoca_setup": f"{pos_setup}/{ep_setup}",
            "ult_epoca_setup_pct": (pos_setup / ep_setup) if ep_setup else float("nan"),
            "ult_epoca_papel_pct": (pos_papel / ep_papel) if ep_papel else float("nan"),
            "ult_epoca_papel_n": ep_papel,
            # sobre que janela de tempo tudo acima foi medido: a taxa-base de um papel que usa duas
            # divisões não é comparável à de um que usa cinco, e essa diferença era invisível
            "divisoes_usadas": int(r["n_divisoes"]),
            "divisoes_oferecidas": int(r["divisoes_oferecidas"]),
            "pregoes_medidos": int(r["pregoes_medidos"]),
            "inicio_medido": r["inicio_medido"], "fim_medido": r["fim_medido"],
            # quantas combinações do papel passaram da barra com amostra suficiente
            "combinacoes_elegiveis": int((g["ticker"] == r["ticker"]).sum()),
        })
    # Saída: do mais protegido ao menos, pelo limite inferior.
    return pd.DataFrame(linhas).sort_values("prot_lo", ascending=False).reset_index(drop=True)



def ranking_de_setups(grade, min_episodios=30):
    """
    Ordena TODAS as combinações elegíveis, sem reduzir a uma por papel.

    Por que existe: `monta_ranking` devolve uma linha por papel — sessenta ao todo — porque a
    pergunta dela é "qual papel protege melhor". Para comparar as **pontas** é preciso descer ao
    nível da combinação, onde há dezenas de milhares, e é ali que dá para perguntar o que separa
    quem protege de quem não protege.

    Duas diferenças deliberadas em relação ao ranking por papel:

    - **Não filtra pela barra.** A ponta de baixo precisa conter os reprovados: comparar os
      aprovados entre si responde "quanto varia entre os bons", que é outra pergunta. A coluna
      `passa_barra` vem junto para o corte ser feito na leitura, não na coleta.
    - **Mantém o piso de amostra**, porque sem ele as duas pontas seriam ocupadas por combinações
      de dois ou três episódios, em que a proteção é 100% ou 0% por acaso.

    Entrada: grade (DataFrame empilhado, com a coluna `ticker`), min_episodios (piso de amostra).
    Fase 1: descartar linhas sem medida e as de amostra insuficiente.
    Fase 2: acrescentar as colunas derivadas — o ganho sobre a taxa-base, se passa da barra, e a
            proteção da divisão mais recente daquela combinação.
    Fase 3: ordenar do maior para o menor limite inferior.
    Saída: DataFrame com uma linha por combinação elegível.
    """
    # Grade vazia devolve tabela vazia.
    if grade.empty:
        return pd.DataFrame()
    # Fase 1: medida presente e amostra suficiente.
    g = grade.dropna(subset=["prot_lo"]).copy()
    g = g[g["episodios_decil0"] >= min_episodios]
    if g.empty:
        return pd.DataFrame()
    # Fase 2: as colunas derivadas que a leitura precisa.
    g["ganho_pp"] = g["prot_episodios"] - g["freq_pos_base"]
    g["passa_barra"] = g["prot_lo"] > g["freq_pos_base"].clip(lower=0.5)
    pos = g["positivos_por_divisao"].map(_ultima_divisao)
    ep = g["episodios_por_divisao"].map(_ultima_divisao)
    g["ult_epoca_setup"] = pos.astype(str) + "/" + ep.astype(str)
    # Divisão recente sem episódio nenhum não tem proporção — NaN é a resposta honesta.
    g["ult_epoca_setup_pct"] = (pos / ep).where(ep > 0)
    # Fase 3 e Saída: da maior evidência para a menor.
    colunas = ["ticker", "horizonte", "window", "episodios_decil0", "episodios_positivos",
               "prot_episodios", "prot_lo", "freq_pos_base", "ganho_pp", "excesso_decil0",
               "passa_barra", "ult_epoca_setup", "ult_epoca_setup_pct",
               # A janela de tempo que sustenta a taxa-base, colada em toda linha: sem ela, 60,4%
               # medidos em oito anos e 53,3% medidos em vinte parecem o mesmo tipo de número.
               "n_divisoes", "divisoes_oferecidas", "pregoes_medidos",
               "inicio_medido", "fim_medido"]
    return (g[colunas].rename(columns={"window": "janela", "episodios_decil0": "episodios",
                                       "episodios_positivos": "positivos",
                                       "prot_episodios": "protecao",
                                       "freq_pos_base": "taxa_base",
                                       "excesso_decil0": "excesso",
                                       "n_divisoes": "divisoes_usadas"})
            .sort_values("prot_lo", ascending=False).reset_index(drop=True))


def ranking_por_papel(grade, min_episodios=30):
    """
    Uma linha por papel, numerada, incluindo quem NÃO tem nenhum setup acima da taxa-base.

    Por que existe: `monta_ranking` filtra pela barra antes de escolher, então um papel sem nenhum
    setup aprovado simplesmente desaparece da lista. Sumir é a pior resposta possível — a aplicação
    precisa saber que aquele papel **não tem gatilho**, e não descobrir isso pela ausência dele.
    Aqui todos os papéis com amostra suficiente aparecem: os que protegem, com o melhor setup; os
    que não protegem, com o **menos pior**, marcados.

    A ordenação tem dois níveis, e a ordem entre eles importa: primeiro quem tem setup aprovado,
    depois o limite inferior. Sem o primeiro nível, um papel de taxa-base alta poderia exibir um
    limite inferior grande sem nunca superar a própria taxa-base, e apareceria acima de outro que
    de fato protege. Proteger menos que não fazer nada não pode ranquear bem.

    A contagem de setups aprovados é o que sustenta a leitura que motivou esta função: um papel com
    centenas de combinações acima da taxa-base é diferente de outro com três, ainda que o melhor
    setup dos dois seja parecido. A abertura por horizonte diz **onde** eles estão.

    Entrada: grade (DataFrame empilhado, com a coluna `ticker`), min_episodios (piso de amostra).
    Fase 1: reduzir às combinações elegíveis, já com as colunas derivadas.
    Fase 2: por papel, contar aprovados e escolher a linha a exibir — a melhor entre as aprovadas
            ou, na falta delas, a melhor entre todas.
    Fase 3: ordenar por (tem setup, limite inferior) e numerar.
    Saída: DataFrame com uma linha por papel, na ordem do melhor para o pior.
    """
    # Fase 1: as combinações elegíveis, com `passa_barra` e `ganho_pp` já calculados.
    s = ranking_de_setups(grade, min_episodios=min_episodios)
    if s.empty:
        return pd.DataFrame()

    # Fase 2: uma linha por papel.
    linhas = []
    for ticker, d in s.groupby("ticker"):
        aprovados = d[d["passa_barra"]]
        # A linha exibida: a melhor entre as aprovadas; sem nenhuma, a menos pior de todas.
        escolha = (aprovados if len(aprovados) else d).nlargest(1, "prot_lo").iloc[0]
        # Onde estão os aprovados, por horizonte — vazio quando não há nenhum.
        contagem = aprovados["horizonte"].value_counts().sort_index()
        linhas.append({
            "ticker": ticker,
            "tem_setup": bool(len(aprovados)),
            "setups_aprovados": int(len(aprovados)),
            "setups_elegiveis": int(len(d)),
            "aprovados_por_horizonte": "|".join(f"{int(h)}:{int(n)}" for h, n in contagem.items()),
            # o setup exibido
            "horizonte": int(escolha["horizonte"]), "janela": int(escolha["janela"]),
            "episodios": int(escolha["episodios"]), "positivos": int(escolha["positivos"]),
            "protecao": float(escolha["protecao"]), "prot_lo": float(escolha["prot_lo"]),
            "taxa_base": float(escolha["taxa_base"]), "ganho_pp": float(escolha["ganho_pp"]),
            "excesso": float(escolha["excesso"]),
            "ult_epoca_setup": escolha["ult_epoca_setup"],
            "ult_epoca_setup_pct": float(escolha["ult_epoca_setup_pct"]),
            # a janela de tempo medida: a colocação no ranking compara papéis, e comparar papéis
            # medidos em épocas diferentes é o risco que estas colunas tornam visível
            "divisoes_usadas": int(escolha["divisoes_usadas"]),
            "divisoes_oferecidas": int(escolha["divisoes_oferecidas"]),
            "pregoes_medidos": int(escolha["pregoes_medidos"]),
            "inicio_medido": escolha["inicio_medido"], "fim_medido": escolha["fim_medido"],
        })

    # Fase 3: aprovados primeiro, depois pelo limite inferior; a numeração vem da ordem final.
    r = (pd.DataFrame(linhas)
         .sort_values(["tem_setup", "prot_lo"], ascending=[False, False])
         .reset_index(drop=True))
    r.insert(0, "posicao", range(1, len(r) + 1))
    return r


def lista_aprovados(grade, min_episodios=30):
    """
    TODOS os setups que superam a taxa-base, papel a papel — a lista que a aplicação vai consultar.

    Por que existe: `ranking_por_papel` reduz cada papel a uma linha, e isso responde "qual papel
    protege melhor" mas joga fora o que a aplicação precisa. A EGIE3 tem 651 combinações acima da
    taxa-base, e cada uma é um gatilho utilizável; exibir só a melhor esconde 650. Aqui saem todas.

    Papéis sem nenhum setup aprovado **não desaparecem**: entram com a combinação **menos pior**,
    marcada por `passa_barra = falso`. É a mesma regra do ranking por papel, e existe pelo mesmo
    motivo — a aplicação precisa saber que ali não há gatilho, e não deduzir isso de uma ausência.

    A ordenação serve à leitura: os papéis na ordem do ranking, e dentro de cada papel os setups do
    mais para o menos sustentado. Assim uma busca por papel devolve a lista dele já priorizada.

    Entrada: grade (DataFrame empilhado, com a coluna `ticker`), min_episodios (piso de amostra).
    Fase 1: reduzir às combinações elegíveis, já com `passa_barra` calculado.
    Fase 2: separar as aprovadas; para cada papel sem nenhuma, resgatar a menos pior.
    Fase 3: colar a posição do papel no ranking e ordenar por ela e pelo limite inferior.
    Saída: DataFrame com uma linha por setup aprovado, mais uma linha por papel sem aprovados.
    """
    # Fase 1: as combinações elegíveis.
    s = ranking_de_setups(grade, min_episodios=min_episodios)
    if s.empty:
        return pd.DataFrame()
    # Fase 2: as aprovadas, mais o resgate de quem não tem nenhuma.
    aprovadas = s[s["passa_barra"]]
    sem_nenhuma = set(s["ticker"]) - set(aprovadas["ticker"])
    resgate = (s[s["ticker"].isin(sem_nenhuma)].sort_values("prot_lo", ascending=False)
               .groupby("ticker", as_index=False).head(1))
    lista = pd.concat([aprovadas, resgate], ignore_index=True)
    # Fase 3: a posição do papel vem do ranking por papel, para as duas leituras concordarem.
    posicoes = ranking_por_papel(grade, min_episodios=min_episodios)[["ticker", "posicao"]]
    lista = lista.merge(posicoes.rename(columns={"posicao": "posicao_papel"}), on="ticker")
    # Saída: papéis na ordem do ranking, setups do mais para o menos sustentado dentro de cada um.
    colunas = ["posicao_papel"] + [c for c in lista.columns if c != "posicao_papel"]
    return (lista[colunas].sort_values(["posicao_papel", "prot_lo"], ascending=[True, False])
            .reset_index(drop=True))


def cortes_do_papel(prices, janelas, vol_lag, n_faixas, faixa_alvo, slope_lag,
                    min_escores=500):
    """
    Calcula, por janela, o CORTE do decil alvo sobre a história completa do papel.

    Por que existe: a aplicação em `distribuicao/` precisa saber se o fechamento de hoje caiu no
    decil mais afastado para baixo, e para isso precisa do corte. Recalcular o corte lá exigiria
    baixar a história inteira todo dia — e, pior, a primeira tentativa baixou só o necessário para o
    escore de hoje e estimou o corte em cinquenta observações. Na GGBR4 com janela 200 isso levou o
    corte de **−2,010 para +0,465**: trocou de sinal, e um corte positivo faria o "decil mais
    afastado para baixo" incluir dias com o preço ACIMA da média.

    A divisão de trabalho, decidida pelo usuário em 06/09/2026: **o laboratório sempre baixa tudo e
    mede; a aplicação só lê e economiza.** Este é o lado do laboratório.

    Uma distinção que não deve ser apagada: no estudo, cada divisão da validação encadeada usa o
    corte do **treino dela**, porque medir com dados do futuro seria vazamento. Aqui o corte usa
    **toda a história até hoje**, que é o correto para operar — usar o passado inteiro para definir
    o limiar de hoje não olha para frente. São cortes diferentes, e cada um está certo no seu lugar.

    Entrada: prices (OHLCV já aparado), janelas, vol_lag, n_faixas (10 = decis), faixa_alvo (0),
    slope_lag, min_escores (quantos escores o quantil exige para ser confiável).
    Fase 1: construir a distância e o escore padronizado para todas as janelas de uma vez.
    Fase 2: por janela, exigir o piso de escores — abaixo dele, corte ausente COM MOTIVO, nunca um
            número calculado sobre punhado de observações.
    Fase 3: o quantil do decil alvo sobre todos os escores disponíveis.
    Saída: DataFrame com uma linha por janela: corte, quantos escores o sustentam e o motivo quando
    não há corte.
    """
    # Fase 1: uma construção só para todas as janelas.
    df, _feats = build_features(prices.copy(), list(janelas), [0.0], [1], slope_lag)
    df = add_dist_zscore(df, list(janelas), vol_lag)

    linhas = []
    # Fase 2: cada janela pedida.
    for w in janelas:
        z = df[f"mma_dist_z_w{w}"].dropna()
        if len(z) < min_escores:
            linhas.append({"janela": int(w), "corte": float("nan"), "n_escores": int(len(z)),
                           "motivo": f"escores insuficientes: {len(z)}, o quantil exige "
                                     f"{min_escores}"})
            continue
        # Fase 3: o corte é a borda superior do decil alvo, calculada sobre tudo que existe.
        cortes = quantis_do_treino(z, np.arange(len(z)), n_faixas)
        linhas.append({"janela": int(w), "corte": float(cortes[faixa_alvo]),
                       "n_escores": int(len(z)), "motivo": ""})
    # Saída: uma linha por janela, na ordem pedida.
    return pd.DataFrame(linhas)


def anexa_cortes(aprovados, tickers=None, min_escores=500):
    """
    Baixa a história completa de cada papel e devolve a tabela de aprovados com a coluna `corte`.

    Por que existe: é o passo que fecha a ponte entre o estudo e a aplicação. Sem ele, a tela teria
    de reestimar o corte todo dia com dados insuficientes.

    Entrada: aprovados (DataFrame da aba `aprovados`), tickers (subconjunto opcional),
    min_escores (piso do quantil).
    Fase 1: para cada papel, as janelas que ele usa.
    Fase 2: baixar a história completa, aparar a cabeça anterior à listagem e calcular os cortes.
    Fase 3: colar `corte` e `n_escores` na tabela, casando por (papel, janela).
    Saída: tupla (DataFrame com as colunas novas, lista de diagnósticos por papel).
    """
    alvos = sorted(aprovados["ticker"].unique()) if tickers is None else list(tickers)
    partes, diagnosticos = [], []
    sem_corte_total = 0
    # Fase 1 e 2: um papel por vez, sem deixar falha isolada derrubar o resto. A barra dá o
    # andamento (são 61 downloads da história COMPLETA, mais demorados que os da aplicação) e o
    # contador acumula quantos cortes ficaram sem medida — o número que importa conferir no fim.
    barra = tqdm(alvos, desc="papéis", unit="papel", ncols=78, file=sys.stdout)
    for t in barra:
        janelas = sorted(aprovados.loc[aprovados["ticker"] == t, "janela"].unique().tolist())
        try:
            prices = apara_inicio(load_prices(f"{t}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD))
        except Exception as erro:
            diagnosticos.append({"ticker": t, "erro": str(erro), "janelas": len(janelas)})
            barra.write(f"  ERRO {t:<8} {erro}")
            continue
        c = cortes_do_papel(prices, janelas, config.EXTREMOS_VOL_LAG, config.EXTREMOS_N_FAIXAS,
                            0, config.SLOPE_LAG, min_escores=min_escores)
        c.insert(0, "ticker", t)
        partes.append(c)
        sem = int(c["corte"].isna().sum())
        sem_corte_total += sem
        diagnosticos.append({"ticker": t, "pregoes": len(prices), "janelas": len(janelas),
                             "sem_corte": sem, "erro": ""})
        # Só quem tem janela sem corte merece linha: sessenta linhas de rotina esconderiam essas.
        if sem:
            barra.write(f"  {t:<8} {sem} de {len(janelas)} janelas sem corte "
                        f"({len(prices)} pregões)")
        barra.set_postfix_str(f"papéis {len(partes)} | sem corte {sem_corte_total}")
    barra.close()
    # Fase 3: colar na tabela.
    todos = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame(
        columns=["ticker", "janela", "corte", "n_escores", "motivo"])
    # Descartar as colunas de corte que já existissem antes de juntar. Sem isso, uma segunda
    # execução sobre uma planilha que já tem `corte` produz `corte_x` e `corte_y` — e a aplicação,
    # que procura `corte`, falharia com uma mensagem que não explica nada. Encontrado em
    # 07/09/2026, ao rodar `--cortes` duas vezes seguidas.
    base = aprovados.drop(columns=[c for c in ("corte", "n_escores", "motivo")
                                   if c in aprovados.columns])
    return base.merge(todos, on=["ticker", "janela"], how="left"), diagnosticos

# Legenda das colunas do ranking (convenção do projeto: documentar toda coluna de saída).
RANK_DICIONARIO = [
    ("ticker", "O papel."),
    ("horizonte / janela", "O setup escolhido: o de maior limite inferior entre os que passam da "
                           "barra E têm pelo menos o piso de episódios independentes."),
    ("episodios / positivos", "Episódios independentes do decil mais afastado para baixo, e "
                              "quantos terminaram com retorno médio positivo."),
    ("protecao", "positivos ÷ episodios. É a medida crua."),
    ("prot_lo", "Limite inferior exato de 95% dessa proporção — a CHAVE DE ORDENAÇÃO. Pela crua, "
                "quinze episódios com 93% venceriam noventa e quatro com 75%."),
    ("taxa_base", "Fração de dias QUAISQUER com retorno futuro positivo, no mesmo teste. A barra de "
                  "aprovação é a maior entre 50% e esta taxa."),
    ("ganho_pp", "protecao menos taxa_base, em pontos percentuais: o que o gatilho adiciona sobre "
                 "não fazer nada."),
    ("excesso", "Retorno médio do decil extremo menos o de todo o teste. Leitura lateral — não "
                "ordena nada e não é promessa de tamanho."),
    ("ult_epoca_setup / _pct", "Acertos e episódios do setup escolhido na ÚLTIMA divisão. "
                               "Específico, mas às vezes com pouquíssimos episódios."),
    ("ult_epoca_papel_pct / _n", "O mesmo na última divisão, somando TODAS as combinações do papel. "
                                 "É a leitura estável. Existe por causa da NATU3, que mostra 83,5% "
                                 "agregados e 6,8% na época recente — o agregado sozinho mente."),
    ("combinacoes_elegiveis", "Quantas combinações do papel passaram da barra com amostra "
                              "suficiente. Poucas indicam que o setup escolhido foi sorte."),
    ("— a janela de tempo que sustenta os números acima —", ""),
    ("divisoes_usadas / divisoes_oferecidas", "Quantas das divisões da validação encadeada o "
                                              "cálculo de fato usou, e quantas a peneira de "
                                              "qualidade tinha entregue. As duas diferem quando uma "
                                              "divisão aprovada não tem história anterior para "
                                              "calibrar os cortes de decil."),
    ("pregoes_medidos", "Quantos pregões entraram no teste somado. Compare com a história do papel: "
                        "a PRIO3 tem 3.943 pregões e mede 2.138 deles."),
    ("inicio_medido / fim_medido", "As bordas da janela de tempo medida. É a coluna mais importante "
                                   "para comparar papéis: a taxa-base da PRIO3 é 60,4% porque foi "
                                   "medida entre 2018 e 2026, oito anos em que o papel subiu trinta "
                                   "e cinco vezes; na história inteira ela é 53,0%. Duas taxas-base "
                                   "de janelas diferentes não são comparáveis, e antes destas "
                                   "colunas essa diferença era invisível na planilha."),
    ("— aba `por_papel` —", ""),
    ("posicao", "A colocação, do melhor para o pior. Quem tem setup aprovado vem sempre antes de "
                "quem não tem: proteger menos que a própria taxa-base não pode ranquear bem."),
    ("tem_setup", "Falso quando NENHUMA combinação do papel supera a taxa-base. Nesse caso a linha "
                  "exibida é a MENOS PIOR, não uma recomendação."),
    ("setups_aprovados / setups_elegiveis", "Quantas combinações superam a taxa-base, e quantas "
                                            "tinham amostra suficiente para ser avaliadas."),
    ("aprovados_por_horizonte", "Onde estão os aprovados, no formato horizonte:quantidade. Vazio "
                                "quando não há nenhum."),
    ("— aba `aprovados` —", ""),
    ("posicao_papel", "A colocação do papel no ranking, repetida em todas as linhas dele: a lista "
                      "vem ordenada por papel e, dentro de cada um, do setup mais para o menos "
                      "sustentado."),
    ("passa_barra", "Verdadeiro em todas as linhas, EXCETO na única linha dos papéis que não têm "
                    "nenhum setup acima da taxa-base — ali é a menos pior, e não é recomendação."),
]


def main() -> None:
    """
    Coleta a grade de proteção de todos os papéis líquidos e grava num arquivo só.

    Por que existe: as funções acima não tocam disco nem rede além do estritamente necessário; aqui
    ficam o laço, o relatório de progresso e a escrita.

    Fase 1: ler a lista de papéis (ou usar o que veio pela linha de comando).
    Fase 2: varrer um por um, anunciando o resultado de cada e seguindo em caso de falha — uma queda
            do provedor de dados no papel 40 não pode derrubar os 39 já medidos.
    Fase 3: empilhar tudo e gravar a grade em `csv` (83 mil linhas; xlsx seria lento e sem ganho) e
            o diagnóstico por papel em `xlsx`.
    """
    # Fase 1: a lista.
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    # `--rank` reaproveita a grade já coletada: o ranking muda de critério sem custar uma hora.
    so_ranquear = len(sys.argv) > 1 and sys.argv[1] == "--rank"
    # `--cortes` fecha a ponte com a aplicação: baixa a história COMPLETA de cada papel e grava o
    # corte do decil na planilha. É o laboratório fazendo o trabalho caro uma vez, para a tela em
    # `distribuicao/` poder baixar só o mínimo todo dia.
    if len(sys.argv) > 1 and sys.argv[1] == "--cortes":
        caminho = Path(config.OUTPUT_DIR) / "rank_protecao.xlsx"
        abas = pd.read_excel(caminho, sheet_name=None)
        print(f"CORTES DE DECIL — história completa de "
              f"{abas['aprovados']['ticker'].nunique()} papéis")
        print(f"  o corte usa TODA a história até hoje, que é o certo para operar; no estudo cada")
        print(f"  divisão usa o corte do treino dela, que é o certo para medir. São cortes")
        print(f"  diferentes, e cada um está correto no seu lugar.")
        abas["aprovados"], diag = anexa_cortes(abas["aprovados"],
                                               min_escores=config.CORTE_MIN_ESCORES)
        abas["cortes_diagnostico"] = pd.DataFrame(diag)
        with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
            for nome, tabela in abas.items():
                tabela.to_excel(writer, sheet_name=nome, index=False)
        com = int(abas["aprovados"]["corte"].notna().sum())
        print()
        print(f"  {com} de {len(abas['aprovados'])} setups com corte gravado")
        print(f"Planilha atualizada em {caminho}")
        return
    tickers = ([] if so_ranquear
               else [sys.argv[1]] if len(sys.argv) > 1 else carrega_tickers())
    janelas = config.SWEEP_DECIS_WINDOWS
    print(f"VARREDURA DE PROTEÇÃO — {len(tickers)} papéis")
    print(f"  {len(janelas)} janelas x {len(HORIZONTES)} horizontes "
          f"({', '.join(str(h) for h in HORIZONTES)}) = {len(janelas)*len(HORIZONTES)} por papel")
    print(f"  horizonte de 1 pregão excluído: o sinal nasce no fechamento e a execução é na "
          f"abertura seguinte")

    # Fase 2: um papel por vez, sem deixar falha isolada derrubar o resto. É a parte demorada da
    # execução — 1.386 combinações por papel, dezenas de minutos no total —, então a barra da tqdm
    # mostra o andamento e o contador ao lado traz o placar de medidos e descartados em tempo real.
    # `file=sys.stdout` para a barra não se intercalar fora de ordem com os prints do resumo final.
    partes, diagnosticos = [], []
    fora = 0
    barra = tqdm(tickers, desc="papéis", unit="papel", ncols=78, file=sys.stdout)
    for t in barra:
        try:
            tab, diag = varre_papel(t, janelas, HORIZONTES)
        except Exception as erro:
            # Falha de rede ou papel inexistente: registra e segue.
            diagnosticos.append({"ticker": t, "medido": False, "motivos": f"erro: {erro}"})
            fora += 1
            # `barra.write` em vez de `print`, senão a linha embaralha a barra em andamento.
            barra.write(f"  ERRO {t:<8} {erro}")
            barra.set_postfix_str(f"ok {len(partes)} | fora {fora}")
            continue
        diagnosticos.append(diag)
        if tab is None:
            fora += 1
            barra.write(f"  fora {t:<8} {diag['motivos']}")
            barra.set_postfix_str(f"ok {len(partes)} | fora {fora}")
            continue
        partes.append(tab)
        # O melhor limite inferior do papel, só para o acompanhamento não ser mudo.
        melhor = tab["prot_lo"].max()
        if pd.notna(melhor):
            barra.write(f"  ok   {t:<8} {diag['divisoes_aprovadas']}/{diag['divisoes_totais']} "
                        f"divisões, melhor limite inferior {100*melhor:.1f}%")
        else:
            barra.write(f"  ok   {t:<8} sem medida utilizável")
        barra.set_postfix_str(f"ok {len(partes)} | fora {fora}")
    barra.close()

    # Fase 3: empilhar e gravar. No modo `--rank`, a grade vem do disco.
    caminho_grade = out / "rank_protecao_grade.csv"
    if so_ranquear:
        grade = pd.read_csv(caminho_grade)
        print(f"  grade lida do disco: {len(grade)} linhas, "
              f"{grade['ticker'].nunique()} papéis")
    else:
        grade = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()
        grade.to_csv(caminho_grade, index=False)
    # Fase 4: o ranking por cima da grade, com o diagnóstico e a legenda no mesmo arquivo.
    rank = monta_ranking(grade, min_episodios=config.RANK_MIN_EPISODIOS)
    caminho = out / "rank_protecao.xlsx"
    with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
        rank.to_excel(writer, sheet_name="ranking", index=False)
        # O ranking que NÃO esconde quem não tem gatilho: todos os papéis, numerados, com o
        # menos pior no lugar do melhor para quem não supera a própria taxa-base.
        ranking_por_papel(grade, min_episodios=config.RANK_MIN_EPISODIOS).to_excel(
            writer, sheet_name="por_papel", index=False)
        # A lista que a aplicação consulta: TODOS os setups acima da taxa-base, papel a papel,
        # mais a menos pior de quem não tem nenhum.
        lista_aprovados(grade, min_episodios=config.RANK_MIN_EPISODIOS).to_excel(
            writer, sheet_name="aprovados", index=False)
        # As duas pontas no nível do setup: é a comparação entre elas que diz o que separa quem
        # protege de quem não protege.
        setups = ranking_de_setups(grade, min_episodios=config.RANK_MIN_EPISODIOS)
        setups.head(config.RANK_N_PONTAS).to_excel(writer, sheet_name="top", index=False)
        setups.tail(config.RANK_N_PONTAS).to_excel(writer, sheet_name="bottom", index=False)
        # No modo `--rank` não há diagnóstico novo: o da coleta anterior permanece válido.
        if diagnosticos:
            pd.DataFrame(diagnosticos).to_excel(writer, sheet_name="diagnóstico", index=False)
        pd.DataFrame(RANK_DICIONARIO, columns=["coluna", "descrição"]).to_excel(
            writer, sheet_name="dicionário", index=False)
    if diagnosticos:
        medidos = sum(1 for d in diagnosticos if d.get("medido"))
        print(f"\n  {medidos} de {len(tickers)} papéis medidos, {len(grade)} linhas")
        print(f"Grade salva em {caminho_grade}")
    print(f"  {len(rank)} papéis no ranking (piso de {config.RANK_MIN_EPISODIOS} episódios)")
    print(f"Ranking salvo em {caminho}")


if __name__ == "__main__":
    # Executar a coleta quando chamado como script.
    main()
