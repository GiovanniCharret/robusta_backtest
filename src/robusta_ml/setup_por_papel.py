"""
Busca do SETUP (janela x horizonte) de um papel, com a escolha separada da avaliação.

Por que este módulo existe: até aqui o projeto usava um par único — janela 90, horizonte 45 —
para todos os papéis, herdado da tela de publicação. A premissa nova do usuário é que cada papel
tem o seu próprio setup, e que acompanhar a SANB11 com (90, 45) quando existe combinação melhor é
desperdício. A premissa é testável, mas é fácil de testar errado: varrer 198 janelas x 7 horizontes
e reportar a melhor produz um número bonito até em dados aleatórios, porque o máximo de 1.386
medidas ruidosas é grande por construção. Foi exatamente isso que a varredura de 22/08/2026
concluiu ao ver os picos pularem de papel para papel.

A saída honesta é separar as duas coisas: a janela é escolhida pelo gradiente medido no **treino**,
e o número que vale é o que essa janela produziu no **teste**, sem retoque. As três referências ao
lado (a janela 90 em uso hoje, a mediana de todas as janelas, e o máximo do teste) dizem se a
escolha ganhou alguma coisa e quanto dela seria sorte.

Segunda mudança de premissa: os horizontes curtos (1 a 10 pregões) entram na varredura. Eles vinham
sendo descartados como reversão de curtíssimo prazo ligada à microestrutura do mercado — um
fenômeno diferente do afastamento estrutural. Passaram a interessar, e sem eles as janelas curtas
seriam medidas apenas contra retornos de 45 e 90 pregões, um descasamento de escala que garantiria
o resultado antes de medir.

Este módulo é o invólucro de entrada e saída: baixa o papel, chama as duas funções puras de
`sweep_decis` (`sweep_gradiente` e `melhor_setup`, ambas testadas offline) e grava a planilha.
Não há lógica de análise aqui — por isso não tem arquivo de teste próprio, como `run_mma_ml.main`.
"""

import sys                                                  # papel pela linha de comando
from pathlib import Path                                    # caminho de saída
import pandas as pd                                         # tabelas do relatório
import matplotlib                                           # backend sem display
matplotlib.use("Agg")                                       # renderiza direto para arquivo
import matplotlib.pyplot as plt                             # painéis da troca proteção x episódios
from robusta_ml import config                               # fonte única dos parâmetros
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.qualidade_dados import (apara_inicio,
                                        avalia_qualidade_por_divisao)  # peneira
from robusta_ml.sweep_decis import (sweep_gradiente, sweep_gradiente_encadeado,
                                    melhor_setup, setup_mais_protegido)   # as funções puras


# Legenda das colunas da aba `protecao` — o critério em vigor (o do Achado O).
PROTECAO_DICIONARIO = [
    ("horizonte", "Horizonte do retorno futuro, em pregões."),
    ("janela", "A janela da média móvel aritmética escolhida: entre os setups que passam da barra "
               "de proteção, a que reúne MAIS episódios independentes."),
    ("episodios_decil0", "Episódios independentes do decil mais afastado para baixo, dentro do "
                         "teste. Dias separados por menos que o horizonte contam como um só. É o "
                         "número de observações honesto, e o critério de desempate da escolha."),
    ("episodios_positivos", "Destes, quantos terminaram com retorno médio positivo."),
    ("prot_episodios", "A proporção: episodios_positivos ÷ episodios_decil0. É a PROTEÇÃO — com "
                       "que frequência o evento não virou negativo."),
    ("prot_lo", "Limite inferior do intervalo de confiança exato (Clopper-Pearson) de 95% dessa "
                "proporção. É o número que decide, e não a proporção crua: dois acertos em dois "
                "episódios parecem 100% e valem 16%."),
    ("freq_pos_base", "A TAXA-BASE: em que fração dos dias QUAISQUER do teste o retorno futuro "
                      "saiu positivo, sem condicionar em nada. A barra de aprovação é a maior "
                      "entre 0,5 e esta taxa — proteger menos que ela é proteger menos que não "
                      "fazer nada."),
    ("excesso_decil0", "Retorno médio do decil extremo menos o retorno médio de todo o teste. "
                       "Leitura lateral: sob este critério o tamanho do efeito NÃO decide nada."),
    ("grad_test", "Gradiente dos decis fora da amostra, no setup escolhido. Também leitura lateral, "
                  "trazido para comparar com o critério anterior."),
    ("n_decil0", "Dias do decil extremo dentro do teste (a amostra bruta, antes de agrupar em "
                 "episódios)."),
    ("n_aprovados", "Quantas das 198 janelas passaram da barra neste horizonte."),
    ("n_divisoes / episodios_por_divisao / positivos_por_divisao",
     "Só nas abas encadeadas: quantas divisões entraram, e quantos episódios e quantos "
     "acertos cada uma contribuiu, em ordem cronológica. É a leitura que responde se o "
     "efeito atravessa as épocas ou vive só na mais recente."),
]

# Legenda das colunas da aba `varredura` — a tabela completa, uma linha por janela e horizonte.
VARREDURA_DICIONARIO = [
    ("window / horizonte", "A combinação medida. São 198 janelas x 7 horizontes."),
    ("grad_train / grad_test", "Gradiente dos decis dentro e fora da amostra: correlação de postos "
                               "entre o índice do decil e o retorno futuro médio, com o sinal "
                               "invertido para que positivo signifique que o decil mais afastado "
                               "para baixo rende mais."),
    ("n_train / n_test", "Dias em cada conjunto, após remover aquecimento e cauda sem retorno."),
    ("excesso_decil0 / n_decil0", "Excesso do decil extremo sobre a média do teste, e em quantos "
                                  "dias ele foi medido."),
    ("episodios_decil0 / episodios_decil0_train", "Episódios independentes do decil extremo em "
                                                  "cada conjunto. O do treino é a peneira do "
                                                  "critério anterior; o do teste é o desempate "
                                                  "do critério atual."),
    ("ic_lo / ic_hi", "Intervalo de confiança da MÉDIA do decil extremo, por bootstrap de blocos. "
                      "Preenchido apenas nas janelas que a busca elegeu — o bootstrap é caro e "
                      "nada na seleção depende dele. Vazio significa não calculado, ou amostra "
                      "que não comporta três blocos."),
    ("episodios_positivos / prot_episodios / prot_lo / freq_pos_base",
     "As medidas de proteção, descritas na legenda da aba `protecao`."),
]


# Legenda das colunas da aba `escolha` (convenção do projeto: documentar toda coluna de saída).
SETUP_DICIONARIO = [
    ("horizonte", "Horizonte do retorno futuro, em pregões. Cada um é uma decisão independente: "
                  "a janela escolhida pode mudar conforme o horizonte."),
    ("janela_treino", "A janela da média móvel aritmética escolhida — a de maior gradiente dos "
                      "decis DENTRO DO TREINO. É o único critério de seleção, e ele nunca olha "
                      "o conjunto de teste."),
    ("grad_train", "O gradiente dessa janela no treino, que motivou a escolha."),
    ("grad_test", "O gradiente da MESMA janela fora da amostra. É o número que vale. Se ele não "
                  "acompanhar o do treino, o pico do treino era ruído."),
    ("excesso_decil0", "Retorno médio do decil mais afastado para baixo MENOS o retorno médio de "
                       "todo o teste, no setup escolhido."),
    ("n_decil0", "Dias do decil mais afastado para baixo dentro do teste."),
    ("episodios_decil0", "Quantos EPISÓDIOS independentes esses dias formam. Dias separados por "
                         "menos que o horizonte contam como um só, porque seus retornos futuros se "
                         "sobrepõem. É o número honesto de observações."),
    ("ic_lo / ic_hi", "Intervalo de confiança de 95% da média do decil extremo, por bootstrap de "
                      "blocos. Vazio quando a amostra não comporta três blocos — ausência de "
                      "intervalo, que é a informação honesta, e não um intervalo estreito falso."),
    ("janela_referencia / grad_test_referencia / excesso_referencia",
     "A janela em uso hoje na tela (90) e o que ela produziu no mesmo teste. É a comparação que "
     "responde à pergunta sobre ter havido ganho."),
    ("grad_test_mediana", "Gradiente mediano de TODAS as janelas no teste — o que se conseguiria "
                          "sem escolher nada. Ganho sobre isso é o que a busca precisa entregar."),
    ("melhor_janela_teste / melhor_grad_teste",
     "A janela que teria sido escolhida olhando a resposta. Entra como TETO DO SUPERAJUSTE, para "
     "dimensionar quanto da diferença é escolha e quanto é sorte. Nunca é afirmação."),
    ("n_candidatas", "Quantas janelas sobreviveram à peneira de episódios mínimos no treino."),
]


def _painel(tab, prot, horizontes, ticker, subtitulo, png):
    """
    Um painel por horizonte com a troca entre proteger e ter amostra.

    Por que existe como função: o mesmo desenho serve à varredura de uma divisão e à encadeada, e
    duplicar setenta linhas de matplotlib garantiria que as duas figuras divergissem na primeira
    correção. Entrada: a tabela varrida, a tabela de escolhas, os horizontes, o papel, o subtítulo
    que distingue as duas figuras, e o caminho do arquivo. Saída: o arquivo gravado (sem retorno).

    Fase 1: uma grade de painéis, um por horizonte.
    Fase 2: em cada um, todas as janelas como pontos — altura é a proteção, tamanho é o número de
            episódios, cor separa quem passa da barra, e a linha tracejada é a taxa-base.
    Fase 3: o círculo preto marca a janela escolhida.
    Fase 4: o painel que sobra vira a legenda escrita, para a figura se explicar sozinha.
    """
    # Um painel por horizonte: a troca entre proteger e ter amostra, que é o assunto inteiro.
    # Cada ponto é uma janela; a altura é a proteção, o tamanho é o número de episódios, e a linha
    # tracejada é a taxa-base. Ponto alto e minúsculo = protege muito segundo pouquíssimos eventos.
    fig, eixos = plt.subplots(2, 4, figsize=(19, 8.5), sharex=True)
    for eixo, h in zip(eixos.ravel(), horizontes):
        s = tab[(tab["horizonte"] == h) & tab["prot_lo"].notna()]
        # A barra efetiva deste horizonte: a maior entre a moeda honesta e a taxa-base do papel.
        base = float(s["freq_pos_base"].iloc[0])
        barra = max(0.5, base)
        # Aprovados e reprovados em cores diferentes; o tamanho carrega o número de episódios.
        aprov = s[s["prot_lo"] > barra]
        reprov = s[s["prot_lo"] <= barra]
        eixo.scatter(reprov["window"], 100 * reprov["prot_episodios"],
                     s=3 + 2.2 * reprov["episodios_decil0"], color="#c9ccd1", edgecolor="none")
        eixo.scatter(aprov["window"], 100 * aprov["prot_episodios"],
                     s=3 + 2.2 * aprov["episodios_decil0"], color="#2f6f4f", edgecolor="none",
                     alpha=0.85)
        # A taxa-base: tudo abaixo desta linha protege menos que não fazer nada.
        eixo.axhline(100 * base, color="#b03030", linewidth=1.4, linestyle="--")
        eixo.text(202, 100 * base, f" taxa-base {100*base:.0f}%", color="#b03030",
                  fontsize=8, va="center")
        # A janela escolhida neste horizonte, se houve alguma aprovada.
        linha = prot[prot["horizonte"] == h]
        if len(linha):
            r = linha.iloc[0]
            eixo.scatter([r["janela"]], [100 * r["prot_episodios"]], s=200, facecolor="none",
                         edgecolor="#1a1a1a", linewidth=1.8, zorder=5)
            eixo.annotate(f"janela {int(r['janela'])}\n{int(r['episodios_decil0'])} episódios",
                          (r["janela"], 100 * r["prot_episodios"]), textcoords="offset points",
                          xytext=(8, -28), fontsize=8)
            eixo.set_title(f"horizonte de {h} pregões", fontsize=11)
        else:
            eixo.set_title(f"horizonte de {h} pregões — nenhum aprovado", fontsize=11,
                           color="#b03030")
        eixo.set_ylim(0, 108)
        eixo.set_xlabel("janela da média móvel aritmética")
        eixo.set_ylabel("episódios positivos (%)")
        eixo.grid(alpha=0.25, linewidth=0.6)
    # O painel que sobra vira a legenda escrita, para o gráfico se explicar sozinho.
    sobra = eixos.ravel()[len(horizontes)]
    sobra.axis("off")
    sobra.text(0.0, 0.95, f"{ticker} — proteção contra perda\npor janela e horizonte",
               fontsize=12, va="top", weight="bold")
    sobra.text(0.0, 0.68,
               "cada ponto é uma janela (3 a 200)\n\n"
               "altura = em que fração dos episódios\n"
               "o retorno seguinte saiu positivo\n\n"
               "tamanho = quantos episódios\nindependentes sustentam o ponto\n\n"
               "verde = limite inferior de 95% acima\nda barra (a maior entre 50% e a taxa-base)\n\n"
               "círculo preto = a janela escolhida:\nentre os aprovados, a de mais episódios\n\n"
               "ponto alto e minúsculo protege muito\nsegundo pouquíssimos eventos",
               fontsize=9, va="top", linespacing=1.5)
    fig.suptitle(f"Proteção contra perda no decil mais afastado para baixo — "
                 f"{ticker}, {subtitulo}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(png, dpi=110, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    """
    Entrada e saída da busca: baixa o papel, varre, escolhe, mede o intervalo e grava.

    Por que existe: `sweep_gradiente` e `melhor_setup` são puras (sem rede nem disco) para poderem
    ser testadas offline; este invólucro concentra tudo que toca o mundo externo.

    Fase 1: baixar o papel e anunciar o desenho do teste.
    Fase 2: PRIMEIRA PASSADA — todas as janelas x todos os horizontes, **sem** bootstrap. O
            intervalo de confiança custa milhares de reamostragens por combinação e seria o
            gargalo em 1.386 delas; nesta passada ele não é necessário porque nada aqui depende
            dele (a seleção usa só o treino).
    Fase 3: escolher a janela de cada horizonte pelo gradiente do treino.
    Fase 4: SEGUNDA PASSADA — só as janelas escolhidas mais a de referência, agora **com**
            bootstrap, e enxertar os intervalos na tabela. São poucas dezenas de combinações.
    Fase 5: refazer a escolha sobre a tabela já com intervalos, imprimir e gravar.
    """
    # Fase 1: diretório de saída e download.
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    # O papel vem da linha de comando quando informado; senão, o padrão da configuração.
    # Existe para replicar o estudo em outro papel sem editar o arquivo de configuracao,
    # que é a fonte de verdade e nao deve mudar a cada rodada exploratoria.
    ticker = sys.argv[1] if len(sys.argv) > 1 else config.SETUP_TICKER
    janelas = config.SWEEP_DECIS_WINDOWS
    horizontes = config.SETUP_HORIZONS
    print(f"BUSCA DO SETUP POR PAPEL — {ticker}")
    print(f"  {len(janelas)} janelas ({janelas[0]} a {janelas[-1]}) x {len(horizontes)} horizontes "
          f"= {len(janelas) * len(horizontes)} combinações")
    print(f"  escolha pelo gradiente no TREINO; relato do TESTE a partir de "
          f"{config.EXTREMOS_INICIO_TESTE}")
    print(f"  peneira: no mínimo {config.SETUP_MIN_EPISODIOS_TREINO} episódios independentes no "
          f"treino para a janela entrar na disputa")
    prices = load_prices(f"{ticker}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD)
    print(f"  {len(prices)} pregões baixados ({prices.index[0].date()} a {prices.index[-1].date()})")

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


    # Fase 2: varredura completa, sem intervalo de confiança.
    print("\n  varrendo...", flush=True)
    tab = sweep_gradiente(prices, janelas, horizontes, config.SLOPE_LAG, config.EXTREMOS_VOL_LAG,
                          config.EXTREMOS_N_FAIXAS, config.TEST_FRAC,
                          config.EXTREMOS_INICIO_TESTE, n_boot=0)
    print(f"  {len(tab)} combinações medidas")

    # Fase 3: escolha preliminar, só para saber quais janelas merecem o bootstrap.
    esc = melhor_setup(tab, config.SETUP_JANELA_REFERENCIA, config.SETUP_MIN_EPISODIOS_TREINO)
    # Janelas escolhidas mais a de referência — as únicas cujo intervalo será calculado.
    alvo = sorted(set(esc["janela_treino"].tolist()) | {config.SETUP_JANELA_REFERENCIA})
    print(f"  janelas escolhidas: {alvo} — medindo o intervalo de confiança destas")

    # Fase 4: segunda passada, agora com bootstrap, só nas janelas que importam.
    tab_ic = sweep_gradiente(prices, alvo, horizontes, config.SLOPE_LAG, config.EXTREMOS_VOL_LAG,
                             config.EXTREMOS_N_FAIXAS, config.TEST_FRAC,
                             config.EXTREMOS_INICIO_TESTE,
                             n_boot=config.EXTREMOS_N_BOOT, semente=config.EXTREMOS_SEMENTE)
    # Enxertar os intervalos na tabela grande, casando por (janela, horizonte).
    tab = tab.set_index(["window", "horizonte"])
    tab.update(tab_ic.set_index(["window", "horizonte"])[["ic_lo", "ic_hi"]])
    tab = tab.reset_index()

    # Fase 5: escolha definitiva, já com os intervalos preenchidos.
    esc = melhor_setup(tab, config.SETUP_JANELA_REFERENCIA, config.SETUP_MIN_EPISODIOS_TREINO)

    # O quadro que responde à pergunta, um horizonte por linha.
    print("\n" + "=" * 100)
    print("ESCOLHA NO TREINO, RESULTADO NO TESTE")
    print(f"{'horiz':>6} {'janela':>7} {'grad treino':>12} {'grad teste':>11} {'excesso':>9} "
          f"{'episodios':>10} {'w90 teste':>10} {'mediana':>9}  teto do superajuste")
    for _, r in esc.iterrows():
        # O teto vai como texto (janela e gradiente) para caber numa coluna só.
        teto = f"w{int(r['melhor_janela_teste'])} {r['melhor_grad_teste']:.3f}"
        print(f"{int(r['horizonte']):>6} {int(r['janela_treino']):>7} {r['grad_train']:>12.3f} "
              f"{r['grad_test']:>11.3f} {100 * r['excesso_decil0']:>8.2f}% "
              f"{int(r['episodios_decil0']):>10} {r['grad_test_referencia']:>10.3f} "
              f"{r['grad_test_mediana']:>9.3f}  {teto}")

    # O veredito em uma linha: a escolha bateu a referência em quantos horizontes?
    ganhou = int((esc["grad_test"] > esc["grad_test_referencia"]).sum())
    acima_mediana = int((esc["grad_test"] > esc["grad_test_mediana"]).sum())
    print(f"\n  a janela escolhida no treino superou a janela 90 em {ganhou}/{len(esc)} horizontes")
    print(f"  e superou a mediana de todas as janelas em {acima_mediana}/{len(esc)} horizontes")

    # Episódios contra tamanho do efeito — a pergunta sobre muitos episódios medianos versus poucos
    # episódios grandes, respondida sobre a varredura inteira.
    print("\n" + "=" * 100)
    print("EPISÓDIOS INDEPENDENTES CONTRA TAMANHO DO EFEITO (todas as combinações, no teste)")
    v = tab.dropna(subset=["excesso_decil0"]).copy()
    v["faixa_ep"] = pd.cut(v["episodios_decil0"], [-1, 2, 5, 10, 20, 10_000],
                           labels=["1-2", "3-5", "6-10", "11-20", "21+"])
    resumo = v.groupby("faixa_ep", observed=True).agg(
        combinacoes=("excesso_decil0", "size"),
        excesso_medio=("excesso_decil0", "mean"),
        grad_teste_medio=("grad_test", "mean"),
        pct_positivo=("excesso_decil0", lambda x: float((x > 0).mean())))
    print(f"{'episodios':>10} {'combinacoes':>12} {'excesso medio':>14} {'grad. teste':>12} "
          f"{'% positivo':>11}")
    for faixa, r in resumo.iterrows():
        print(f"{str(faixa):>10} {int(r['combinacoes']):>12} {100 * r['excesso_medio']:>13.2f}% "
              f"{r['grad_teste_medio']:>12.3f} {100 * r['pct_positivo']:>10.1f}%")

    # ---------------------------------------------------------------------------------------
    # CRITÉRIO 2 — proteção contra perda, com o máximo de episódios (30/08/2026)
    # ---------------------------------------------------------------------------------------
    # A inversão pedida pelo usuário: não interessa o tamanho do excesso, interessa a confiança de
    # que o evento não vira negativo; e entre os setups que passam dessa barra vence o que reúne
    # mais episódios independentes, porque é ele que comporta receber um segundo parâmetro depois.
    prot = setup_mais_protegido(tab, barra_prot=0.5)
    print()
    print("=" * 100)
    print("SETUP QUE MAIS PROTEGE, COM O MAIOR NÚMERO DE EPISÓDIOS")
    print(f"{'horiz':>6} {'janela':>7} {'episodios':>10} {'positivos':>10} {'protecao':>9} "
          f"{'limite inf':>11} {'taxa-base':>10} {'excesso':>9} {'aprovados':>10}")
    for _, r in prot.iterrows():
        print(f"{int(r['horizonte']):>6} {int(r['janela']):>7} {int(r['episodios_decil0']):>10} "
              f"{int(r['episodios_positivos']):>10} {100 * r['prot_episodios']:>8.1f}% "
              f"{100 * r['prot_lo']:>10.1f}% {100 * r['freq_pos_base']:>9.1f}% "
              f"{100 * r['excesso_decil0']:>8.2f}% {int(r['n_aprovados']):>10}")
    if prot.empty:
        print("  nenhum setup passou da barra de proteção em nenhum horizonte")

    # ---------------------------------------------------------------------------------------
    # VALIDAÇÃO ENCADEADA — o mesmo critério, com o teste multiplicado (30/08/2026)
    # ---------------------------------------------------------------------------------------
    # Uma divisão só usava 21% da série para verificar; cinco divisões sucessivas usam quase quatro
    # vezes mais. Cada uma tem treino acumulado e cortes de decil próprios, então a disciplina
    # anti-vazamento fica mais estrita. É o teste que decide se o achado sobrevive fora da época.
    print()
    print("=" * 100)
    print(f"VALIDAÇÃO ENCADEADA — {len(divisoes)} divisões aprovadas, treino acumulado")
    for inicio, fim in divisoes:
        print(f"    treino até {inicio}  |  teste {inicio} a {fim}")
    print("  varrendo...", flush=True)
    enc = sweep_gradiente_encadeado(prices, janelas, horizontes, config.SLOPE_LAG,
                                    config.EXTREMOS_VOL_LAG, config.EXTREMOS_N_FAIXAS,
                                    divisoes)
    prot_enc = setup_mais_protegido(enc)
    print(f"\n{'horiz':>6} {'janela':>7} {'episodios':>10} {'positivos':>10} {'protecao':>9} "
          f"{'limite inf':>11} {'taxa-base':>10} {'excesso':>9} {'aprovados':>10}  por época")
    for _, r in prot_enc.iterrows():
        # A abertura por época vem da linha correspondente da varredura encadeada.
        linha = enc[(enc["horizonte"] == r["horizonte"]) & (enc["window"] == r["janela"])].iloc[0]
        epoca = f"{linha['positivos_por_divisao']} de {linha['episodios_por_divisao']}"
        print(f"{int(r['horizonte']):>6} {int(r['janela']):>7} {int(r['episodios_decil0']):>10} "
              f"{int(r['episodios_positivos']):>10} {100 * r['prot_episodios']:>8.1f}% "
              f"{100 * r['prot_lo']:>10.1f}% {100 * r['freq_pos_base']:>9.1f}% "
              f"{100 * r['excesso_decil0']:>8.2f}% {int(r['n_aprovados']):>10}  {epoca}")
    if prot_enc.empty:
        print("  nenhum setup passou da barra em nenhum horizonte")
    # O ganho de amostra, que é a razão de ser da validação encadeada.
    print(f"\n  pregões de teste: {int(tab['n_test'].max())} numa divisão só → "
          f"{int(enc['n_test'].max())} somando as divisões")

    # ---------------------------------------------------------------------------------------
    # TREINO MÓVEL — os cortes de 2006 ainda valem em 2026? (30/08/2026)
    # ---------------------------------------------------------------------------------------
    # Mesmas divisões, mesmo teste; só muda de onde vêm os cortes de decil. No acumulado, a régua
    # que lê 2026 ainda carrega a volatilidade de 2008. Aqui cada divisão recalibra usando só os
    # últimos anos. Se a proteção cair, ela dependia de calibração antiga.
    print()
    print("=" * 100)
    print(f"TREINO MÓVEL — janela fixa de {config.SETUP_TREINO_MOVEL} pregões "
          f"(~{config.SETUP_TREINO_MOVEL // 250} anos), mesmas divisões")
    print("  varrendo...", flush=True)
    mov = sweep_gradiente_encadeado(prices, janelas, horizontes, config.SLOPE_LAG,
                                    config.EXTREMOS_VOL_LAG, config.EXTREMOS_N_FAIXAS,
                                    divisoes,
                                    janela_treino=config.SETUP_TREINO_MOVEL)
    prot_mov = setup_mais_protegido(mov)
    # A comparação que interessa: a MESMA janela escolhida no acumulado, relida com cortes móveis.
    # Trocar a janela junto misturaria duas mudanças e não isolaria o efeito da calibração.
    print(f"\n{'horiz':>6} {'janela':>7} {'protecao ac':>12} {'protecao mv':>12} "
          f"{'lim inf ac':>11} {'lim inf mv':>11} {'ep ac':>7} {'ep mv':>7}  escolha do móvel")
    for _, r in prot_enc.iterrows():
        # A linha do móvel para a mesma janela — é a leitura pareada.
        m = mov[(mov["horizonte"] == r["horizonte"]) & (mov["window"] == r["janela"])]
        # A escolha independente do móvel, para ver se ele elegeria outra janela.
        e = prot_mov[prot_mov["horizonte"] == r["horizonte"]]
        alvo = (f"w{int(e.iloc[0]['janela'])} "
                f"({100 * e.iloc[0]['prot_episodios']:.1f}%, "
                f"{int(e.iloc[0]['episodios_decil0'])} ep)") if len(e) else "nenhum aprovado"
        if len(m):
            mm = m.iloc[0]
            print(f"{int(r['horizonte']):>6} {int(r['janela']):>7} "
                  f"{100 * r['prot_episodios']:>11.1f}% {100 * mm['prot_episodios']:>11.1f}% "
                  f"{100 * r['prot_lo']:>10.1f}% {100 * mm['prot_lo']:>10.1f}% "
                  f"{int(r['episodios_decil0']):>7} {int(mm['episodios_decil0']):>7}  {alvo}")
    # O veredito: a proteção sobrevive à recalibração recente?
    pares = [(r, mov[(mov["horizonte"] == r["horizonte"]) & (mov["window"] == r["janela"])])
             for _, r in prot_enc.iterrows()]
    manteve = sum(1 for r, m in pares
                  if len(m) and float(m.iloc[0]["prot_lo"]) > float(m.iloc[0]["freq_pos_base"]))
    print(f"\n  a proteção continua acima da taxa-base com cortes móveis em "
          f"{manteve}/{len(pares)} dos setups escolhidos pelo acumulado")

    # Gravar a planilha. Cada aba de dados tem a sua legenda, na ordem em que as abas aparecem.
    caminho = out / f"setup_por_papel_{ticker}.xlsx"
    legenda = ([("— aba `protecao` —", "")] + PROTECAO_DICIONARIO
               + [("", ""), ("— aba `escolha` —", "")] + SETUP_DICIONARIO
               + [("", ""), ("— aba `varredura` —", "")] + VARREDURA_DICIONARIO)
    with pd.ExcelWriter(caminho, engine="openpyxl") as writer:
        prot.to_excel(writer, sheet_name="protecao", index=False)
        esc.to_excel(writer, sheet_name="escolha", index=False)
        prot_enc.to_excel(writer, sheet_name="protecao_encadeada", index=False)
        tab.to_excel(writer, sheet_name="varredura", index=False)
        prot_mov.to_excel(writer, sheet_name="protecao_movel", index=False)
        enc.to_excel(writer, sheet_name="varredura_encadeada", index=False)
        mov.to_excel(writer, sheet_name="varredura_movel", index=False)
        pd.DataFrame(legenda, columns=["coluna", "descrição"]).to_excel(
            writer, sheet_name="dicionário", index=False)
    print(f"\nPlanilha salva em {caminho}")

    # Duas figuras com o mesmo desenho: a varredura de uma divisão e a encadeada. Ver as duas lado
    # a lado é o que mostra a diferença que a multiplicação da amostra faz.
    for tabela, escolha, subtitulo, nome in (
            (tab, prot, f"uma divisão, teste a partir de {config.EXTREMOS_INICIO_TESTE}",
             f"setup_por_papel_{ticker}.png"),
            (enc, prot_enc, f"validação encadeada, {len(divisoes)} divisões",
             f"setup_por_papel_{ticker}_encadeado.png"),
            (mov, prot_mov, f"treino móvel de {config.SETUP_TREINO_MOVEL} pregões",
             f"setup_por_papel_{ticker}_movel.png")):
        _painel(tabela, escolha, horizontes, ticker, subtitulo, out / nome)
        print(f"Gráfico salvo em {out / nome}")


if __name__ == "__main__":
    # Executar a busca quando chamado como script.
    main()
