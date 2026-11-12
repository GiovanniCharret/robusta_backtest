"""
Faixa extrema: os percentis de 2,5% e 5% da distância até a média, medidos POR DIA.

Por que este módulo existe: o achado W (12/10/2026) mostrou que a proteção por episódio, que a tela
de gatilhos publica, é em grande parte efeito mecânico da contagem — séries de preços sem memória
já devolvem 75% a 80%. O que sobrou depois do controle foi um **indício**, medido de outra forma:

- contando **dias**, e não episódios (nessa medida o placebo fica perto de zero);
- nos cortes mais **fundos**: quanto mais extremo o afastamento, maior o excesso sobre a taxa-base
  (+4,2 pontos em 20 pregões e +7,3 em 45 no percentil de 2,5%, juntando 59 papéis), com o
  percentil de 30% em zero, como controle.

É indício, não achado: contra o placebo conjunto por data, só um de seis testes passa de 5%. A
terceira versão da tela publica esse indício com esse nome, e este módulo produz o que ela lê.

Duas tabelas saem daqui, por papel:

1. **cortes** — para cada janela, o limiar dos percentis de 2,5% e 5% medido sobre a história
   completa. É o que a aplicação compara com o fechamento de hoje (ela não recalcula corte: com a
   história curta que baixa, o corte da GGBR4 com janela 200 trocava de sinal).
2. **medidas** — para cada percentil e horizonte, a frequência de retorno seguinte positivo nos dias
   acionados (validação encadeada, corte só do treino), a taxa-base do próprio papel e um limite
   inferior.

Sobre o limite inferior: dias seguidos no mesmo afastamento não são observações independentes,
então o intervalo usa como tamanho de amostra o **número de episódios**, e não o de dias. Atenção à
diferença em relação à medida antiga: lá o episódio decidia o PESO de cada observação (e daí vinha o
viés); aqui a frequência é a dos dias, sem peso nenhum por episódio, e o episódio só diz quantas
observações independentes existem. O resultado é um intervalo mais largo, que é o honesto.

Uso, a partir da raiz do projeto:

    $env:PYTHONPATH="src"; uv run python -m robusta_ml.faixa_extrema
"""

import sys                                                  # saída única para a barra de andamento
from datetime import datetime                               # carimbo da exportação
from pathlib import Path                                    # caminhos

import numpy as np                                          # quantis e contagens
import pandas as pd                                         # tabelas
from tqdm import tqdm                                       # barra de andamento dos downloads

from robusta_ml import config                               # fonte única dos parâmetros
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.target import add_forward_returns           # alvos ret_{h}d
from robusta_ml.features_mma import build_features          # distância até a média
from robusta_ml.extremos import add_dist_zscore             # distância ÷ desvio-padrão móvel
from robusta_ml.qualidade_dados import (apara_inicio,       # corta a cabeça anterior à listagem
                                        avalia_qualidade_por_divisao)   # peneira por época
from robusta_ml.sweep_decis import (agrupa_episodios,       # dias contíguos = um episódio
                                    divide_por_janela_calendario,       # treino e teste por data
                                    _limite_inferior_proporcao)         # limite inferior exato
from robusta_ml.exporta_setups import _commit_atual, _arvore_suja       # carimbo de proveniência
from robusta_ml.rank_protecao import carrega_tickers        # a lista de papéis líquidos


def cortes_faixa_extrema(prices, janelas, percentis, vol_lag, slope_lag, min_escores=500):
    """
    Calcula, por janela e por percentil, o limiar da faixa extrema sobre a história completa.

    Por que existe: a aplicação precisa saber se o fechamento de HOJE caiu abaixo do percentil de
    2,5% ou de 5% de cada janela, e para isso precisa do limiar. Ele é medido aqui, com a história
    inteira, porque a aplicação baixa só o necessário para o escore do dia — e um quantil de 2,5%
    estimado em dois anos de pregões sairia de uma dúzia de observações.

    Usar toda a história até hoje para definir o limiar de hoje não olha para frente; é o correto
    para operar. Na medição (função `mede_faixa_extrema`) o corte vem só do treino de cada divisão.

    Entrada: prices (OHLCV já aparado), janelas, percentis (frações, como 0.025), vol_lag,
    slope_lag, min_escores (piso de escores para o quantil ser confiável).
    Fase 1: construir a distância e o escore padronizado de todas as janelas de uma vez.
    Fase 2: por janela, exigir o piso de escores; abaixo dele, corte ausente.
    Fase 3: o quantil de cada percentil pedido.
    Saída: DataFrame com uma linha por (janela, percentil): corte e quantos escores o sustentam.
    """
    # Fase 1: uma construção só para todas as janelas.
    df, _feats = build_features(prices.copy(), list(janelas), [0.0], [1], slope_lag)
    df = add_dist_zscore(df, list(janelas), vol_lag)
    linhas = []
    for w in janelas:
        # Os escores existentes desta janela (o aquecimento da média e do desvio sai no dropna).
        z = df[f"mma_dist_z_w{w}"].dropna().to_numpy()
        for q in percentis:
            # Fase 2: sem escores bastantes, o corte fica ausente em vez de sair de poucos pontos.
            # Fase 3: o quantil do percentil pedido, sobre tudo que existe.
            corte = float(np.quantile(z, q)) if len(z) >= min_escores else float("nan")
            linhas.append({"janela": int(w), "percentil": float(q), "corte": corte,
                           "n_escores": int(len(z))})
    # Saída: uma linha por (janela, percentil).
    return pd.DataFrame(linhas)


def mede_faixa_extrema(prices, janelas, horizontes, percentis, divisoes, vol_lag, slope_lag,
                       min_treino=300, por_janela=False):
    """
    Mede, por percentil e horizonte, a frequência de retorno positivo nos DIAS da faixa extrema.

    Por que existe: é a medida que sobreviveu ao controle do achado W. Ela conta dias, e não
    episódios — em preços sem memória ela fica na taxa-base, então o que mostrar acima disso não é
    efeito da contagem. A disciplina é a de sempre: cada divisão usa o corte do próprio treino.

    O número de um papel é a média entre as janelas, porque o teste conjunto que sustenta o indício
    foi feito assim (nove janelas fixadas antes) e não existe janela vencedora a destacar.

    Desde 19/10/2026 a função também pode devolver a medida de CADA janela (`por_janela=True`): a
    tela passou a mostrar em quais médias o papel está no extremo, e o usuário pediu que a
    frequência da linha fosse a dessas médias, e não a média das nove.

    Entrada: prices (OHLCV já aparado), janelas, horizontes, percentis, divisoes (pares de datas da
    validação encadeada, já filtrados pela peneira de qualidade), vol_lag, slope_lag, min_treino
    (linhas mínimas de treino para uma divisão valer), por_janela (devolver também a medida de cada
    janela).
    Fase 1: construir escores e retornos futuros uma vez.
    Fase 2: por janela e horizonte, percorrer as divisões, cortando pelo treino de cada uma.
    Fase 3: por percentil, juntar os dias acionados do teste e medir frequência, taxa-base e
            episódios (estes só como tamanho de amostra).
    Fase 4: tirar a média entre as janelas e calcular o limite inferior.
    Saída: DataFrame com uma linha por (percentil, horizonte); com `por_janela`, uma tupla com ele e
    um segundo DataFrame com uma linha por (percentil, horizonte, janela).
    """
    # Fase 1: escores de todas as janelas e retornos de todos os horizontes, numa construção só.
    df, _feats = build_features(prices.copy(), list(janelas), [0.0], [1], slope_lag)
    df = add_dist_zscore(df, list(janelas), vol_lag)
    df = add_forward_returns(df, list(horizontes))
    # Acumulador: para cada (percentil, horizonte), uma lista com o resultado de cada janela.
    parciais = {(q, h): [] for q in percentis for h in horizontes}
    for w in janelas:
        for h in horizontes:
            # Só as duas colunas necessárias, sem aquecimento nem cauda sem retorno futuro.
            d = df[[f"mma_dist_z_w{w}", f"ret_{h}d"]].dropna()
            z, y = d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()
            # Dias acionados de cada percentil, e os dias de teste, divisão a divisão.
            marcados, teste = {q: [] for q in percentis}, []
            # Fase 2: cada divisão com o corte do PRÓPRIO treino, embargo igual ao horizonte.
            for inicio, fim in divisoes:
                tr, te = divide_por_janela_calendario(d.index, inicio, fim, embargo=h)
                # Divisão sem treino bastante ou sem teste não entra.
                if len(tr) < min_treino or len(te) == 0:
                    continue
                for q in percentis:
                    marcados[q].append(te[z[te] <= np.quantile(z[tr], q)])
                teste.append(te)
            # Nenhuma divisão utilizável nesta combinação.
            if not teste:
                continue
            te_uni = np.concatenate(teste)
            # A taxa-base: dias QUAISQUER do mesmo teste com retorno seguinte positivo.
            base = float((y[te_uni] > 0).mean())
            # Fase 3: um resultado por percentil.
            for q in percentis:
                dias = np.sort(np.concatenate(marcados[q]))
                # Sem dia acionado não há o que medir.
                if len(dias) == 0:
                    continue
                parciais[(q, h)].append({
                    "janela": int(w),
                    "freq": float((y[dias] > 0).mean()), "base": base, "dias": len(dias),
                    # Episódios entram só como contagem de observações independentes.
                    "episodios": len(agrupa_episodios(dias, h)), "divisoes": len(teste),
                    "inicio": d.index[te_uni.min()], "fim": d.index[te_uni.max()]})
    linhas = []
    # Fase 4: a média entre as janelas e o limite inferior.
    for (q, h), lista in parciais.items():
        # Combinação sem medida em janela nenhuma fica de fora.
        if not lista:
            continue
        p = pd.DataFrame(lista)
        freq = float(p["freq"].mean())
        episodios = int(round(p["episodios"].median()))
        # O limite inferior trata cada episódio como uma observação com a frequência medida nos
        # dias: é o intervalo exato para uma proporção, com o tamanho de amostra honesto.
        lim_inf = _limite_inferior_proporcao(int(round(freq * episodios)), episodios)
        linhas.append({"percentil": float(q), "horizonte": int(h), "freq_dias": freq,
                       "lim_inf": float(lim_inf), "taxa_base": float(p["base"].mean()),
                       "dias": int(round(p["dias"].median())), "episodios": episodios,
                       "janelas_medidas": int(len(p)), "divisoes_usadas": int(p["divisoes"].max()),
                       "inicio_medido": str(p["inicio"].min().date()),
                       "fim_medido": str(p["fim"].max().date())})
    agregado = pd.DataFrame(linhas)
    if not por_janela:
        # Saída: uma linha por (percentil, horizonte).
        return agregado
    # A medida de cada janela, com os mesmos nomes de coluna do agregado.
    detalhe = [{"percentil": float(q), "horizonte": int(h), "janela": r["janela"],
                "freq_dias": r["freq"], "taxa_base": r["base"], "dias": int(r["dias"]),
                "episodios": int(r["episodios"]), "divisoes_usadas": int(r["divisoes"]),
                "inicio_medido": str(r["inicio"].date()), "fim_medido": str(r["fim"].date())}
               for (q, h), lista in parciais.items() for r in lista]
    # Saída: o agregado e o detalhe por janela.
    return agregado, pd.DataFrame(detalhe)


def texto_proveniencia(n_papeis, n_cortes, commit, sujo, quando):
    """
    O texto que acompanha os dois arquivos exportados, dizendo de onde vieram e o que valem.

    Por que existe: os dois repositórios são sincronizados à mão, e nada automático avisa quando um
    lado avança sem o outro. Este texto também carrega, junto dos números, o aviso de que eles são
    um indício — para o aviso não depender de alguém lembrar de ler o plano do laboratório.

    Entrada: n_papeis, n_cortes (linhas com corte medido), commit, sujo (havia alterações não
    commitadas), quando (datetime da exportação).
    Saída: string com o texto completo.
    """
    linhas = [
        "# Proveniência da faixa extrema",
        "",
        "**Arquivos gerados. Não edite à mão.**",
        "",
        "`faixa_extrema_cortes.csv` e `faixa_extrema_medidas.csv` são produzidos por",
        "`robusta_ml.faixa_extrema`, no repositório do laboratório (`rebuild_robusta_backtests`).",
        "",
        f"| exportado em | {quando:%d/%m/%Y às %H:%M} |",
        "|---|---|",
        f"| commit do laboratório | `{commit}` |",
        f"| árvore de trabalho | {'**com alterações não commitadas**' if sujo else 'limpa'} |",
        f"| papéis | {n_papeis} |",
        f"| cortes medidos | {n_cortes} |",
        "",
        "## O que os números significam",
        "",
        f"- janelas: {', '.join(str(w) for w in config.FAIXA_EXTREMA_JANELAS)} pregões;",
        "- percentis: 2,5% e 5% da distância até a média dividida pelo desvio-padrão móvel de",
        f"  {config.EXTREMOS_VOL_LAG} pregões do próprio papel;",
        "- `corte`: o limiar de cada (janela, percentil) sobre a história completa — é o que a",
        "  aplicação compara com o fechamento do dia;",
        "- `freq_dias`: fração dos DIAS acionados com retorno seguinte positivo, na validação",
        "  encadeada, média entre as janelas. Conta dias, não episódios;",
        "- `lim_inf`: limite inferior exato de 95% dessa fração, usando o número de episódios como",
        "  tamanho de amostra, porque dias seguidos não são independentes;",
        "- `faixa_extrema_por_janela.csv`: a mesma medida janela a janela. A tela exibe a média das",
        "  janelas em que o papel está no extremo HOJE — cada uma vem de poucos episódios.",
        "",
        "## O que isto vale",
        "",
        "**É um indício, não um achado.** Juntando 59 papéis, o excesso sobre a taxa-base no",
        "percentil de 2,5% é de +4,2 pontos em 20 pregões e +7,3 em 45, com o percentil de 30% em",
        "zero como controle. Contra o placebo conjunto por data, só um de seis testes passa de 5%.",
        "Papel a papel, o efeito não é detectável.",
        "",
        "## Como atualizar",
        "",
        "```powershell",
        '$env:PYTHONPATH="src"; uv run python -m robusta_ml.faixa_extrema',
        "```",
        "",
    ]
    return "\n".join(linhas)


def main() -> None:
    """
    Invólucro de entrada e saída: mede todos os papéis e grava as duas tabelas no repositório irmão.

    Fase 1: a lista de papéis vem da planilha de papéis líquidos do laboratório.
    Fase 2: por papel, baixar a história completa, aparar, peneirar por época, medir e cortar.
    Fase 3: gravar os dois arquivos e a proveniência.
    """
    raiz = Path(__file__).resolve().parents[2]
    destino = raiz.parent / "charretia_previsor_movimentos_b3" / "estudo"
    # Fase 1: a lista de papéis líquidos do laboratório — a mesma planilha que a triagem copia.
    tickers = carrega_tickers()
    janelas, percentis = config.FAIXA_EXTREMA_JANELAS, config.FAIXA_EXTREMA_PERCENTIS
    print(f"FAIXA EXTREMA — {len(tickers)} papéis, janelas {janelas}")
    print(f"  percentis {[100 * q for q in percentis]}%, horizontes {config.FAIXA_EXTREMA_HORIZONTES}")
    cortes, medidas, detalhes = [], [], []
    # Fase 2: um papel por vez; falha isolada não derruba os demais.
    barra = tqdm(tickers, desc="papéis", unit="papel", ncols=78, file=sys.stdout)
    for t in barra:
        try:
            prices = apara_inicio(load_prices(f"{t}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD))
        except Exception as erro:
            barra.write(f"  ERRO {t:<8} {erro}")
            continue
        # A peneira por época decide quais divisões entram na medição.
        qual = avalia_qualidade_por_divisao(prices, config.SETUP_DIVISOES)
        divisoes = [(r["inicio"], r["fim"]) for r in qual if r["aprovado"]]
        c = cortes_faixa_extrema(prices, janelas, percentis, config.EXTREMOS_VOL_LAG,
                                 config.SLOPE_LAG, config.CORTE_MIN_ESCORES)
        c.insert(0, "ticker", t)
        cortes.append(c)
        # Papel sem divisão aprovada fica com corte e sem medida — a página diz isso.
        if divisoes:
            m, por_janela = mede_faixa_extrema(prices, janelas, config.FAIXA_EXTREMA_HORIZONTES,
                                               percentis, divisoes, config.EXTREMOS_VOL_LAG,
                                               config.SLOPE_LAG, por_janela=True)
            por_janela.insert(0, "ticker", t)
            detalhes.append(por_janela)
            m.insert(0, "ticker", t)
            medidas.append(m)
    barra.close()
    # Fase 3: os dois arquivos e a proveniência.
    cortes = pd.concat(cortes, ignore_index=True).dropna(subset=["corte"])
    medidas = pd.concat(medidas, ignore_index=True)
    # Contagens e horizontes como inteiros: juntar papéis de formatos diferentes os deixa decimais.
    inteiras = ["horizonte", "dias", "episodios", "janelas_medidas", "divisoes_usadas"]
    medidas[inteiras] = medidas[inteiras].astype(int)
    destino.mkdir(parents=True, exist_ok=True)
    cortes.to_csv(destino / "faixa_extrema_cortes.csv", index=False, lineterminator="\n")
    medidas.to_csv(destino / "faixa_extrema_medidas.csv", index=False, lineterminator="\n")
    # O detalhe por janela: é dele que sai a frequência exibida na tela.
    detalhes = pd.concat(detalhes, ignore_index=True)
    # Contagens, janelas e horizontes como inteiros, pelo mesmo motivo do agregado.
    inteiras_detalhe = ["horizonte", "janela", "dias", "episodios", "divisoes_usadas"]
    detalhes[inteiras_detalhe] = detalhes[inteiras_detalhe].astype(int)
    detalhes.to_csv(destino / "faixa_extrema_por_janela.csv", index=False, lineterminator="\n")
    (destino / "PROVENIENCIA_FAIXA_EXTREMA.md").write_text(
        texto_proveniencia(cortes["ticker"].nunique(), len(cortes), _commit_atual(),
                           _arvore_suja(), datetime.now()), encoding="utf-8", newline="\n")
    print(f"\n  {cortes['ticker'].nunique()} papéis com corte, {medidas['ticker'].nunique()} com medida")
    print(f"Gravado em {destino}")


if __name__ == "__main__":
    main()
