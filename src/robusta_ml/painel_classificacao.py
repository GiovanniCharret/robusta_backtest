"""
A regra da v3 lida como classificador: o que a página "painel" de cada papel mostra.

Por que este módulo existe: o usuário estuda `scikit-learn` e quis ler a regra da faixa extrema (v3)
com as métricas que ele conhece — matriz de confusão, precisão, cobertura, acurácia e a curva CAP
(*cumulative accuracy profile*, perfil de acurácia acumulada). A regra não aprende com `fit`, mas
prevê: "sobe" nos dias abaixo do corte, calada nos demais. Isso basta para classificá-la.

**É descrição, não teste.** Nada aqui muda a v3, nenhuma janela é escolhida pelo resultado e não há
valor-p. Cada medida vem ao lado da **faixa do acaso** (o mesmo cálculo em preços sem memória),
porque o achado W mostrou que uma métrica boa sozinha não quer dizer nada.

O cálculo do placebo é caro (cerca de um minuto e meio por papel), então ele mora aqui: o
laboratório mede e exporta, a aplicação só lê.

Uso, a partir da raiz do projeto:

    $env:PYTHONPATH="src"; uv run python -m robusta_ml.painel_classificacao            # destaques do dia
    $env:PYTHONPATH="src"; uv run python -m robusta_ml.painel_classificacao VALE3      # um papel
    $env:PYTHONPATH="src"; uv run python -m robusta_ml.painel_classificacao --todos    # mais de uma hora
    $env:PYTHONPATH="src"; uv run python -m robusta_ml.painel_classificacao --faltantes

Os destaques vêm de `saida/estado.json` do repositório irmão: rode `gerar_extremos.py` antes, para a
lista ser a de hoje, e depois, para as páginas saírem com a medida nova.
"""

import json                                                 # um arquivo por papel
import sys                                                  # argumentos e saída da barra
from datetime import datetime                               # carimbo da exportação
from pathlib import Path                                    # caminhos

import numpy as np                                          # quantis e posições
import pandas as pd                                         # séries de preço
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)   # as métricas de classificação
from tqdm import tqdm                                       # barra de andamento

from robusta_ml import config                               # fonte única dos parâmetros
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.exporta_setups import _commit_atual, _arvore_suja       # carimbo de proveniência
from robusta_ml.qualidade_dados import (apara_inicio,       # corta a cabeça anterior à listagem
                                        avalia_qualidade_por_divisao)   # peneira por época
from robusta_ml.rank_protecao import carrega_tickers        # a lista de papéis líquidos
from robusta_ml.sweep_decis import (agrupa_episodios,       # dias contíguos = um episódio
                                    divide_por_janela_calendario)       # treino e teste por data

# Onde a curva CAP é lida: passo fino nos 10% mais afastados, que é a zona da v3, e de 1% no resto.
GRADE = np.concatenate([np.linspace(0, 0.1, 21), np.linspace(0.11, 1, 90)])


def escores(close, janelas, vol_lag):
    """
    A distância até a média dividida pelo desvio-padrão móvel dela, para várias janelas.

    Por que existe: o placebo refaz os escores centenas de vezes por papel, e `build_features`
    calcula também gatilhos que aqui ninguém lê. A conta é a mesma — há teste que compara as duas.

    Entrada: close (Series de fechamento), janelas, vol_lag (janela do desvio-padrão móvel).
    Fase 1: a distância relativa até a média móvel.
    Fase 2: dividir pelo desvio-padrão móvel da própria distância.
    Saída: dict de janela para Series de escore.
    """
    saida = {}
    for w in janelas:
        # Fase 1: quanto o fechamento está acima ou abaixo da média.
        dist = close / close.rolling(w).mean() - 1
        # Fase 2: em unidades da dispersão recente do próprio papel.
        saida[w] = dist / dist.rolling(vol_lag).std()
    # Saída: uma série por janela.
    return saida


def sorteia_direcao(close, semente):
    """
    Uma série sem memória: o tamanho de cada movimento é mantido e a direção é sorteada.

    Por que existe: é o placebo rigoroso do achado W. Ele preserva os períodos de agitação, que
    sozinhos já criam caudas, e desfaz só a ligação entre a direção de um dia e a do outro.

    Entrada: close (Series de fechamento), semente (inteiro).
    Fase 1: os retornos diários e a média deles, que é a deriva do papel.
    Fase 2: espelhar, por moeda, o afastamento de cada retorno até a média.
    Fase 3: refazer o preço a partir do primeiro fechamento.
    Saída: Series com o mesmo índice.
    """
    # Fase 1: a deriva fica, para a série sorteada subir tanto quanto a real.
    r = close.pct_change().dropna()
    media = r.mean()
    # Fase 2: uma moeda por dia.
    moeda = np.random.default_rng(semente).choice([-1.0, 1.0], size=len(r))
    # O piso impede que um dia de queda sorteada leve o preço a zero ou abaixo.
    novo = np.clip(media + (r.to_numpy() - media) * moeda, -0.95, None)
    # Fase 3: o preço acumulado.
    return pd.Series(close.iloc[0] * np.cumprod(np.concatenate([[1.0], 1 + novo])),
                     index=close.index)


def dias_de_teste(close, escore, horizonte, divisoes, percentis, min_treino=300):
    """
    Junta os dias de teste das divisões, cada um com o corte do treino da própria divisão.

    Por que existe: é o passo comum à série real e às sorteadas. A nota da curva CAP é o percentil
    do dia no treino da própria divisão, porque o escore cru de épocas diferentes não é comparável.

    Entrada: close, escore (Series da janela), horizonte, divisoes (pares de datas já peneirados),
    percentis (frações), min_treino (linhas mínimas de treino para a divisão valer).
    Fase 1: escore e retorno futuro, sem aquecimento nem cauda.
    Fase 2: por divisão, separar por data com embargo igual ao horizonte.
    Fase 3: marcar os dias abaixo de cada corte do treino e o percentil de cada dia.
    Saída: dict com posicao, sobe, nota e um vetor de marcados por percentil; None sem divisão útil.
    """
    # Fase 1: as duas colunas alinhadas.
    d = pd.concat([escore, close.shift(-horizonte) / close - 1], axis=1).dropna()
    z, y = d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()
    # Acumuladores, divisão a divisão.
    posicao, nota, marcados = [], [], {q: [] for q in percentis}
    for inicio, fim in divisoes:
        # Fase 2: nunca sorteado, sempre por data.
        tr, te = divide_por_janela_calendario(d.index, inicio, fim, embargo=horizonte)
        # Divisão sem treino bastante ou sem teste não entra (a regra da v3).
        if len(tr) < min_treino or len(te) == 0:
            continue
        # Fase 3: que fração do treino estava tão afastada quanto o dia, ou mais.
        treino = np.sort(z[tr])
        nota.append(np.searchsorted(treino, z[te], side="right") / len(treino))
        for q in percentis:
            marcados[q].append(z[te] <= np.quantile(z[tr], q))
        posicao.append(te)
    # Nenhuma divisão utilizável: não há o que medir.
    if not posicao:
        return None
    pos = np.concatenate(posicao)
    # Saída: tudo na mesma ordem de dias.
    return {"posicao": pos, "sobe": y[pos] > 0, "nota": np.concatenate(nota),
            "marcados": {q: np.concatenate(v) for q, v in marcados.items()},
            "datas": d.index[pos]}


def curva_cap(nota, sobe, grade):
    """
    A curva CAP: que fração das altas aparece ao percorrer os dias da menor nota à maior.

    Por que existe: o `scikit-learn` não a traz pronta. Nota baixa é dia mais afastado para baixo, em
    que a regra prevê alta.

    Entrada: nota (vetor), sobe (vetor booleano), grade (frações de dias em que a curva é lida).
    Fase 1: ordenar os dias pela nota.
    Fase 2: acumular as altas e ler a curva na grade.
    Saída: vetor do tamanho da grade.
    """
    # Fase 1: ordenação estável, para empates não dependerem do algoritmo.
    ordem = np.argsort(nota, kind="stable")
    # Fase 2: a curva começa em zero e termina em um.
    acumulado = np.concatenate([[0.0], np.cumsum(sobe[ordem])]) / sobe.sum()
    # Saída: lida nos pontos da grade.
    return np.interp(grade, np.arange(len(acumulado)) / len(sobe), acumulado)


def _razao_da_cap(nota, sobe):
    """A área ganha sobre a diagonal, como fração da curva perfeita (helper): 2 × área ROC − 1."""
    # A nota entra negada porque a menor é a que prevê alta.
    return float(2 * roc_auc_score(sobe, -nota) - 1)


def faixa_do_acaso(valores):
    """
    Os percentis 5, 50 e 95 do que as séries sorteadas devolveram.

    Por que existe: centraliza o descarte dos ausentes e garante que um vetor sem valor nenhum vire
    ausência, e não um NaN que o navegador não consegue ler.

    Entrada: valores (lista de números).
    Fase 1: descartar os ausentes.
    Saída: lista com três números, ou None quando não sobrou nenhum.
    """
    # Fase 1: série sorteada sem dia acionado não tem medida.
    v = np.asarray(valores, dtype=float)
    v = v[~np.isnan(v)]
    # Saída: arredondada, porque vai para um arquivo versionado.
    return [round(float(x), 4) for x in np.percentile(v, [5, 50, 95])] if len(v) else None


def _excesso(dias, q):
    """Frequência de alta nos dias marcados menos a de um dia qualquer (helper); NaN sem marcado."""
    m = dias["marcados"][q]
    return float(dias["sobe"][m].mean() - dias["sobe"].mean()) if m.any() else float("nan")


def painel_do_papel(prices, janelas, horizontes, percentis, divisoes, vol_lag, n_sim, semente):
    """
    Tudo que a página de um papel mostra: as métricas de cada tabela e a faixa do acaso de cada uma.

    Por que existe: separa o cálculo do download e da gravação, para os testes o cobrirem sem rede.
    Cada combinação de horizonte e janela é uma tabela de dados própria, como na v3.

    Entrada: prices (OHLCV já aparado), janelas, horizontes, percentis, divisoes (aprovadas na
    peneira), vol_lag, n_sim (séries sorteadas), semente (a primeira; as demais são as seguintes).
    Fase 1: os escores reais e os quantis da história, de que a tela tira o percentil de hoje.
    Fase 2: por tabela, as métricas de classificação da série real.
    Fase 3: refazer tudo em cada série sorteada, com os cortes dela.
    Fase 4: resumir o sorteio em faixas e juntá-las às métricas.
    Saída: dict pronto para virar arquivo, só com tipos nativos.
    """
    close = prices["Close"]
    # Papel que a apara deixou sem pregão nenhum: não há data nem tabela a devolver.
    if close.empty:
        return {"tabelas": {}}
    # Fase 1: uma construção só para todas as janelas.
    z = escores(close, janelas, vol_lag)
    quantis = {str(w): [round(float(v), 4) for v in
                        np.quantile(z[w].dropna(), np.linspace(0, 1, 101))]
               for w in janelas if z[w].notna().any()}
    tabelas = {}
    for h in horizontes:
        for w in janelas:
            dias = dias_de_teste(close, z[w], h, divisoes, percentis)
            # Sem divisão útil, ou com uma classe só, não há matriz nem curva.
            if dias is None or dias["sobe"].all() or not dias["sobe"].any():
                continue
            sobe, base = dias["sobe"], float(dias["sobe"].mean())
            # Fase 2: uma leitura por corte.
            cortes = {}
            for q in percentis:
                previsto = dias["marcados"][q]
                # Corte que não apontou dia nenhum não tem precisão a mostrar.
                if not previsto.any():
                    continue
                vn, fp, fn, vp = (int(v) for v in
                                  confusion_matrix(sobe, previsto, labels=[False, True]).ravel())
                cortes[str(q)] = {
                    "vn": vn, "fp": fp, "fn": fn, "vp": vp,
                    "precisao": round(float(precision_score(sobe, previsto)), 4),
                    "cobertura": round(float(recall_score(sobe, previsto)), 4),
                    "acuracia": round(float(accuracy_score(sobe, previsto)), 4),
                    "excesso": round(_excesso(dias, q), 4),
                    # Dias seguidos contam como um caso só: é o tamanho honesto da amostra.
                    "episodios": len(agrupa_episodios(dias["posicao"][previsto], h))}
            # Tabela sem corte nenhum não vai para a página.
            if not cortes:
                continue
            tabelas[f"{h}_{w}"] = {
                "dias": int(len(sobe)), "taxa_base": round(base, 4),
                "razao_cap": round(_razao_da_cap(dias["nota"], sobe), 4),
                "cap": [round(float(v), 4) for v in curva_cap(dias["nota"], sobe, GRADE)],
                "inicio": str(dias["datas"].min().date()), "fim": str(dias["datas"].max().date()),
                "cortes": cortes}
    # Fase 3: as mesmas contas nas séries sorteadas, só para as tabelas que existem.
    sorteio = {k: {"razao": [], "cap": [], **{q: [] for q in t["cortes"]}}
               for k, t in tabelas.items()}
    for s in range(n_sim if tabelas else 0):
        falsa = sorteia_direcao(close, semente + s)
        zf = escores(falsa, janelas, vol_lag)
        for k, t in tabelas.items():
            h, w = (int(v) for v in k.split("_"))
            dias = dias_de_teste(falsa, zf[w], h, divisoes, percentis)
            # Uma série sorteada com uma classe só não tem curva; ela não entra na faixa.
            if dias is None or dias["sobe"].all() or not dias["sobe"].any():
                continue
            sorteio[k]["razao"].append(_razao_da_cap(dias["nota"], dias["sobe"]))
            sorteio[k]["cap"].append(curva_cap(dias["nota"], dias["sobe"], GRADE))
            for q in t["cortes"]:
                sorteio[k][q].append(_excesso(dias, float(q)))
    # Fase 4: cada medida ganha a faixa do acaso dela.
    for k, t in tabelas.items():
        t["acaso_razao"] = faixa_do_acaso(sorteio[k]["razao"])
        # Sem série aproveitável, a curva sai sem faixa em vez de sair errada.
        t["acaso_cap"] = ([[round(float(v), 4) for v in np.percentile(sorteio[k]["cap"], p, axis=0)]
                           for p in (5, 95)] if sorteio[k]["cap"] else None)
        for q, m in t["cortes"].items():
            m["acaso_excesso"] = faixa_do_acaso(sorteio[k][q])
    # Saída: o registro completo do papel.
    return {"inicio": str(close.index[0].date()), "fim": str(close.index[-1].date()),
            "n_sim": int(n_sim), "janelas": [int(w) for w in janelas],
            "horizontes": [int(h) for h in horizontes], "percentis": [float(q) for q in percentis],
            "grade": [round(float(v), 4) for v in GRADE], "quantis": quantis, "tabelas": tabelas}


def papeis_a_medir(argumentos, lista, caminho_estado, destino):
    """
    Quais papéis esta execução mede.

    Por que existe: o placebo leva cerca de um minuto por papel, e só os destaques do dia ganham
    página (pedido do usuário, 30/11/2026). Medir os cem papéis passa a ser escolha, e não o padrão.

    Entrada: argumentos (da linha de comando), lista (todos os papéis), caminho_estado (o
    `estado.json` que a tela v3 grava), destino (pasta dos arquivos já medidos).
    Fase 1: papéis nomeados, a lista inteira ou o que falta, quando pedidos.
    Fase 2: sem pedido, os destaques; sem a lista deles, parar com aviso em vez de medir todos.
    Saída: lista de papéis, vazia num dia sem destaque.
    """
    # Fase 1: o pedido explícito vale mais que o padrão.
    nomeados = [a for a in argumentos if not a.startswith("--")]
    if nomeados:
        return nomeados
    if "--todos" in argumentos:
        return list(lista)
    if "--faltantes" in argumentos:
        return [t for t in lista if not (destino / f"{t}.json").exists()]
    # Fase 2: os destaques que a tela gravou.
    try:
        estado = json.loads(Path(caminho_estado).read_text(encoding="utf-8"))
        destaques = estado["destaques"]
    except (OSError, ValueError, KeyError):
        raise SystemExit(f"Sem a lista de destaques em {caminho_estado}. Rode gerar_extremos.py no "
                         "repositório de publicação antes.")
    print(f"Destaques do pregão de {estado.get('data_pregao')}: {', '.join(destaques) or 'nenhum'}")
    # Saída: só os destaques.
    return destaques


def texto_proveniencia(medidos, n_papeis, n_sim, commit, sujo, quando):
    """
    O texto que acompanha os arquivos exportados, dizendo de onde vieram e o que valem.

    Por que existe: os dois repositórios são sincronizados à mão, e o aviso de que isto é descrição
    precisa viajar junto com os números.

    Entrada: medidos (papéis desta execução), n_papeis (arquivos na pasta), n_sim, commit, sujo (havia
    alterações não commitadas), quando (datetime).
    Saída: string com o texto completo.
    """
    linhas = [
        "# Proveniência do painel de classificação", "",
        "**Arquivos gerados. Não edite à mão.**", "",
        "Cada `painel/PAPEL.json` é produzido por `robusta_ml.painel_classificacao`, no repositório",
        "do laboratório (`rebuild_robusta_backtests`).", "",
        f"| exportado em | {quando:%d/%m/%Y às %H:%M} |", "|---|---|",
        f"| commit do laboratório | `{commit}` |",
        f"| árvore de trabalho | {'**com alterações não commitadas**' if sujo else 'limpa'} |",
        f"| medidos nesta execução | {', '.join(medidos) or 'nenhum'} |",
        f"| arquivos na pasta | {n_papeis} |", f"| séries do acaso por papel | {n_sim} |", "",
        "O carimbo acima vale para os papéis **medidos nesta execução**. Os demais arquivos são de",
        "execuções anteriores; a data de cada um é o campo `fim` dele.", "",
        "## O que isto vale", "",
        "**É descrição da regra da v3, não teste.** A regra prevê \"sobe\" nos dias abaixo do corte e",
        "fica calada nos demais. A faixa do acaso (5% a 95%) vem de séries que mantêm o tamanho de",
        "cada movimento e sorteiam a direção, com os cortes refeitos. Não há valor-p nem correção por",
        "muitas leituras: com nove médias e dois cortes, algumas saem da faixa por sorte.", "",
        "## Como atualizar", "",
        "Depois de `gerar_extremos.py`, que grava a lista dos destaques do dia. Mede só eles; rode",
        "`gerar_extremos.py` de novo em seguida, para as páginas saírem com a medida nova.",
        "", "```powershell",
        '$env:PYTHONPATH="src"; uv run python -m robusta_ml.painel_classificacao', "```", "",
    ]
    # Saída: o texto com uma linha por item.
    return "\n".join(linhas)


def main() -> None:
    """
    Invólucro de entrada e saída: mede os papéis e grava um arquivo por papel no repositório irmão.

    Fase 1: a lista de papéis (ver `papeis_a_medir`); o padrão são os destaques do dia.
    Fase 2: por papel, baixar a história completa, aparar, peneirar e medir; gravar na hora, para uma
            execução interrompida continuar com `--faltantes`.
    Fase 3: a proveniência, com a contagem do que existe na pasta.
    """
    raiz = Path(__file__).resolve().parents[2]
    estudo = raiz.parent / "charretia_previsor_movimentos_b3" / "estudo"
    destino = estudo / "painel"
    destino.mkdir(parents=True, exist_ok=True)
    # Fase 1: os destaques do dia, ou o que a linha de comando pedir.
    tickers = papeis_a_medir(sys.argv[1:], carrega_tickers(),
                             estudo.parent / "saida" / "estado.json", destino)
    # Um dia sem destaque não mede nada, e o carimbo da última medida fica como está.
    if not tickers:
        return
    medidos = []
    print(f"PAINEL DE CLASSIFICAÇÃO — {len(tickers)} papéis, {config.PAINEL_N_SIM} séries do acaso")
    # Fase 2: um papel por vez; falha isolada não derruba os demais.
    barra = tqdm(tickers, desc="papéis", unit="papel", ncols=78, file=sys.stdout)
    for t in barra:
        try:
            prices = apara_inicio(load_prices(f"{t}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD))
        except Exception as erro:
            barra.write(f"  ERRO {t:<8} {erro}")
            continue
        # A mesma peneira por época da v3.
        qual = avalia_qualidade_por_divisao(prices, config.SETUP_DIVISOES)
        divisoes = [(r["inicio"], r["fim"]) for r in qual if r["aprovado"]]
        p = painel_do_papel(prices, config.FAIXA_EXTREMA_JANELAS, config.FAIXA_EXTREMA_HORIZONTES,
                            config.FAIXA_EXTREMA_PERCENTIS, divisoes, config.EXTREMOS_VOL_LAG,
                            config.PAINEL_N_SIM, config.PAINEL_SEMENTE)
        # Papel sem tabela nenhuma fica sem página; a v3 já o mostra como "sem medida".
        if not p["tabelas"]:
            barra.write(f"  SEM MEDIDA {t}")
            continue
        (destino / f"{t}.json").write_text(
            json.dumps({"ticker": t, **p}, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")), encoding="utf-8", newline="\n")
        medidos.append(t)
    barra.close()
    # Fase 3: a contagem é a da pasta, porque a execução pode ter sido parcial.
    n = len(list(destino.glob("*.json")))
    (estudo / "PROVENIENCIA_PAINEL.md").write_text(
        texto_proveniencia(medidos, n, config.PAINEL_N_SIM, _commit_atual(), _arvore_suja(), datetime.now()),
        encoding="utf-8", newline="\n")
    print(f"\n  {n} papéis com arquivo em {destino}")


if __name__ == "__main__":
    main()
