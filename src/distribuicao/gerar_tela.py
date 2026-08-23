"""
Gerador da tela diária de triagem — preenche `template.html` com os dados do pregão mais recente.

Por que este módulo existe: o estudo em `robusta_ml/` responde "existe efeito?"; este pacote
responde "como está hoje?". São coisas diferentes e por isso vivem separadas — aqui não se mede
nada novo, apenas se aplica o que já foi medido e validado fora da amostra.

O que a tela mostra, e por quê:
  - **O índice primeiro.** O efeito medido é de mercado inteiro (aparece no próprio BOVA11), então
    os papéis individuais são detalhamento dele, não apostas independentes.
  - **Só o lado comprado.** O decil alto rende abaixo da média do próprio papel, mas só é negativo
    em termos absolutos em cerca de metade dos casos. Render menos que a própria média não é cair.
  - **Evidência ao lado do sinal.** Número de episódios independentes, frequência de acerto e a
    taxa-base do papel aparecem em toda linha. Sinal sem a força da evidência engana.

Disciplina mantida do estudo: cortes de decil calculados só no treino, desvio-padrão móvel causal,
embargo igual ao horizonte, e peneira de qualidade de dados antes de qualquer cálculo.
"""

from pathlib import Path                                    # caminhos
import numpy as np                                          # medidas
import pandas as pd                                         # séries e datas
from robusta_ml import config                               # parâmetros do estudo
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.target import add_forward_returns           # alvos ret_{h}d
from robusta_ml.features_mma import build_features          # distância até a média
from robusta_ml.qualidade_dados import avalia_qualidade     # peneira obrigatória
from robusta_ml.extremos import (add_dist_zscore, quantis_do_treino, atribui_faixa,
                                 divide_por_calendario, conta_episodios)

# Marcadores que o template espera. Existe como constante para o teste poder garantir que nenhum
# sobrou na página final — marcador não substituído é bug visível para quem lê.
MARCADORES = ["TITULO_INDICE", "SUB_INDICE", "VEREDITO", "CLASSE_VEREDITO",
              "REGUA", "MEDIDAS", "LINHAS"]

# Decis considerados "zona de viés observado" (os três mais afastados para baixo).
ZONA = (0, 1, 2)


def classifica_evidencia(episodios, excesso, media, na_zona):
    """
    Traduz os números de uma linha no rótulo de evidência exibido na tela.

    Por que existe: o rótulo é a única parte da tela que emite juízo, então a regra precisa estar
    num só lugar, testada, e não espalhada pelo código de renderização. Ela mede **força da
    evidência**, não tamanho do retorno — um papel pode ter retorno alto e evidência fraca.

    Entrada: episodios (eventos independentes), excesso (retorno do decil menos a taxa-base),
    media (retorno absoluto do decil), na_zona (o papel está nos decis 0 a 2?).

    Fase 1: armadilhas primeiro, porque elas VENCEM qualquer força — bate a base mas perde dinheiro
            (excesso positivo com retorno negativo), ou o histórico contradiz o padrão (excesso
            negativo dentro da zona). Deixar a força falar antes esconderia justamente os casos
            que mais enganam.
    Fase 2: fora da zona não é sinal, por melhor que seja o histórico.
    Fase 3: dentro da zona, a escala vem do número de episódios independentes.
    Saída: tupla (classe css, rótulo legível).
    """
    # Fase 1: as duas armadilhas, antes de qualquer avaliação de força.
    if na_zona and excesso > 0 and media < 0:
        return "c-alerta", "bate a base, mas perde"
    if na_zona and excesso < 0:
        return "c-alerta", "contradiz o padrão"
    # Fase 2: fora dos decis baixos não há viés observado a reportar.
    if not na_zona:
        return "c-fraca", "fora da zona"
    # Fase 3: escala por episódios independentes (o "n" honesto), não por tamanho de retorno.
    if episodios > 15:
        return "c-forte", "forte"
    if episodios >= 5:
        return "c-moderada", "moderada"
    return "c-fraca", "fraca"


def estado_de_hoje(prices, window, horizon, slope_lag, vol_lag, n_faixas, data_inicio_teste):
    """
    Em que decil o papel está HOJE, e o que historicamente veio depois de dias nesse decil.

    Por que existe: é a ponte entre o estudo e a tela. O estudo mede decis sobre linhas que já têm
    retorno futuro conhecido; a tela precisa da posição do **último pregão**, que por definição
    ainda não tem retorno futuro. Misturar as duas coisas faria a tela exibir a posição de
    `horizon` pregões atrás — um erro silencioso e grave.

    Entrada: prices (OHLCV) e os parâmetros do estudo.
    Fase 1: construir distância até a média e o escore padronizado.
    Fase 2: sobre as linhas COM retorno futuro, dividir treino/teste e achar os cortes de decil
            usando somente o treino.
    Fase 3: medir, no teste, o que veio depois dos dias de cada decil.
    Fase 4: aplicar os mesmos cortes à série completa e ler o decil da ÚLTIMA linha — o de hoje.
    Saída: dict com decil de hoje, distância, e as estatísticas históricas daquele decil.
    """
    # Fase 1: distância e escore padronizado da janela pedida.
    df, _feats = build_features(prices.copy(), [window], [0.0], [1], slope_lag)
    df = add_dist_zscore(df, [window], vol_lag)
    df = add_forward_returns(df, [horizon])
    col_z, col_d = f"mma_dist_z_w{window}", f"mma_dist_w{window}"

    # Fase 2: só as linhas com retorno futuro conhecido servem para calibrar e medir.
    d = df[[col_z, f"ret_{horizon}d"]].dropna().astype(float)
    tr, te = divide_por_calendario(d.index, data_inicio_teste, embargo=horizon)
    cortes = quantis_do_treino(d[col_z], tr, n_faixas)
    faixa = atribui_faixa(d[col_z], cortes)
    y = d[f"ret_{horizon}d"]

    # Fase 4 (antes da 3 porque define QUAL decil medir): decil do último pregão disponível.
    z_completo = df[col_z].dropna()
    hoje = int(atribui_faixa(z_completo, cortes).iloc[-1])

    # Fase 3: histórico do teste restrito ao decil de hoje.
    pos = te[(faixa.iloc[te] == hoje).values]
    base = float(y.iloc[te].mean()) if len(te) else float("nan")
    media = float(y.iloc[pos].mean()) if len(pos) else float("nan")

    # Saída: tudo que uma linha da tela precisa.
    return {"decil": hoje, "dist": float(df[col_d].dropna().iloc[-1]),
            "media": media, "base": base, "excesso": media - base,
            "freq_pos": float((y.iloc[pos] > 0).mean()) if len(pos) else float("nan"),
            "episodios": conta_episodios(pos, horizon), "n_dias": int(len(pos))}


def _pct(v, casas=1, sinal=False):
    """Formata fração como porcentagem no padrão brasileiro (vírgula decimal), tolerando NaN."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    txt = f"{100*v:+.{casas}f}" if sinal else f"{100*v:.{casas}f}"
    return txt.replace(".", ",") + "%"


def _mini_regua(decil):
    """Dez quadradinhos com o decil atual aceso — a posição do papel lida de relance, não como número."""
    return "".join('<span class="on"></span>' if i == decil else "<span></span>"
                   for i in range(10))


def monta_pagina(indice, papeis, template):
    """
    Preenche o template com os dados do índice e dos papéis, devolvendo o HTML final.

    Por que existe: separar o cálculo (acima) da renderização (aqui) mantém as duas coisas
    testáveis — e é possível gerar a página inteira sem tocar na rede, o que os testes fazem.

    Entrada: indice (dict de `estado_de_hoje` do BOVA11 + chave "ticker"), papeis (lista de dicts
    iguais), template (string com os marcadores de MARCADORES).
    Fase 1: montar a leitura mestra — título, veredito, régua de dez segmentos e as cinco medidas.
    Fase 2: montar uma linha de tabela por papel, ordenadas pelo decil (mais afastado primeiro).
    Fase 3: substituir os marcadores. Nenhum pode sobrar.
    Saída: string com o HTML completo.
    """
    # Fase 1: a leitura mestra. O veredito depende de o índice estar ou não na zona de viés.
    na_zona_idx = indice["decil"] in ZONA
    titulo = (f"{indice['ticker']} está em terreno neutro" if not na_zona_idx
              else f"{indice['ticker']} está afastado para baixo")
    sub = ("Não há viés a explorar hoje." if not na_zona_idx
           else "O mercado inteiro está na zona onde o viés de alta foi observado.")
    veredito = "sem sinal" if not na_zona_idx else "mercado na zona"
    classe_veredito = "" if not na_zona_idx else "v-zona"

    # Régua: dez segmentos, os três primeiros pintados como zona, o atual destacado.
    regua = "".join(
        f'<div class="seg aqui"><i>{i}</i></div>' if i == indice["decil"]
        else f'<div class="seg zona"><i>{i}</i></div>' if i in ZONA
        else f'<div class="seg"><i>{i}</i></div>'
        for i in range(10))

    # Cinco medidas do índice (a mesma ordem da tela aprovada).
    medidas = "".join(
        f'<div class="medida"><div class="v">{v}</div><div class="k">{k}</div></div>'
        for v, k in [
            (_pct(indice["dist"], sinal=True), "distância à média"),
            (_pct(indice["media"], sinal=True), "retorno histórico do decil"),
            (_pct(indice["base"], sinal=True), "taxa-base do período"),
            (_pct(indice["freq_pos"], casas=0), "frequência positiva"),
            (str(indice["episodios"]), "episódios independentes"),
        ])

    # Fase 2: uma linha por papel, do mais afastado para baixo ao menos afastado.
    linhas = []
    for p in sorted(papeis, key=lambda x: (x["decil"], -x["excesso"])):
        na_zona = p["decil"] in ZONA
        classe, rotulo = classifica_evidencia(p["episodios"], p["excesso"], p["media"], na_zona)
        # Linhas de destaque: dentro da zona e sem armadilha.
        marcada = ' class="marcada"' if na_zona and classe not in ("c-alerta", "c-fraca") else ""
        # Retorno e excesso ganham ênfase quando são positivos e o papel está na zona.
        forte = ' class="destaque"' if na_zona and p["media"] > 0 else ""
        linhas.append(
            f'<tr{marcada}>'
            f'<td class="esq"><span class="papel">{p["ticker"]}</span></td>'
            f'<td class="esq"><span class="mini">{_mini_regua(p["decil"])}</span></td>'
            f'<td>{_pct(p["dist"], sinal=True)}</td>'
            f'<td{forte}>{_pct(p["media"], sinal=True)}</td>'
            f'<td>{_pct(p["base"], sinal=True)}</td>'
            f'<td{forte}>{_pct(p["excesso"], sinal=True).replace("%", " pp")}</td>'
            f'<td>{_pct(p["freq_pos"], casas=0)}</td>'
            f'<td>{p["episodios"]}</td>'
            f'<td class="esq"><span class="chip {classe}">{rotulo}</span></td>'
            f'</tr>')

    # Fase 3: substituir todos os marcadores.
    valores = {"TITULO_INDICE": titulo, "SUB_INDICE": sub, "VEREDITO": veredito,
               "CLASSE_VEREDITO": classe_veredito, "REGUA": regua,
               "MEDIDAS": medidas, "LINHAS": "".join(linhas)}
    html = template
    for chave, valor in valores.items():
        html = html.replace("{{" + chave + "}}", valor)
    # Saída: HTML pronto para gravar.
    return html


def main() -> None:
    """
    I/O da geração: baixa os papéis, aplica a peneira, calcula o estado de hoje e grava a página.

    Fase 1: ler a lista de tickers e o template.
    Fase 2: para cada papel, baixar e passar pela peneira de qualidade (com exigência de treino
            útil); os reprovados ficam de fora e são impressos com o motivo.
    Fase 3: calcular o estado de hoje de cada aprovado e separar o índice dos demais.
    Fase 4: montar a página e gravar em `saida/index.html`.
    """
    aqui = Path(__file__).parent
    # Fase 1: lista de papéis e template.
    tickers = pd.read_excel(aqui.parent.parent / "scripts legados/src/entrada/tickers_liquidos.xlsx"
                            )["tickers"].dropna().tolist()
    template = (aqui / "template.html").read_text(encoding="utf-8")
    print(f"{len(tickers)} papéis na lista | janela {config.DIST_JANELA}, "
          f"horizonte {config.DIST_HORIZONTE} dias")

    aprovados, reprovados = [], []
    # Fase 2 e 3: peneira e estado de hoje, papel a papel.
    for t in tickers:
        try:
            prices = load_prices(f"{t}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD)
        except Exception:
            reprovados.append((t, "falha no download")); continue
        q = avalia_qualidade(prices, janela_max=config.DIST_JANELA,
                             vol_lag=config.EXTREMOS_VOL_LAG,
                             data_inicio_teste=config.EXTREMOS_INICIO_TESTE,
                             min_treino_util=750)
        if not q["aprovado"]:
            reprovados.append((t, "; ".join(q["motivos"]))); continue
        try:
            e = estado_de_hoje(prices, config.DIST_JANELA, config.DIST_HORIZONTE,
                               config.SLOPE_LAG, config.EXTREMOS_VOL_LAG,
                               config.EXTREMOS_N_FAIXAS, config.EXTREMOS_INICIO_TESTE)
            e["ticker"] = t
            aprovados.append(e)
        except Exception as erro:
            reprovados.append((t, f"erro no cálculo: {erro}"))

    # Separar o índice (a leitura mestra) dos papéis individuais.
    indice = next((e for e in aprovados if e["ticker"] == config.DIST_INDICE), None)
    if indice is None:
        raise SystemExit(f"O índice {config.DIST_INDICE} não passou na peneira — "
                         f"sem ele a tela não pode ser gerada.")
    papeis = [e for e in aprovados if e["ticker"] != config.DIST_INDICE]

    # Fase 4: montar e gravar.
    saida = aqui / "saida"; saida.mkdir(exist_ok=True)
    destino = saida / "index.html"
    destino.write_text(monta_pagina(indice, papeis, template), encoding="utf-8")

    # Resumo no console, para conferência antes de publicar.
    print(f"\naprovados: {len(aprovados)} | reprovados: {len(reprovados)}")
    print(f"índice {indice['ticker']}: decil {indice['decil']}, "
          f"{'NA ZONA' if indice['decil'] in ZONA else 'terreno neutro'}")
    na_zona = [p for p in papeis if p["decil"] in ZONA]
    print(f"papéis na zona de viés (decis 0 a 2): {len(na_zona)}")
    for t, motivo in reprovados:
        print(f"  reprovado {t:<8} {motivo}")
    print(f"\npágina gravada em {destino}")


if __name__ == "__main__":
    main()
