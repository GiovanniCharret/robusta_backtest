"""
Bancos e elétricas no decil 0: o que a quarta versão da tela lê.

Por que este módulo existe: o teste por setor de 04/11/2026 (pré-registrado em `planning/PLAN.md`)
não separou os setores entre si, e nenhum dos 66 testes sobreviveu à correção pelo número de
testes. Mas os menores valores-p brutos ficaram todos nos dois maiores setores, e o decil 0 (o corte
de 10% da v2) apareceu entre eles: +8,5 pontos sobre a taxa-base nas elétricas (valor-p 0,007) e
+9,7 nos bancos (0,016), em 45 pregões.

Isso é uma **hipótese em observação**, não um achado. Como os dois setores foram escolhidos por
terem saído no topo, medi-los de novo nos mesmos dados confirmaria a escolha, e não o efeito. A
confirmação limpa vem dos pregões que ainda vão acontecer, e é para isso que a v4 existe: publicar,
dia a dia, quais desses dezoito papéis estão no decil 0, para o usuário acompanhar.

A medida é a da v3, com outro corte e outros papéis: os cortes vêm da história completa
(`cortes_faixa_extrema`) e a frequência de cada janela vem da validação encadeada, com o corte só do
treino e contando dias (`mede_faixa_extrema`). Este módulo só escolhe os papéis, o corte e o
horizonte travados em `config`, acrescenta o setor e grava.

Uso, a partir da raiz do projeto:

    $env:PYTHONPATH="src"; uv run python -m robusta_ml.setores_v4
"""

import sys                                                  # saída única para a barra de andamento
from datetime import datetime                               # carimbo da exportação
from pathlib import Path                                    # caminhos

import pandas as pd                                         # tabelas
from tqdm import tqdm                                       # barra de andamento dos downloads

from robusta_ml import config                               # fonte única dos parâmetros
from robusta_ml.data import load_prices                     # download (único ponto de rede)
from robusta_ml.qualidade_dados import (apara_inicio,       # corta a cabeça anterior à listagem
                                        avalia_qualidade_por_divisao)   # peneira por época
from robusta_ml.faixa_extrema import (cortes_faixa_extrema,  # limiares da história completa
                                      mede_faixa_extrema)    # frequência por dia, por janela
from robusta_ml.exporta_setups import _commit_atual, _arvore_suja       # carimbo de proveniência


def tabela_de_setores(setores):
    """
    Transforma o dicionário {setor: papéis} da configuração numa tabela com um papel por linha.

    Por que existe: a exportação e a tela precisam saber o setor de cada papel, e a forma mais
    simples de levá-lo junto dos cortes é uma coluna. Separada para ser testável sem rede.

    Entrada: setores (dicionário {setor: lista de papéis}).
    Fase 1: desdobrar o dicionário em pares (papel, setor).
    Saída: DataFrame com as colunas ticker e setor.
    """
    # Fase 1: um par por papel, na ordem da configuração.
    linhas = [{"ticker": t, "setor": s} for s, papeis in setores.items() for t in papeis]
    # Saída: a tabela.
    return pd.DataFrame(linhas, columns=["ticker", "setor"])


def texto_proveniencia(n_papeis, n_cortes, commit, sujo, quando):
    """
    O texto que acompanha os arquivos exportados, dizendo de onde vieram e o que valem.

    Por que existe: os dois repositórios são sincronizados à mão, e este texto carrega, junto dos
    números, o aviso de que a v4 é uma hipótese em observação — para o aviso não depender de alguém
    lembrar de ler o plano do laboratório.

    Entrada: n_papeis, n_cortes (linhas com corte medido), commit, sujo (havia alterações não
    commitadas), quando (datetime da exportação).
    Saída: string com o texto completo.
    """
    linhas = [
        "# Proveniência de bancos e elétricas (v4)",
        "",
        "**Arquivos gerados. Não edite à mão.**",
        "",
        "`setores_cortes.csv` e `setores_por_janela.csv` são produzidos por `robusta_ml.setores_v4`,",
        "no repositório do laboratório (`rebuild_robusta_backtests`).",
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
        f"- papéis: os {sum(len(p) for p in config.SETORES_V4.values())} de "
        f"{' e '.join(config.SETORES_V4)}, travados em 04/11/2026;",
        f"- janelas: {', '.join(str(w) for w in config.FAIXA_EXTREMA_JANELAS)} pregões;",
        f"- corte: o percentil de {100 * config.SETORES_PERCENTIL:.0f}% (o decil 0) da distância até",
        f"  a média dividida pelo desvio-padrão móvel de {config.EXTREMOS_VOL_LAG} pregões do papel;",
        f"- horizonte: {config.SETORES_HORIZONTE} pregões;",
        "- `corte`: o limiar de cada janela sobre a história completa — é o que a aplicação",
        "  compara com o fechamento do dia;",
        "- `freq_dias`: fração dos DIAS no decil 0 com retorno seguinte positivo, na validação",
        "  encadeada, com o corte só do treino de cada divisão; `taxa_base`: o mesmo num dia qualquer.",
        "",
        "## O que isto vale",
        "",
        "**É uma hipótese em observação.** No teste por setor de 04/11/2026, o decil 0 em 45 pregões",
        "deu +8,5 pontos sobre a taxa-base nas elétricas (valor-p 0,007) e +9,7 nos bancos (0,016),",
        "mas não sobreviveu à correção pelos 66 testes feitos. A confirmação vem dos pregões futuros.",
        "",
        "## Como atualizar",
        "",
        "```powershell",
        '$env:PYTHONPATH="src"; uv run python -m robusta_ml.setores_v4',
        "```",
        "",
    ]
    return "\n".join(linhas)


def main() -> None:
    """
    Invólucro de entrada e saída: mede os dezoito papéis e grava os arquivos no repositório irmão.

    Fase 1: os papéis e o setor de cada um vêm da configuração travada.
    Fase 2: por papel, baixar a história completa, aparar, peneirar por época, cortar e medir.
    Fase 3: acrescentar o setor e gravar os dois arquivos e a proveniência.
    """
    raiz = Path(__file__).resolve().parents[2]
    destino = raiz.parent / "charretia_previsor_movimentos_b3" / "estudo"
    # Fase 1: a hipótese travada.
    setores = tabela_de_setores(config.SETORES_V4)
    janelas, q, h = config.FAIXA_EXTREMA_JANELAS, config.SETORES_PERCENTIL, config.SETORES_HORIZONTE
    print(f"BANCOS E ELÉTRICAS — {len(setores)} papéis, decil 0 ({100 * q:.0f}%), {h} pregões")
    cortes, detalhes = [], []
    # Fase 2: um papel por vez; falha isolada não derruba os demais.
    barra = tqdm(setores["ticker"], desc="papéis", unit="papel", ncols=78, file=sys.stdout)
    for t in barra:
        try:
            prices = apara_inicio(load_prices(f"{t}{config.TICKER_SUFFIX}", config.EXTREMOS_PERIOD))
        except Exception as erro:
            barra.write(f"  ERRO {t:<8} {erro}")
            continue
        # A peneira por época decide quais divisões entram na medição.
        qual = avalia_qualidade_por_divisao(prices, config.SETUP_DIVISOES)
        divisoes = [(r["inicio"], r["fim"]) for r in qual if r["aprovado"]]
        # Os limiares de hoje, sobre a história completa.
        c = cortes_faixa_extrema(prices, janelas, [q], config.EXTREMOS_VOL_LAG, config.SLOPE_LAG,
                                 config.CORTE_MIN_ESCORES)
        c.insert(0, "ticker", t)
        cortes.append(c)
        # Papel sem divisão aprovada fica com corte e sem medida — a página mostra "—".
        if divisoes:
            _agregado, por_janela = mede_faixa_extrema(prices, janelas, [h], [q], divisoes,
                                                       config.EXTREMOS_VOL_LAG, config.SLOPE_LAG,
                                                       por_janela=True)
            por_janela.insert(0, "ticker", t)
            detalhes.append(por_janela)
    barra.close()
    # Fase 3: o setor de cada papel entra como coluna, e os inteiros voltam a ser inteiros.
    cortes = pd.concat(cortes, ignore_index=True).dropna(subset=["corte"]).merge(setores, on="ticker")
    detalhes = pd.concat(detalhes, ignore_index=True).merge(setores, on="ticker")
    inteiras = ["horizonte", "janela", "dias", "episodios", "divisoes_usadas"]
    detalhes[inteiras] = detalhes[inteiras].astype(int)
    destino.mkdir(parents=True, exist_ok=True)
    cortes.to_csv(destino / "setores_cortes.csv", index=False, lineterminator="\n")
    detalhes.to_csv(destino / "setores_por_janela.csv", index=False, lineterminator="\n")
    (destino / "PROVENIENCIA_SETORES.md").write_text(
        texto_proveniencia(cortes["ticker"].nunique(), len(cortes), _commit_atual(),
                           _arvore_suja(), datetime.now()), encoding="utf-8", newline="\n")
    print(f"\n  {cortes['ticker'].nunique()} papéis com corte, {detalhes['ticker'].nunique()} com medida")
    print(f"Gravado em {destino}")


if __name__ == "__main__":
    main()
