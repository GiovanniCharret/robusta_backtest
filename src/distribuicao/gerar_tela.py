"""
Gerador da tela diária — roda o pipeline do dia e monta a pasta que vai ao ar.

Por que este módulo existe: o cálculo inteiro vive em `nucleo/` (portado do projeto irmão
`robusta_market_analysis`), e a publicação é outra responsabilidade — juntar os arquivos estáticos
da página com os dados do pregão numa única pasta que o GitHub Pages sirva. Este arquivo é só essa
casca: ele não calcula nada.

O que a página mostra, e por quê:
  - **Listas de compra e venda pelo `distortion_ranking`**, que combina a nota fundamentalista com
    os decis da distância padronizada até as médias de 50 e de 10 dias.
  - **A distância em percentual ao lado da distância padronizada**, porque a primeira é legível e a
    segunda é a que entra no ranking.
  - **Uma página por papel** (`ticker.html?ticker=XXXX`), com a régua de suporte e resistência.

Decisões que valem para todo este pacote, tomadas em 17 de setembro de 2026 e detalhadas em
`planning/2026-09-17-alinhamento-distribuicao.md`:
  - Preços ajustados por dividendos e desdobramentos.
  - Peneira de qualidade de dados antes de o papel entrar na análise.
  - A execução automática **nunca** raspa o Fundamentus: ela lê o cache versionado.
"""

import argparse                                             # leitura do argumento de raspagem
import logging                                              # registro do andamento
import shutil                                               # cópia dos arquivos estáticos
import sys                                                  # código de saída em caso de falha

# As duas formas de rodar precisam funcionar: `python gerar_tela.py` de dentro da pasta (produção,
# onde a pasta é copiada solta) e `python -m distribuicao.gerar_tela` da raiz (testes). No primeiro
# caso não há pacote pai, então a importação relativa falha e a absoluta é a que resolve.
try:
    from .nucleo import config                              # parâmetros e caminhos
    from .nucleo import data                                # leitura da lista de papéis
    from .nucleo import pipeline                            # orquestração do cálculo
    from .nucleo import persistence                         # escrita dos dados publicados
except ImportError:                                         # executado como script solto
    from nucleo import config
    from nucleo import data
    from nucleo import pipeline
    from nucleo import persistence

logger = logging.getLogger(__name__)

# Arquivos estáticos que formam a página. Ficam numa constante para o teste conseguir afirmar que
# todos chegaram à pasta publicada — um arquivo faltando vira página quebrada, não erro de execução.
ARQUIVOS_DA_PAGINA = ["index.html", "ticker.html", "assets/app.js", "assets/app.css"]


def copia_pagina(pasta_site, pasta_saida):
    """
    Copia os arquivos estáticos da página para a pasta publicada.

    Por que existe como função separada: a pasta publicada é montada do zero a cada execução, então
    a cópia precisa ser um passo explícito e testável. Guardar a página já dentro da pasta de saída
    seria pior, porque essa pasta é descartável e não entra no controle de versão.

    Entrada: pasta_site (onde os arquivos versionados moram), pasta_saida (a pasta publicada).
    Fase 1: criar a pasta de saída, e dentro dela a subpasta dos arquivos de apoio.
    Fase 2: copiar cada arquivo da lista, preservando o caminho relativo.
    Saída: lista dos caminhos copiados, na ordem da constante.
    """
    # Fase 1: a pasta publicada e a subpasta de apoio precisam existir antes da cópia.
    pasta_saida.mkdir(parents=True, exist_ok=True)
    (pasta_saida / "assets").mkdir(exist_ok=True)

    # Fase 2: cópia arquivo a arquivo, mantendo o mesmo caminho relativo de dentro do site.
    copiados = []
    for relativo in ARQUIVOS_DA_PAGINA:
        destino = pasta_saida / relativo
        shutil.copy(pasta_site / relativo, destino)
        copiados.append(destino)

    # Saída: o que foi copiado, para quem chamou poder conferir.
    return copiados


def publica(run_result, pasta_site, pasta_saida):
    """
    Monta a pasta publicada: página estática + dados do pregão.

    Por que existe: a página e os dados são gerados por caminhos diferentes (um é cópia, o outro é
    escrita atômica), mas têm de terminar juntos numa pasta só. Separar isso do `main` deixa o
    teste montar a pasta inteira sem tocar na rede.

    Entrada: run_result (resultado do pipeline), pasta_site, pasta_saida.
    Fase 1: copiar os arquivos estáticos da página.
    Fase 2: gravar `latest.json` e `latest.xlsx` na subpasta de dados, com escrita atômica e a
            guarda de execução degenerada que vem de `persistence`.
    Fase 3: levar junto a carteira pessoal, que a página lê para marcar os papéis do usuário.
    Saída: o caminho da pasta de dados.
    """
    # Fase 1: a página.
    copia_pagina(pasta_site, pasta_saida)

    # Fase 2: os dados. A página busca `./data/latest.json`, então o nome da subpasta é contrato.
    pasta_dados = pasta_saida / "data"
    persistence.grava_latest(run_result, pasta_dados)

    # Fase 3: a carteira pessoal acompanha a página; ausência dela não derruba a publicação.
    carteira = pasta_site / "carteira.json"
    if carteira.exists():
        shutil.copy(carteira, pasta_dados / "carteira.json")

    # Saída: onde os dados foram parar.
    return pasta_dados


def main(argv=None):
    """
    Ponto de entrada: baixa, calcula e publica.

    Por que existe: é a única parte do pacote que fala com a rede e com o disco de produção, e por
    isso é a única que os testes não exercem.

    Entrada: argv (argumentos de linha de comando; `None` usa os do processo).
    Fase 1: ler o argumento que libera a raspagem do Fundamentus.
    Fase 2: ler a lista de papéis e rodar o pipeline completo.
    Fase 3: montar a pasta publicada.
    Saída: código de saída do processo (0 em caso de sucesso).
    """
    # Fase 1: o único argumento. A raspagem é manual de propósito: o Fundamentus bloqueia as faixas
    # de rede do GitHub Actions, então a execução automática lê o cache versionado.
    parser = argparse.ArgumentParser(description="Gera a tela diária de triagem.")
    parser.add_argument("--refresh-fundamentos", action="store_true",
                        help="raspa o Fundamentus e regrava o cache (rodar na própria máquina)")
    args = parser.parse_args(argv)

    # Registro em nível de informação: é o que aparece no log do GitHub Actions.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # Fase 2: universo e cálculo.
    universo = data.ler_lista_tickers()
    print(f"{len(universo)} papéis na lista | janelas {config.MMA_WINDOWS} | "
          f"padronização em {config.Z_WINDOW} pregões")
    resultado = pipeline.executa_pipeline(
        universo, forcar_raspagem_fundamentos=args.refresh_fundamentos)

    # Fase 3: publicação. Execução degenerada levanta erro aqui dentro e derruba o processo.
    pasta_dados = publica(resultado, config.PASTA_SITE, config.PASTA_SAIDA)

    # Resumo legível para quem lê o log depois.
    print(f"papéis aprovados: {resultado.summary['tickers_ok']} | "
          f"recusados: {resultado.summary['tickers_failed']}")
    print(f"página em {config.PASTA_SAIDA / 'index.html'} | dados em {pasta_dados}")
    return 0


if __name__ == "__main__":                                  # execução direta, como em produção
    sys.exit(main())
