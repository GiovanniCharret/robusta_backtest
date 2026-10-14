"""
Exporta os setups aprovados para a aplicação de publicação, com a proveniência carimbada.

Por que este módulo existe: a tela de alertas vive em outro repositório
(`charretia_previsor_movimentos_b3`), roda sozinha no GitHub Actions e **não tem acesso a este
projeto**. Ela precisa de duas coisas que só o laboratório sabe produzir: quais combinações de
papel, horizonte e janela superam a taxa-base, e qual é o corte do decil de cada par (papel,
janela). Sem elas, a aplicação teria de refazer a varredura inteira todo dia — 198 janelas por 7
horizontes por 61 papéis — ou, pior, estimar o corte com a história curta que ela baixa. Essa
segunda tentativa foi feita em 06/09/2026 e produziu o defeito que motivou toda a separação: na
GGBR4 com janela 200, o corte ia de **−2,010** (história completa) para **+0,465** (dois anos), e um
corte positivo faria o "decil mais afastado para baixo" incluir dias com o preço ACIMA da média.

A divisão de trabalho, decidida pelo usuário: **o laboratório sempre baixa tudo e mede; a aplicação
só lê e economiza.** Este módulo é a ponte entre os dois lados.

Por que um arquivo separado da planilha, e não a planilha inteira: `rank_protecao.xlsx` tem sete
abas e 1,87 MB, das quais a aplicação lê dez colunas de uma. Versionar o arquivo inteiro no
repositório de publicação carregaria seis abas que ninguém de lá abre, e cada nova varredura
trocaria o arquivo binário por completo — sem diferença legível entre uma versão e a outra.

Por que texto separado por vírgulas e não comprimido: o próprio git comprime o que guarda, então o
repositório não fica maior; e o arquivo em texto puro **pode ser comparado entre versões**, que é
metade do motivo de ele ser versionado.

Uso, a partir da raiz do projeto:

    $env:PYTHONPATH="src"; uv run python -m robusta_ml.exporta_setups
"""

import subprocess                                           # o commit que produziu os números
from datetime import datetime                               # carimbo de data e hora
from pathlib import Path                                    # caminhos

import pandas as pd                                         # tabelas

from robusta_ml import config                               # fonte única dos parâmetros

# As colunas que a aplicação de fato lê. Fixadas aqui, e não deduzidas da planilha, para que uma
# coluna nova no laboratório não vaze para a publicação sem alguém decidir que ela deve ir.
COLUNAS_EXPORTADAS = [
    "posicao_papel",        # a colocação do papel no ranking, exibida como "#31/61"
    "ticker",               # o papel
    "horizonte",            # em quantos pregões a afirmação se cumpre
    "janela",               # a média móvel de que veio o gatilho
    "episodios",            # episódios independentes que sustentam a medida
    "protecao",             # fração deles com retorno seguinte positivo
    "prot_lo",              # limite inferior exato de 95% dessa fração
    "taxa_base",            # a mesma fração em dias quaisquer — a régua
    "passa_barra",          # falso só na linha "menos pior" dos papéis sem gatilho
    "corte",                # o limiar do decil 0, medido sobre a história completa
    # A janela de tempo que sustenta a taxa-base (06/09/2026). Sem estas quatro, 60,4% medidos em
    # oito anos e 53,0% medidos em vinte parecem o mesmo tipo de número.
    "divisoes_usadas",
    "divisoes_oferecidas",
    "pregoes_medidos",
    "inicio_medido",
    "fim_medido",
]


def _commit_atual():
    """
    O identificador do commit que produziu os números (helper interno).

    Por que existe: a proveniência sem o commit é uma data solta. Com ele, qualquer resultado
    publicado pode ser reconstruído — é o que torna um retorno a uma versão anterior possível sem
    arqueologia.

    Entrada: nenhuma; lê o repositório em que este arquivo está.
    Fase 1: perguntar ao git, tolerando ausência dele.
    Saída: string com o identificador curto, ou "desconhecido" quando não há repositório.
    """
    # Fase 1: o git pode não existir no ambiente, e isso não pode derrubar a exportação.
    try:
        saida = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                               cwd=Path(__file__).resolve().parents[2],
                               capture_output=True, text=True, timeout=10)
        return saida.stdout.strip() or "desconhecido"
    except Exception:
        return "desconhecido"


def _arvore_suja():
    """
    Diz se há alterações não commitadas no momento da exportação (helper interno).

    Por que existe: um identificador de commit acompanhado de alterações locais **não identifica**
    o código que rodou. Registrar isso é a diferença entre uma proveniência honesta e uma que
    aparenta precisão que não tem.

    Entrada: nenhuma.
    Saída: bool; True quando há alterações não commitadas ou quando não foi possível verificar.
    """
    try:
        saida = subprocess.run(["git", "status", "--porcelain"],
                               cwd=Path(__file__).resolve().parents[2],
                               capture_output=True, text=True, timeout=10)
        return bool(saida.stdout.strip())
    except Exception:
        return True


def monta_tabela(aprovados):
    """
    Reduz a aba `aprovados` às colunas que a aplicação lê, validando o que ela precisa.

    Por que existe: é a única função pura daqui, e é onde as regras de exportação ficam
    verificáveis sem tocar em disco. Duas validações moram nela porque falham de forma silenciosa
    se não forem feitas aqui: uma coluna ausente só apareceria como erro do outro lado, no meio de
    uma execução do GitHub Actions; e uma linha sem corte viraria um setup que nunca dispara, sem
    ninguém notar a diferença entre "não disparou hoje" e "não pode disparar nunca".

    Entrada: aprovados (DataFrame da aba `aprovados` de `rank_protecao.xlsx`).
    Fase 1: exigir todas as colunas exportadas, nomeando as que faltam.
    Fase 2: recortar nas colunas e na ordem fixadas.
    Fase 3: descartar linhas sem corte, que não são utilizáveis pela aplicação.
    Saída: tupla (DataFrame pronto para gravação, int com quantas linhas foram descartadas).
    """
    # Fase 1: a validação que evita descobrir o problema do outro lado.
    faltando = [c for c in COLUNAS_EXPORTADAS if c not in aprovados.columns]
    if faltando:
        raise SystemExit(
            f"a planilha não tem as colunas {faltando}. Rode antes, a partir da raiz:\n"
            '  $env:PYTHONPATH="src"; uv run python -m robusta_ml.rank_protecao\n'
            '  $env:PYTHONPATH="src"; uv run python -m robusta_ml.rank_protecao --cortes')
    # Fase 2: só o que a aplicação lê, na ordem fixada.
    t = aprovados[COLUNAS_EXPORTADAS].copy()
    # Fase 3: sem corte, o setup não pode ser avaliado — exportá-lo seria exportar um gatilho morto.
    antes = len(t)
    t = t[t["corte"].notna()]
    return t.reset_index(drop=True), antes - len(t)


def texto_proveniencia(tabela, descartadas, commit, sujo, quando):
    """
    O texto que acompanha o arquivo exportado, dizendo de onde os números vieram.

    Por que existe: os dois repositórios são sincronizados **à mão**, por decisão do usuário
    (23/08/2026), e nada automático avisa quando um lado avança sem o outro. A proveniência é o
    que permite descobrir a defasagem olhando o arquivo, em vez de comparando execuções.

    É função separada, e pura, para o teste conferir o texto sem gravar nada em disco.

    Entrada: tabela (o DataFrame exportado), descartadas (linhas sem corte), commit (identificador),
    sujo (havia alterações não commitadas), quando (datetime da exportação).
    Fase 1: o cabeçalho com a origem.
    Fase 2: o que o arquivo contém, em números.
    Fase 3: os parâmetros que definem o significado das colunas, e o aviso de árvore suja.
    Saída: string com o texto completo.
    """
    papeis = tabela["ticker"].nunique()
    horizontes = sorted(tabela["horizonte"].unique().tolist())
    # Fase 1, 2 e 3: um texto só, montado em partes para caber na leitura.
    linhas = [
        "# Proveniência de `setups.csv`",
        "",
        "**Este arquivo é gerado. Não edite à mão.**",
        "",
        "Produzido por `robusta_ml.exporta_setups`, no repositório do laboratório",
        "(`rebuild_robusta_backtests`), a partir da aba `aprovados` de `rank_protecao.xlsx`.",
        "",
        "## Origem",
        "",
        f"| exportado em | {quando:%d/%m/%Y às %H:%M} |",
        "|---|---|",
        f"| commit do laboratório | `{commit}` |",
        f"| árvore de trabalho | {'**com alterações não commitadas**' if sujo else 'limpa'} |",
        "",
        "## Conteúdo",
        "",
        f"- **{len(tabela)} setups** aprovados, em **{papeis} papéis**",
        f"- horizontes presentes: {', '.join(str(h) for h in horizontes)} pregões",
        f"- linhas descartadas por não terem corte medido: {descartadas}",
        "",
        "## O que os números significam",
        "",
        f"- a faixa que dispara é o **decil 0** de {config.EXTREMOS_N_FAIXAS}, o mais afastado "
        f"para baixo;",
        f"- a distância até a média é normalizada pelo desvio-padrão de "
        f"**{config.EXTREMOS_VOL_LAG} pregões**;",
        "- a coluna `corte` é o limiar desse decil medido sobre **toda a história do papel até a",
        "  data da exportação**. No estudo, cada divisão usa o corte do treino dela, porque medir",
        "  com dados do futuro seria vazamento; aqui o corte usa o passado inteiro, que é o correto",
        "  para operar — usar o passado para definir o limiar de hoje não olha para frente. São",
        "  cortes diferentes, e cada um está certo no seu lugar;",
        "- `passa_barra` é falso apenas na linha **menos pior** dos papéis que não têm nenhum setup",
        "  acima da própria taxa-base. Essas linhas não são gatilho, e a aplicação as descarta;",
        "- `divisoes_usadas` diz sobre quantas épocas a taxa-base daquele papel foi medida. Abaixo",
        "  de 3, leia o resultado como divisão única, não como validação encadeada.",
        "",
        "## Como atualizar",
        "",
        "A partir da raiz do laboratório, nesta ordem:",
        "",
        "```powershell",
        '$env:PYTHONPATH="src"; uv run python -m robusta_ml.rank_protecao',
        '$env:PYTHONPATH="src"; uv run python -m robusta_ml.rank_protecao --cortes',
        '$env:PYTHONPATH="src"; uv run python -m robusta_ml.exporta_setups',
        "```",
        "",
        "O terceiro comando grava `setups.csv` e este arquivo direto neste repositório.",
        "",
    ]
    return "\n".join(linhas)


def main() -> None:
    """
    Invólucro de entrada e saída: lê a planilha, exporta a tabela e grava a proveniência.

    Fase 1: localizar a planilha do estudo e o repositório de publicação.
    Fase 2: montar a tabela e colher a proveniência.
    Fase 3: gravar os dois arquivos e relatar.
    """
    # Fase 1: os dois lados. O repositório de publicação é irmão deste na árvore de diretórios.
    raiz = Path(__file__).resolve().parents[2]
    planilha = raiz / "src" / "output" / "rank_protecao.xlsx"
    destino = raiz.parent / "charretia_previsor_movimentos_b3" / "estudo"
    if not planilha.exists():
        raise SystemExit(f"planilha não encontrada em {planilha}")
    if not destino.parent.exists():
        raise SystemExit(f"repositório de publicação não encontrado em {destino.parent}")

    print("EXPORTAÇÃO DOS SETUPS APROVADOS")
    print(f"  origem:  {planilha}")
    print(f"  destino: {destino}")

    # Fase 2: a tabela e o carimbo.
    aprovados = pd.read_excel(planilha, sheet_name="aprovados")
    tabela, descartadas = monta_tabela(aprovados)
    commit, sujo = _commit_atual(), _arvore_suja()
    if sujo:
        print("  AVISO: há alterações não commitadas — a proveniência vai registrar isso")

    # Fase 3: gravar.
    destino.mkdir(parents=True, exist_ok=True)
    caminho_csv = destino / "setups.csv"
    tabela.to_csv(caminho_csv, index=False, lineterminator="\n")
    (destino / "PROVENIENCIA.md").write_text(
        texto_proveniencia(tabela, descartadas, commit, sujo, datetime.now()),
        encoding="utf-8", newline="\n")

    tamanho = caminho_csv.stat().st_size / 1e6
    print(f"\n  {len(tabela)} setups, {tabela['ticker'].nunique()} papéis, {tamanho:.2f} MB")
    if descartadas:
        print(f"  {descartadas} linhas descartadas por não terem corte medido")
    print(f"  commit registrado: {commit}")
    print(f"Gravado em {caminho_csv}")


if __name__ == "__main__":
    main()
