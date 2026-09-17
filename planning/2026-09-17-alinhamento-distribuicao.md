# Alinhamento da tela (`src/distribuicao/`) ao `robusta_market_analysis`

**Data:** 17 de setembro de 2026. **Ramo:** `feat/distribuicao-espelho`.
**Decisão do usuário**, tomada por escolha explícita em quatro perguntas:

| Pergunta | Resposta |
|---|---|
| Alcance do alinhamento | **Tudo, incluindo fundamentos** — `distortion_ranking` completo |
| Janelas de média móvel | **As seis de lá**: 9, 10, 26, 50, 150, 200 |
| Preço baixado | **Manter ajustado** (`auto_adjust=True`) — única divergência deliberada |
| Cópia sincronizada `nucleo/` ↔ `robusta_ml/` | **Romper a sincronia** |
| Página | **Espelhar a de lá** (`index.html` + `ticker.html`) |

## O que isso significa, dito sem rodeio

A soma dessas escolhas é **portar o `robusta_market_analysis` para dentro deste repositório**.
Depois do porte, `src/distribuicao/` roda os mesmos cálculos, produz o mesmo `latest.json` e publica
a mesma página que o projeto irmão já publica hoje — com uma diferença de metodologia (preço
ajustado por dividendos e desdobramentos) e uma peneira a mais (qualidade de dados).

**Alternativa mais barata, registrada para constar:** o projeto irmão já publica `latest.json` a
cada execução. Esta tela poderia apenas consumir aquele arquivo, sem duplicar código nenhum. O
usuário optou pelo porte; este documento segue o porte, mas a alternativa continua válida se a
manutenção de duas cópias pesar.

**O que se perde:** a leitura atual da tela (índice primeiro, régua de decis, rótulos de evidência,
contagem de episódios independentes, só lado comprado) sai da página. Ela media o papel contra o
próprio passado; o `distortion_ranking` compara papéis entre si. As duas leituras não convivem sem
uma dizer qual manda. O custo científico é menor do que parecia: o achado L já está marcado como
**enfraquecido** no `PLAN.md` ("a reversão à média não generalizou").

## Impedimento conhecido: o Fundamentus bloqueia a integração automática

Diagnóstico confirmado em `planning/falha_cron.md` do projeto irmão: o mesmo código raspa 79 de 79
papéis de uma conexão residencial brasileira e falha 79 de 79 dentro do GitHub Actions (bloqueio por
faixa de rede de datacenter). Foi assim que o site de lá congelou em junho de 2026.

**Regra adotada aqui:** a integração automática **nunca raspa**. Ela lê um cache versionado
(`all_ticker_financial_indicators.xlsx`, copiado do projeto irmão). A raspagem existe só como
argumento explícito de linha de comando, para rodar na máquina do usuário, que então commita o
cache novo. Cache ausente ou vazio falha cedo, com mensagem clara, em vez de publicar uma página
sem fundamentos.

## Etapas

1. **Núcleo portado.** Copiar `config`, `data`, `technical`, `fundamental`, `pipeline` e
   `persistence` do projeto irmão para `src/distribuicao/nucleo/`, trocando `from robusta import ...`
   pelo padrão de importação que a tela já usa (relativa com queda para absoluta). Apagar
   `target.py`, `features_mma.py` e `faixas.py`, que deixam de ser usados, e remover
   `tests/test_distribuicao_sincronizada.py` (a sincronia com `robusta_ml/` acabou).
   *Verificar:* testes portados do projeto irmão passando nesta base.
2. **Divergências deliberadas.** Preço ajustado; peneira `avalia_qualidade` antes do merge; cache de
   fundamentos obrigatório na integração automática; fim da regra que aborta a execução quando o
   BOVA11 reprova (a página nova não tem leitura mestra de índice).
   *Verificar:* um teste por regra.
3. **Página espelhada.** Copiar `index.html`, `ticker.html` e `assets/` para `src/distribuicao/site/`.
   `gerar_tela.py` passa a executar o pipeline e escrever `saida/` = página + `data/latest.json` +
   `data/latest.xlsx`. `template.html` e os marcadores saem.
   *Verificar:* `saida/index.html` na raiz, `latest.json` válido pelo contrato, `node --check`.
4. **Integração automática.** `requirements.txt` da tela ganha `requests` e `lxml` (o
   `beautifulsoup4` do projeto irmão não é usado pelo caminho portado); o workflow continua
   publicando a pasta `saida/`.
   *Verificar:* rodar localmente o comando exato do workflow.
5. **Documentação.** `CLAUDE.md`, este plano e `src/distribuicao/README.md` atualizados; o
   `PLAN.md` ganha a linha de histórico.

## Invariantes que não podem cair no caminho

- **Rodar solta:** `cd src/distribuicao; python gerar_tela.py`, sem `PYTHONPATH`, continua sendo o
  modo de produção — e `distribuicao.gerar_tela` continua importável pelos testes.
- **Escrita atômica** do `latest.json` e a guarda de execução degenerada (nenhum papel válido, ou
  mais de metade falhando) vêm junto no porte: sem elas a página publica lixo.
- **Rede só em `data.py`.** Todo teste desta base é offline, com dados sintéticos.

## Execução (concluída em 17 de setembro de 2026)

As cinco etapas acima foram executadas no ramo `feat/distribuicao-espelho`. Verificação final:
`uv run pytest` → 184 testes passando; execução real da tela com rede → 68 papéis aprovados, 2
recusados, página e página por papel conferidas no navegador.

Dois defeitos apareceram só na primeira execução real, e viraram teste antes da correção:

1. **Coluna de fechamento ajustado ausente.** Com `auto_adjust=True` a Yahoo não envia `Adj Close`,
   e o cálculo portado dos níveis de suporte e resistência lê justamente essa coluna. Todo papel
   estourava dentro do `screener`, que engole exceção papel a papel, e a execução morria páginas
   adiante, na fundamentalista, com um `KeyError` de coluna sem relação aparente.
   Correção: `data._repoe_fechamento_ajustado` repõe a coluna como cópia do fechamento.
2. **Falta de guarda para "nenhum papel aprovado".** `executa_pipeline` agora para na hora, com
   mensagem, em vez de deixar o erro aparecer longe da causa.

Números da primeira execução real (17 de setembro de 2026, 15:53 de Brasília): compra — POMO4 (11),
AZZA3 (14), DIRR3 (15), LREN3 (17), CEAB3 (18); venda — KLBN11 (73), SLCE3 (72), VBBR3 (69),
BPAC11 (68), GGBR4 (68). Seis papéis ficaram sem nota fundamentalista (índices e recibos, como
BOVA11 e SMAL11): entram na página, mas sem ranking.

### O que ficou pendente

- O cache de fundamentos veio do projeto irmão e tem a data de lá. Rodar
  `python gerar_tela.py --refresh-fundamentos` na máquina do usuário e commitar o Excel atualizado.
- O rótulo "CHARRETIA · PREVISOR" no topo da página busca um endereço do projeto irmão. Funciona,
  mas aponta para fora deste repositório.
- A janela 90 e o achado L continuam no laboratório (`src/robusta_ml/`), que agora é independente.
