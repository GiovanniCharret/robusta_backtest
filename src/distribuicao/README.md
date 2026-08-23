# Tela de triagem diária

Gera uma página estática com a posição de cada papel líquido da B3 na escala de afastamento da
média móvel, e o que historicamente aconteceu depois de dias naquela posição.

## Arquivos

| arquivo | papel |
|---|---|
| `gerar_tela.py` | o gerador: baixa, peneira, calcula o estado de hoje, grava a página |
| `template.html` | a página com marcadores `{{...}}`; autocontida, sem dependência externa |
| `saida/index.html` | resultado gerado (é o que sobe para publicação) |

## Testar localmente, na ordem

```powershell
# 1. Testes (offline, com preços sintéticos — não toca a rede)
uv run pytest

# 2. Só os testes do gerador, se quiser isolar
uv run pytest tests/test_gerar_tela.py -v

# 3. Gerar a página com dados reais (baixa ~70 papéis, leva alguns minutos)
$env:PYTHONPATH="src"; uv run python -m distribuicao.gerar_tela

# 4. Abrir e conferir
start src\distribuicao\saida\index.html
```

## O que conferir antes de publicar

O passo 3 imprime um resumo. Confira nele:

- **`índice BOVA11: decil N`** — se o BOVA11 for reprovado, o gerador para com erro. É proposital:
  sem a leitura mestra a tela perde o enquadramento e viraria uma lista de sinais soltos.
- **`aprovados` versus `reprovados`** — hoje 42 e 28. Uma queda brusca no número de aprovados
  costuma indicar problema na fonte de dados, não no mercado.
- **motivos de reprovação** — todos são impressos. Um papel novo reprovando por "treino
  insuficiente" é esperado; um papel antigo reprovando por "volatilidade impossível" significa que
  a série ganhou um desdobramento não ajustado e precisa ser investigada.

Na página aberta, confira:

- **nenhum `{{MARCADOR}}` visível** — se aparecer, o template e o gerador saíram de sincronia;
- **a régua da leitura mestra tem exatamente um segmento escuro**;
- **a tabela rola na horizontal dentro da moldura**, sem empurrar a página;
- **estreite a janela até a largura de um celular** — a caixa final passa de duas colunas para
  uma em 700 pixels, e é o ponto mais frágil do layout.

## Ao configurar o GitHub Actions

Três pontos que mordem:

1. **A rede é a única dependência externa.** O `yfinance` falha em alguns papéis de forma
   intermitente; o gerador já trata cada falha individualmente e segue. Mas se o **BOVA11** falhar,
   o processo para com erro — o que é o comportamento certo, e o passo precisa ser marcado como
   falha, não ignorado.
2. **A página é o artefato.** Publique `saida/index.html`; ele é autocontido, não precisa de
   servidor nem de build.
3. **Horário.** Rodar depois do fechamento da B3 (após 18h de Brasília), senão o último pregão
   ainda está em formação e o "estado de hoje" muda ao longo do dia.

## O que esta tela deliberadamente não faz

Não emite sinal de venda — o decil alto rende abaixo da média do próprio papel, mas só é negativo
em termos absolutos em cerca de metade dos casos. Não considera custo de operação nem risco.
E não trata os papéis como apostas independentes: o efeito é de mercado inteiro, e por isso o
índice vem antes de tudo na página.
