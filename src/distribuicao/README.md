# Tela de triagem diária

Gera uma página estática com a posição de cada papel líquido da B3 na escala de afastamento da
média móvel, e o que historicamente aconteceu depois de dias naquela posição.

## Arquivos

| arquivo | papel |
|---|---|
| `gerar_tela.py` | o gerador: baixa, peneira, calcula o estado de hoje, grava a página e as planilhas |
| `template.html` | a página com marcadores `{{...}}`; sem dependência externa além das fontes |
| `tickers.csv` | os 70 papéis líquidos rastreados |
| `nucleo/` | cópia de produção do que a tela usa do laboratório (ver abaixo) |
| `saida/index.html` | resultado gerado |
| `saida/dados/{TICKER}.xlsx` | uma planilha de estudo por papel visível na tela |

**Esta pasta roda sozinha.** Copiada para qualquer máquina com as dependências instaladas
(pandas, numpy, yfinance, openpyxl, tqdm), `python gerar_tela.py` funciona — sem `PYTHONPATH`, sem
o pacote `robusta_ml` no caminho de importação.

**O artefato a publicar é a pasta `saida/` inteira**, não só o `index.html`: os botões de download
apontam para `dados/` por caminho relativo e quebram se a pasta não subir junto. São 7 arquivos e
cerca de 2 megabytes — a página, mais uma planilha por papel exibido (`DIST_TOP_N`, hoje 5) e uma
do índice.

## Quais papéis a tabela mostra

Os `DIST_TOP_N` primeiros (hoje 5), ordenados pela **posição no decil** — mais afastado para baixo
primeiro. Empate no decil é desfeito pela **força da evidência** (forte, moderada, fraca, e os dois
rótulos de alerta por último, porque são anti-sinais); empate nisso também, pelo maior excesso.

A lista completa dos aprovados não vai para a tela de propósito: 41 linhas poluem a leitura e,
pior, sugerem 41 oportunidades independentes — exatamente o erro que a página existe para evitar,
já que o efeito é de mercado inteiro.

**Só os papéis exibidos geram planilha.** A mesma função (`seleciona_destaques`) decide quem
aparece na tabela e quem vira arquivo, então a página nunca oferece download de arquivo inexistente
nem o pacote leva arquivo que ninguém alcança.

## O que vai nas planilhas de estudo

Cada uma cobre todos os pregões com escore válido, com as colunas `Close`, `mma_w90`,
`mma_dist_w90`, `mma_dist_z_w90`, `ret_45d`, `faixa` (o decil) e **`conjunto`**.

A última é a que importa: ela marca cada linha como `treino`, `embargo`, `teste` ou `sem_retorno`,
o que permite **conferir por fora** que a calibração dos cortes de decil não viu o futuro. No
BOVA11, por exemplo, o treino termina em 2020-10-23, seguem exatamente 45 linhas de `embargo` (o
tamanho do horizonte) e o teste começa em 2021-01-04. As 45 últimas linhas ficam `sem_retorno`
porque o retorno de 45 pregões à frente ainda não existe — e é entre elas que está o pregão de hoje,
o que a tela reporta.

## A cópia em `nucleo/` — leia antes de mexer

A tela precisa rodar sem o laboratório, então o que ela usa de `src/robusta_ml/` está **duplicado**
aqui. É deliberado: o laboratório segue livre para mudar sem quebrar a publicação diária.

| arquivo | origem |
|---|---|
| `data.py`, `target.py`, `features_mma.py`, `qualidade_dados.py` | cópia literal, byte a byte |
| `faixas.py` | cinco funções extraídas de `extremos.py` (que tem 708 linhas e arrasta matplotlib) |
| `config.py` | reescrito com as nove constantes que a tela lê, e só elas |

O preço da duplicação é a **deriva silenciosa**: alguém corrige o laboratório, a tela continua
publicando o comportamento antigo, e nada avisa. O antídoto é
`tests/test_distribuicao_sincronizada.py`, que compara os dois lados e falha se divergirem —
arquivo a arquivo, função a função, e valor a valor nas constantes.

**Nunca edite nada dentro de `nucleo/`.** Mude no laboratório e recopie; o teste diz se sobrou algo.

## Testar localmente, na ordem

```powershell
# 1. Testes (offline, com preços sintéticos — não toca a rede).
#    Inclui o teste de sincronia entre o laboratório e a cópia de produção.
uv run pytest

# 2. Só os testes da tela, se quiser isolar
uv run pytest tests/test_gerar_tela.py tests/test_distribuicao_sincronizada.py -v

# 3. Gerar a página com dados reais (baixa ~70 papéis, leva alguns minutos).
#    É o mesmo comando que o GitHub Actions vai rodar.
cd src\distribuicao
uv run python gerar_tela.py
cd ..\..

# 4. Abrir e conferir
start src\distribuicao\saida\index.html
```

## O que conferir antes de publicar

O passo 3 mostra uma barra de andamento com o placar ao lado (`ok N | fora M`) e uma linha por papel,
anunciada no momento em que ele é decidido:

```
  ok  RENT3    decil 0  +11,0 pp
  fora WEGE3    preço parado em 29% dos dias (máximo 15%)
```

Não há resumo no fim — a barra já carrega os totais. Confira, enquanto roda:

- **o BOVA11 tem de sair como `ok`.** Se ele for reprovado, o gerador para com erro. É proposital:
  sem a leitura mestra a tela perde o enquadramento e viraria uma lista de sinais soltos.
- **o placar final da barra** — hoje `ok 42 | fora 28`. Uma queda brusca nos aprovados costuma
  indicar problema na fonte de dados, não no mercado.
- **motivos de reprovação** — vêm por extenso em cada linha `fora`. Um papel novo reprovando por
  "treino insuficiente" é esperado; um papel antigo reprovando por "volatilidade impossível" significa que
  a série ganhou um desdobramento não ajustado e precisa ser investigada.

Na página aberta, confira:

- **nenhum `{{MARCADOR}}` visível** — se aparecer, o template e o gerador saíram de sincronia;
- **a régua da leitura mestra tem exatamente um segmento escuro**;
- **a tabela rola na horizontal dentro da moldura**, sem empurrar a página;
- **estreite a janela até a largura de um celular** — a caixa final passa de duas colunas para
  uma em 700 pixels, e é o ponto mais frágil do layout;
- **clique um botão `↓ XLSX`** — um na seção do índice, um por linha da tabela. Se o navegador
  abrir um erro em vez de salvar, a pasta `dados/` não foi gerada ou não subiu junto.

## Ao configurar o GitHub Actions

Três pontos que mordem:

1. **A rede é a única dependência externa.** O `yfinance` falha em alguns papéis de forma
   intermitente; o gerador já trata cada falha individualmente e segue. Mas se o **BOVA11** falhar,
   o processo para com erro — o que é o comportamento certo, e o passo precisa ser marcado como
   falha, não ignorado.
2. **A pasta é o artefato.** Publique `saida/` inteira, com a subpasta `dados/`. Publicar só o
   `index.html` deixa todos os botões de download quebrados — e quebrados em silêncio, porque a
   página carrega normalmente. Não precisa de servidor nem de build.
3. **Horário.** Rodar depois do fechamento da B3 (após 18h de Brasília), senão o último pregão
   ainda está em formação e o "estado de hoje" muda ao longo do dia.

## O que esta tela deliberadamente não faz

Não emite sinal de venda — o decil alto rende abaixo da média do próprio papel, mas só é negativo
em termos absolutos em cerca de metade dos casos. Não considera custo de operação nem risco.
E não trata os papéis como apostas independentes: o efeito é de mercado inteiro, e por isso o
índice vem antes de tudo na página.
