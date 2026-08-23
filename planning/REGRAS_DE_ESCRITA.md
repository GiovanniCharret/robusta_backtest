# Regras de escrita — sem abreviações

Regra do usuário, definida em 22 de agosto de 2026. Vale para **toda** comunicação neste projeto.

## A regra

**Escreva todos os termos por extenso. Não use siglas nem abreviações em texto corrido.**

Onde vale:

- respostas no chat;
- documentos em `planning/`;
- textos explicativos (docstrings, comentários de código);
- mensagens impressas no console;
- descrições de colunas nas planilhas (a aba `dicionário`).

## Por que

O usuário está em processo de aprendizado. Texto cheio de siglas obriga a decorar um dicionário
paralelo antes de entender o conteúdo, e cada sigla não explicada é um ponto onde a leitura trava.
O custo de escrever "intervalo de confiança" em vez de "IC" é de três palavras; o custo de o leitor
não saber o que significa é o parágrafo inteiro.

Escrever por extenso também expõe quando *quem escreve* não sabe o que a sigla quer dizer.

## Como aplicar

**Errado:**
> O IC de 95% cruza o zero, então o efeito não é significativo. O R² OOS ficou negativo no OLS.

**Certo:**
> O intervalo de confiança de 95% cruza o zero, então o efeito não é distinguível do acaso. O
> coeficiente de determinação fora da amostra ficou negativo na regressão linear.

Quando um termo tiver uma notação consagrada que valha a pena manter (por exemplo R², p-valor),
**escreva o nome por extenso e ponha a notação entre parênteses na primeira aparição**, assim:

> o coeficiente de determinação (R²) fora da amostra

## A única exceção: identificadores de código

Nomes de variáveis, funções, módulos e colunas **não mudam** — eles estão travados por outra regra
do projeto e mudá-los quebraria o código e os arquivos já gerados. Continuam como estão:

`mma_dist_w50`, `ret_20d`, `mma_slope_w200`, `VIF_THRESHOLD`, `run_pipeline`, `n_train`

O que muda é o **texto que explica** esses nomes. Ao mencionar um identificador pela primeira vez em
um parágrafo, diga o que ele é por extenso:

> a coluna `mma_dist_w50` guarda a distância do preço de fechamento até a média móvel aritmética
> de 50 dias

## Glossário — termos usados neste projeto

Sempre escrever a coluna da direita.

### Estatística

| Nunca escrever | Sempre escrever |
|---|---|
| IC | intervalo de confiança |
| R² | coeficiente de determinação (pode manter a notação R² entre parênteses) |
| OOS | fora da amostra |
| OLS | regressão linear por mínimos quadrados ordinários |
| VIF | fator de inflação de variância |
| p | p-valor (escrever "p-valor", não só "p") |
| n | número de observações / número de dias / tamanho da amostra |
| ep | episódios |
| DP | desvio-padrão |
| IID | observações independentes e identicamente distribuídas |
| NaN | valor ausente |
| CI | (em inglês) — usar sempre a forma em português: intervalo de confiança |

### Modelos e aprendizado de máquina

| Nunca escrever | Sempre escrever |
|---|---|
| ML | aprendizado de máquina |
| MLP | rede neural de múltiplas camadas |
| TDD | desenvolvimento guiado por testes |
| df | quadro de dados (ou "o DataFrame", quando se referir ao objeto do pandas) |
| feature | variável preditora (ou "feature", se o contexto for o nome da lista `feats`) |
| target | variável-alvo |

### Indicadores financeiros

| Nunca escrever | Sempre escrever |
|---|---|
| mma | média móvel aritmética (o identificador `mma_*` permanece) |
| mme | média móvel exponencial |
| dist | distância do fechamento até a média |
| slope | inclinação da média |
| w | janela da média móvel |
| h | horizonte de previsão |
| k | nível de persistência |
| z / z-score | escore padronizado (quantos desvios-padrão) |

## Verificação antes de enviar

Antes de entregar qualquer texto, reler procurando por sequências de letras maiúsculas isoladas e
por palavras cortadas. Se encontrar uma, expandir. Em caso de dúvida sobre um termo que não está no
glossário acima: **escreva por extenso e acrescente a linha nova a este documento.**
