# Regras de escrita — sem abreviações

Regra do usuário, definida em 22 de agosto de 2026. Vale para **toda** comunicação neste projeto.

**Desde 25/11/2026, este arquivo é o glossário.** Os princípios gerais (sem abreviações, achados
citados com rótulo e endereço, o ritmo humano) estão em `escrita_para_leitura_humana.md` (no repositório base `modelo_novos_projetos`),
e a aplicação a este projeto, com o mapa de achados, em `planning/LEITURA_HUMANA_ROBUSTA.md`.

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

**O termo em inglês se mantém** (decisão do usuário, 25/11/2026): quando o conceito tiver nome
consagrado em inglês, a primeira aparição leva o termo em inglês e a tradução entre parênteses, e
daí em diante pode seguir em português:

> o erro Out-of-Sample (fora da amostra) ficou maior; fora da amostra, a regressão perdeu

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
| CI | Confidence Interval (intervalo de confiança) na primeira aparição; depois, intervalo de confiança |
| quantil | ponto de corte que divide a amostra em partes de tamanho igual |
| decil | uma das dez faixas de 10% em que a amostra foi dividida (decil 0 = os 10% menores) |
| bootstrap | reamostragem com reposição (pode manter "bootstrap" depois de explicado uma vez) |
| bootstrap de blocos | reamostragem de trechos contíguos, que preserva a dependência entre dias vizinhos |
| p-hacking | escolher o limiar depois de olhar o resultado (escrever por extenso na primeira vez) |
| rho / ρ | correlação de postos de Spearman |
| teste de permutação | comparar o resultado observado com o que a mesma medida dá em versões dos dados onde a relação sob teste foi desfeita de propósito |
| rotação circular | deslocar a série inteira, colando o fim no começo — a permutação que preserva a dependência entre dias vizinhos, ao contrário do embaralhamento |
| hipótese nula | o mundo de comparação em que a relação afirmada não existe |
| valor-p | a fração desses mundos de comparação em que o acaso alcança o resultado observado |
| Clopper-Pearson | o intervalo de confiança exato de uma proporção (usar o nome só depois de dizer "intervalo de confiança exato de uma proporção") |
| limite inferior | a ponta de baixo do intervalo de confiança — o valor mais pessimista compatível com os dados |
| validação encadeada | várias divisões treino/teste sucessivas, com os episódios somados no fim |
| treino acumulado / treino móvel | cada divisão treina em toda a história anterior a ela / apenas nos N pregões imediatamente anteriores |
| correção por múltiplas comparações | descontar o fato de que o melhor de muitas medidas é grande por construção |
| saturação de uma estatística | quando a medida encosta no seu valor máximo e deixa de discriminar (proteção crua bate 100% com dois episódios) |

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
| drawdown | queda máxima acumulada antes da recuperação |
| pp | pontos percentuais |

### Tela de publicação (vocabulário que o leitor final vê)

Estes aparecem na página diária, para alguém que não acompanhou a pesquisa. A coluna da direita é
a explicação que precisa estar visível junto do número — não basta usar o termo.

| Termo | O que precisa estar dito |
|---|---|
| taxa-base | retorno médio do papel em **qualquer** dia do período, sem condicionar em nada |
| excesso | retorno do decil **menos** a taxa-base, em pontos percentuais |
| episódio independente | dias contíguos contam como **um**; é o número honesto de observações |
| frequência positiva | de cada 100 dias na faixa, em quantos o retorno seguinte foi maior que zero |
| zona de viés | os decis 0 a 2 — a faixa onde o efeito de reversão foi observado |
| gradiente dos decis | se o retorno médio cresce de forma ordenada conforme o decil cai |
| deriva | as cópias de código nos dois repositórios divergindo sem que ninguém perceba |
| proteção | em que fração dos episódios independentes o retorno seguinte saiu positivo — **não** é quanto rendeu |
| barra de aprovação | a maior entre 50% e a taxa-base do papel; proteger menos que a taxa-base é proteger menos que não fazer nada |
| setup | um par (janela da média móvel, horizonte de previsão) |
| piso econômico | o excesso mínimo exigido para um gatilho entrar na lista curta; não ordena nada, só exclui |
| regime | em que estado o papel está em relação a uma referência longa — por exemplo, fechamento acima ou abaixo da média de 200 pregões |
| percentil do corte | que fração dos dias de treino fica abaixo do limiar que dispara o gatilho; o decil 0 é o percentil de 10% |
| k-means | algoritmo de agrupamento que escolhe k centros e atribui cada ponto ao mais próximo; numa variável só, equivale a escolher onde pôr os cortes |
| regressão isotônica | curva ajustada com a única exigência de nunca mudar de direção (só sobe ou só desce); aqui, "curva monótona" |
| mistura de gaussianas | modelo que descreve os dados como a soma de algumas curvas em forma de sino e dá a probabilidade de cada ponto pertencer a cada uma |
| min-max | normalização que subtrai o mínimo e divide pela amplitude (máximo menos mínimo), levando os valores para o intervalo de 0 a 1 |
| ARIMA | modelo de série temporal autorregressivo integrado de médias móveis; prevê o próximo valor a partir dos valores e dos erros passados |
| função de ativação | a transformação não linear que cada neurônio de uma rede neural aplica à soma das suas entradas |
| preços sem memória | série artificial montada com os retornos diários reais do papel em ordem embaralhada: mesma distribuição e mesma tendência, mas o que aconteceu ontem não diz nada sobre amanhã. Serve de placebo — o que uma medida mostrar nela não pode ser previsão |
| faixa extrema | os dias em que a distância padronizada até a média fica abaixo do percentil de 2,5% ou de 5% da história do próprio papel |
| placebo conjunto | preços sem memória gerados para todos os papéis com o mesmo sorteio em cada data, para manter o movimento conjunto do mercado |
| efeito mecânico | a parte de um resultado que vem da própria forma de contar, e não do mercado; aparece igual em preços sem memória |
| correção de Benjamini e Hochberg | ajuste dos valores-p quando muitos testes são feitos juntos, para que o acaso não produza "vencedores" só porque se testou muito |
| potência estatística | a chance de um teste detectar um efeito que existe; cresce com o número de casos, por isso grupos grandes chegam a valores-p baixos com mais facilidade |
| desvio-padrão entre setores | o quanto o resultado varia de um setor para outro; é a estatística do teste "os setores diferem entre si?" |
| árvore de decisão | modelo que divide uma variável em faixas por perguntas do tipo "o afastamento é menor que tal valor?", escolhendo os cortes que melhor separam os desfechos do treino; por olhar o desfecho, tende a decorar o treino |
| entropia | medida de mistura dos desfechos dentro de um grupo: zero quando todos são iguais, máxima quando metade sobe e metade cai; a árvore escolhe os cortes que mais a reduzem |
| floresta aleatória | média de muitas árvores de decisão, cada uma treinada numa amostra sorteada dos dados; reduz a variação de uma árvore só, mas continua escolhendo olhando o desfecho |
| valor-p bilateral | valor-p que conta os dois lados: o dobro da cauda menor do placebo. Usado quando o excesso pode ser positivo ou negativo, como nos decis de cima |
| divisão única | validação com um só corte no tempo (na v1, treino até 2020 e teste de 2021 em diante), em vez das cinco divisões da validação encadeada |

## Verificação antes de enviar

Antes de entregar qualquer texto, reler procurando por sequências de letras maiúsculas isoladas e
por palavras cortadas. Se encontrar uma, expandir. Em caso de dúvida sobre um termo que não está no
glossário acima: **escreva por extenso e acrescente a linha nova a este documento.**
