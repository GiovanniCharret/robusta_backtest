# Diário: modelos de classificação na cauda

Diário do estudo de aprendizado de máquina na cauda, **um modelo por vez**. O `PLAN.md` continua sendo a fonte da
verdade para decisões; aqui ficam o registro antes de rodar, os números e o que se aprendeu de cada modelo.

## O formato (igual para todos)

- **🔒 2022 a 2026 trancado.** Preços cortados em 31/12/2021. A prova é aberta uma vez, se o usuário escolher um setup.
- **Papéis e divisões:** 67 papéis (11, 25, 45 e 67 em 2006, 2010, 2014 e 2018), quatro anos cada, treino acumulado
  de todos os papéis, embargo igual ao horizonte.
- **X:** o afastamento normalizado de **uma** média; só dias abaixo do corte (2,5% ou 5%) do treino do papel.
- **y:** retorno do horizonte acima de zero.
- **Grade:** 9 médias × 5 horizontes (10, 15, 20, 30 e 45 pregões) × 2 cortes = 90, vezes os ajustes do modelo.
- **Régua:** precisão do modelo menos a da v3 (que diz "sobe" em todos esses dias), média de peso igual nas divisões.
- **Acaso:** 500 séries, sementes 33000 a 33499, as mesmas para todos os modelos. Valor-p cru e descontado pela procura.

## Placar

| ordem | modelo | situação | melhor combinação (média / pregões / corte / ajuste) | diferença | valor-p cru | descontado |
|---|---|---|---|---|---|---|
| 1 | vizinhos mais próximos (KNN) | **feito em 01/12/2026** (Ibovespa com seis k em 02/12, ver abaixo) | 10 / 15 / 5% / k = 11 | +1,2 | 0,21 | 0,998 |
| – | regressão logística | na fila | | | | |
| – | Bayes ingênuo | na fila | | | | |
| – | árvore de decisão | na fila | | | | |
| – | floresta aleatória | na fila | | | | |
| – | máquina de vetores de suporte, linear | na fila | | | | |
| – | máquina de vetores de suporte, radial | na fila | | | | |

A ordem da fila ainda depende do usuário.

## 1. Vizinhos mais próximos (KNN) — 01/12/2026

Registro e dados: `PLAN.md`, seções "PRÉ-REGISTRO" e "DADOS — a grade do KNN, uma média por vez, quase 100 papéis".
Página: `planning/html/knn_grade_uma_media.html`.

- 630 combinações. Nenhuma com valor-p cru abaixo de 5% (o menor é 0,092); 189 com diferença positiva.
- Campeã com nota 0,66; nas séries sorteadas a maior nota tem mediana perto de 3, e só uma das 500 fica abaixo.
- **O que se aprendeu:** dentro da cauda, a distância de uma média não separou os dias que sobem dos que não sobem.

## Decisões do usuário

- 01/12/2026: a queda isolada ou ampla **não** entra agora.
- 01/12/2026: outros modelos, um por vez, no mesmo formato, registrados neste arquivo.

## Piloto dos outros seis (01/12/2026, duas séries sorteadas, sementes 99001 e 99002; nada do real)

360 ajustes por série (90 conjuntos × 4 divisões), treino de 291 a 8.323 dias, parâmetros dos notebooks, corte de 50%.

| modelo | tempo por série | 500 séries | fração da cauda em que diz "sobe" | ajustes em que diz sempre "sobe" |
|---|---|---|---|---|
| Bayes ingênuo | 0,6 s | 5 minutos | 90% | 30% a 46% |
| regressão logística | 1,4 s | 12 minutos | 90% a 94% | 9% a 13% |
| árvore de decisão | 6,7 s | 55 minutos | 60% | nenhum |
| floresta aleatória | 25 s | 3,5 horas | 60% | nenhum |
| máquina de vetores linear | 67 s | 9 horas | 97% a 99% | 79% |
| máquina de vetores radial | 480 s | 67 horas | 93% a 94% | 12% a 33% |

Os três últimos foram medidos numa amostra de 24 dos 360 ajustes, por isso são estimativas. Não inclui montar a cauda
(cerca de 3 s por série).

## Nomes (01/12/2026)

O código 1 é **retorno maior que zero**, o mesmo alvo da v3. Daqui em diante ele se chama **"não caiu"**, e o 0,
**"caiu"** (inclui o retorno exatamente zero: de 0,1% dos dias de cauda em 45 pregões a 0,5% em 10). A regra
**avisa** ("não cai") ou **fica calada**. As páginas anteriores usam "subiu" para o mesmo 1.

## Estudo à parte: o KNN no decil 0 da v4 — 📌 registro escrito ANTES de rodar (01/12/2026)

Pedido do usuário, **como estudo** de como o KNN se comporta numa cauda mais larga, e não como busca de regra.

- **Papéis:** os 18 bancos e elétricas da v4 (`config.SETORES_V4`), os 18 com divisão aprovada até 2021.
- **Formato:** o da grade do KNN acima, com o corte de **10%** (decil 0), horizonte de **45** pregões, nove médias
  e k = 5, 11, 21, 51, 101, 201 e 501: **63 combinações**. Treino com os 18 empilhados, quatro divisões até 2021,
  peso igual por divisão. A régua é a v4, que avisa em todos os dias do decil 0.
- **Acaso:** 500 séries, sementes 34000 a 34499, uma moeda por data para os 18.
- **Medidas:** as da grade, e também a acurácia do KNN menos a da v4.
- **Ressalvas:** os 18 foram escolhidos em 04/11/2026 pelos menores valores-p crus, no período máximo, então a v4 até
  2021 já está inflada e 2022 a 2026 não é período limpo para ela. Bancos e elétricas caem juntos: poucos episódios.

**PREVISÃO DO ASSISTENTE:** o KNN avisa em 65% a 95% do decil 0. A precisão dele fica entre 0 e +1 ponto acima da v4
na maior parte das 63 e nenhuma passa de +3. A acurácia do KNN fica abaixo da da v4 em pelo menos 55 das 63. No
máximo três valores-p crus da precisão abaixo de 5%, e o descontado da campeã acima de 0,10.

### 📊 Dados do estudo do decil 0 da v4 (01/12/2026)

Rodado depois do registro acima. Página: `planning/html/knn_decil0_v4.html` (roteiros de rascunho `v4_run.py` e
`monta_v4.py`). Dos 18, **16** têm treino para entrar num teste (4, 8, 13 e 16 por divisão; ficam fora ENGI11 e BPAC11). Votos iguais aos do
`scikit-learn` nos 252 ajustes. Só **8 episódios** de mercado na combinação campeã, em 4.091 dias.

- **Nenhuma combinação se separa do acaso.** O menor valor-p cru da precisão é 0,45. A campeã (média de 10, k = 5):
  +0,6 ponto sobre a v4, exatamente o que o acaso dá (+0,6); nota 0,01; descontado 0,99.
- Diferença positiva em 10 das 63, de −2,1 a +0,6; nenhuma acima de +3. Com k de 101 para cima o KNN avisa em quase
  todos os dias e vira a própria v4 (diferença zero).
- **Acurácia:** abaixo da v4 em 47 das 63 e igual nas outras 16 (as em que o KNN avisa sempre). Na campeã, −5,9.
- **A v4 sozinha**, com peso igual por divisão: excesso de +4,2 a +13,8 pontos sobre a taxa-base, valor-p de 0,010 a
  0,044 em oito das nove médias (0,14 na de 200). Ela já parte inflada: os 18 foram escolhidos olhando esses anos.
- Na ordem pela profundidade (curva CAP), o KNN só fica acima da v4 em 3 das 63.

**A previsão do assistente** acertou quanto o KNN avisa (70% a 100%, contra 65% a 95%, salvo os k grandes), nenhuma
acima de +3, nenhum valor-p cru abaixo de 5% e o descontado acima de 0,10. Errou que a maior parte ficaria entre 0 e
+1 (só 25 das 63; 53 ficaram em zero ou abaixo) e que a acurácia ficaria abaixo em 55 ou mais (47, com 16 empates).

## Estudo: sete modelos sobre o Ibovespa contra as réguas da v1 — 📌 registro escrito ANTES de rodar (02/12/2026)

Pedido do usuário. A v1 (triagem pelo BOVA11, `PLAN.md`, "RESULTADO — a v1 na forma da v3 (25/11/2026)") tem duas
réguas: a **zona dos decis 0 a 2** da média de 90 e o **alerta do decil 9** ("ganhar menos"). **Atenção, pedida pelo
usuário:** a v1 foi desenhada para a diferença de ganho contra um dia qualquer, e não para "não cair". Aqui as duas
réguas são lidas com o y da v3 e da v4, então os números não são os da página da v1.

- **Série:** Ibovespa (`^BVSP`), 1993 a 2026, cinco divisões (2006, 2010, 2014, 2018 e 2022 em diante), treino
  acumulado, embargo igual ao horizonte. **Não há período limpo:** 2022 em diante já foi visto em 25/11/2026.
- **X:** as distâncias normalizadas das médias de **20, 50, 90 e 200** do Ibovespa, juntas, padronizadas pelo treino.
- **y:** retorno do **próprio Ibovespa** em **20 ou 45** pregões acima de zero ("não caiu").
- **Modelos:** os sete dos notebooks, com os parâmetros de lá (KNN com k = 5).
- **Como o modelo enfrenta cada régua**, falando tanto quanto ela falou no treino:
  - **zona:** o modelo avisa "não cai" nos dias com nota acima do corte que, no treino, cobre a mesma fração que a
    zona cobriu (cerca de 30%). Leitura: frequência de "não caiu" nos avisos do modelo menos a da zona.
  - **decil 9:** o modelo alerta nos 10% de nota mais baixa do treino. Leitura: frequência de "não caiu" no alerta
    da régua menos a do alerta do modelo (positivo quando o modelo acha dias piores).
  - Descrição: a acurácia do `predict` menos a de "sempre não cai".
  - Cada leitura é calculada por divisão e tirada a média com peso igual.
- **Acaso:** 500 séries do Ibovespa (sementes 35000 a 35499), direção sorteada, cortes e modelos refeitos. Valor-p
  cru e **descontado pelas 28 tentativas** (7 modelos × 2 horizontes × 2 réguas): em cada série, a maior nota
  padronizada das 28.

**PREVISÃO DO ASSISTENTE:** nenhum modelo passa nenhuma régua depois do desconto. Na zona, as diferenças ficam entre
−8 e +8 pontos; no decil 9, os modelos repetem a direção da régua, mas a diferença para ela fica entre −10 e +10.
Árvore e floresta são as piores na acurácia. As réguas sozinhas: o decil 9 em 45 pregões com frequência abaixo da
taxa-base; a zona com valor-p cru acima de 0,05.

**🔁 Mudança pedida pelo usuário, ainda ANTES de rodar (02/12/2026).** Esquecer o decil 9 e a v1; tirar as duas
máquinas de vetores, por enquanto. Ficam **cinco modelos** (logística, KNN, Bayes ingênuo, árvore e floresta) e
**quatro réguas**, todas avisando "não cai": o **decil 0**, o **decil 1** e o **decil 2** da média de 90, cada um
sozinho, e a **zona dos três**. Para cada régua, o modelo avisa nos dias de nota mais alta, na mesma fração que a
régua cobriu no treino (cerca de 10% para cada decil e 30% para a zona). O desconto passa a ser pelas **40 tentativas**
(5 modelos × 2 horizontes × 4 réguas). O resto do registro acima continua valendo, inclusive a previsão para a zona;
para os decis sozinhos, a mesma faixa de −8 a +8 pontos e nenhum passando depois do desconto.

### 📊 Dados do estudo do Ibovespa (02/12/2026)

Rodado depois do registro e da mudança acima, 500 séries (roteiro de rascunho `ibov.py`). Cerca de 1.000 dias de
teste por divisão; o decil 0 tem de 57 a 176 dias por divisão. Pontos de frequência de "não caiu", peso igual por
divisão; entre parênteses, valor-p cru → descontado pelas 40 tentativas.

| modelo contra | decil 0, 20 | decil 1, 20 | decil 2, 20 | zona, 20 | decil 0, 45 | decil 1, 45 | decil 2, 45 | zona, 45 |
|---|---|---|---|---|---|---|---|---|
| logística | −5,3 | +5,9 | +4,0 | +2,8 | −6,2 | +7,2 | +7,3 | −0,3 |
| KNN | −0,5 | +10,6 (0,018 → 0,24) | +8,7 (0,046 → 0,38) | +4,0 | −9,7 | +3,6 | +3,8 | +1,1 |
| Bayes ingênuo | −0,4 | +10,5 | +8,9 | −2,5 | −15,4 | −2,1 | −1,9 | −9,7 |
| árvore | −5,1 | +6,0 | +4,2 | +3,0 | −12,2 | +1,2 | +1,3 | −1,8 |
| floresta | +3,0 | +14,1 (0,008 → 0,14) | +12,2 (0,022 → 0,24) | +5,2 | −4,7 | +8,6 | +8,8 | +6,3 |

- **Nenhum passa depois do desconto** (o menor é 0,14). Quatro das 40 têm valor-p cru abaixo de 5%; pela sorte,
  esperavam-se duas.
- **Contra o decil 0, os modelos perdem** em nove de dez leituras. Contra o decil 1 e o decil 2, ganham quase sempre,
  mas porque esses decis são **fracos** no real: em 20 pregões ficam 4,2 e 2,3 pontos abaixo da taxa-base. Como o
  modelo avisa nos 10% de nota mais alta para enfrentar qualquer um dos três decis, o aviso dele fica **entre** o
  decil 0 e os decis 1 e 2.
- **As réguas sozinhas:** o decil 0 fica 7,0 pontos acima da taxa-base em 20 pregões e 13,5 em 45 (o acaso dá +5,8 e
  +6,2; valores-p 0,43 e 0,20). A zona, −1,2 e +3,1 (0,79 e 0,51).
- **Acurácia:** todos abaixo de "sempre não cai" ou empatados; contra o próprio acaso, árvore, floresta e KNN ficam
  melhores (valor-p 0,002 a 0,006), porque no acaso eles decoram ainda mais.
- O decil 0 muda de sinal entre épocas: em 2006 a 2009 não caiu em 40% (20 pregões) e 47% (45), contra 62% e 69% da
  taxa-base; de 2022 em diante, 83% e 93%.

**A previsão do assistente** acertou que nenhum passaria depois do desconto e a zona sozinha acima de 0,05. Errou a
faixa: as diferenças foram de −15,4 a +14,1, fora dos ±8 previstos.

**Página e duas notas (02/12/2026).** Página: `planning/html/modelos_ibovespa_decis.html`. (1) **Defeito do desenho na
árvore:** as notas de treino dela são 0 ou 1, então o corte não limita quanto ela fala; ela avisou em 506 a 731 dias
por divisão (cerca de 55%) contra qualquer régua. As leituras da árvore não são "falando tanto quanto a régua". A
floresta falou um pouco menos que o pretendido (43 a 77 dias por divisão contra um decil, cerca de 4% a 8%).
(2) **Leitura feita depois de ver os dados, sem correção:** cada modelo sozinho contra a taxa-base. A floresta, nos
seus 10% de nota mais alta, fica +9,9 pontos acima da taxa-base em 20 pregões (valor-p cru 0,004), contra +7,0 do decil
0 (0,43), −4,2 do decil 1 e −2,3 do decil 2. Divisão a divisão, a vantagem dela sobre o decil 1 vai de +41,1 a −28,9 e
é negativa em 2006 a 2009 e em 2022 em diante. Não é achado: escolhida depois, entre 20 leituras parecidas.

## O KNN do Ibovespa com outros k — 📌 registro escrito ANTES de rodar (02/12/2026)

Pedido do usuário, que gostou do KNN no estudo acima. Mesmo desenho (X: médias de 20, 50, 90 e 200 do Ibovespa;
y: "não caiu" do Ibovespa em 20 e 45 pregões; réguas: decis 0, 1 e 2 da média de 90 e a zona; cinco divisões),
mesmas 500 séries (sementes 35000 a 35499), agora com **k = 5, 11, 21, 51, 101 e 201**. O k = 5 já foi visto e entra
para comparação. Desconto pelas **48 tentativas** (6 valores de k × 2 horizontes × 4 réguas). Leituras: as do quadro 1
(modelo contra régua) e do quadro 2 (modelo sozinho contra a taxa-base), estas duas como principais.

**PREVISÃO DO ASSISTENTE:** com k maior o KNN fica mais parecido com a logística: o `predict` avisa em mais dias e a
acurácia se aproxima de "sempre não cai". Contra as réguas, a diferença encolhe com k, sem nenhum k passar depois do
desconto. O melhor k fica entre 11 e 51.

### DADOS — o KNN do Ibovespa com outros k (02/12/2026)

Rodado em duas partes: o sistema interrompeu a primeira por falta de memória depois de 400 séries; a segunda retomou
das séries gravadas. Mesmas 500 séries, sementes 35000 a 35499. Em pontos percentuais; entre parênteses, valor-p cru →
valor-p com desconto.

**Quadro 2, o modelo sozinho contra a taxa-base** (frequência de "não caiu" nos dias avisados menos a taxa-base, peso
igual por divisão). Nos decis 0, 1 e 2 o número é o mesmo, porque cada decil cobre 10% do treino e o modelo avisa nos
mesmos 10% de dias de nota mais alta; a zona cobre 30%.

| k | 20 pregões, 10% | 20 pregões, zona | 45 pregões, 10% | 45 pregões, zona |
|---|---|---|---|---|
| 5 | **+6,4 (0,006 → 0,054)** | +2,8 (0,094) | +3,7 (0,072) | +4,2 (0,042 → 0,32) |
| 11 | +3,7 (0,19) | +2,6 (0,12) | **+8,3 (0,026 → 0,17)** | +2,5 (0,22) |
| 21 | +1,4 (0,36) | +3,6 (0,060) | +6,6 (0,10) | +2,4 (0,24) |
| 51 | −1,4 (0,64) | +1,8 (0,24) | −1,0 (0,61) | −0,8 (0,62) |
| 101 | +1,1 (0,41) | +0,4 (0,47) | −7,2 (0,91) | −4,5 (0,92) |
| 201 | −0,7 (0,53) | +0,3 (0,47) | −12,4 (0,97) | −6,5 (0,97) |

Para comparar, as réguas sozinhas: 20 pregões, decil 0 +7,0, decil 1 −4,2, decil 2 −2,3, zona −1,2; 45 pregões,
decil 0 +13,5, decil 1 +0,2, decil 2 0,0, zona +3,1.

**Quadro 1, modelo contra régua** (melhor de cada horizonte): 20 pregões, k = 5 no decil 1, +10,6 (0,018 → 0,17);
45 pregões, k = 11 no decil 2, +8,4 (0,074 → 0,45). Contra o decil 0 o KNN perde em todos os k e horizontes.

**O `predict`** (quanto avisa "não cai" e acurácia menos "sempre não cai"):

| k | 20: avisou | 20: acurácia − sempre (acaso; valor-p) | 45: avisou | 45: acurácia − sempre (acaso; valor-p) |
|---|---|---|---|---|
| 5 | 61% | −3,8 (−11,0; 0,002) | 61% | −4,6 (−13,1; 0,002) |
| 11 | 62% | −2,0 (−9,8; 0,002) | 64% | −4,6 (−11,3; 0,008) |
| 21 | 66% | −0,8 (−8,6; 0,002) | 68% | −5,0 (−9,5; 0,054) |
| 51 | 72% | −0,2 (−6,4; 0,002) | 76% | −3,4 (−6,7; 0,15) |
| 101 | 76% | −1,6 (−4,6; 0,072) | 81% | −2,2 (−4,5; 0,25) |
| 201 | 80% | −2,5 (−2,8; 0,51) | 88% | −2,5 (−2,7; 0,59) |

Nenhum k bate "sempre não cai" em acurácia.

**Conferência da previsão:** acertou que o `predict` avisa mais com k maior e que, no acaso, ele se aproxima de "sempre
não cai"; acertou que nenhum passa o desconto (o mais perto, 0,054). Errou o melhor k: foi 5 em 20 pregões e 11 em 45,
e não "entre 11 e 51". Errou também o "encolhe": em 45 pregões, com k de 101 e 201, os dias de nota mais alta são
**piores** que a taxa-base (−7,2 e −12,4), e não neutros.

**Aviso encontrado ao montar a página (02/12/2026):** o KNN com k = 5 não avisou em 10% dos dias, e sim em cerca de 20%
(17% a 22% em 20 pregões; 20% a 31% em 45). Com k = 5 a probabilidade só assume seis valores, e no treino cada dia é
vizinho de si mesmo; muitos dias empatam em 1,0 e o corte dos 10% deixa passar todos. Os outros k ficam entre 5% e 14%.
O melhor resultado (k = 5, 20 pregões, +6,4) foi medido com o dobro da cobertura dos outros. A mesma falha da árvore,
em menor grau. Página: `planning/html/knn_ibovespa_por_k.html`, com uma seção descritiva (sem acaso, não registrada
antes) dos avisos do KNN fora do decil 0.

## O KNN de k = 5 só com a média de 90 do Ibovespa — 📌 registro escrito ANTES de rodar (02/12/2026)

Pergunta do usuário: o KNN com k = 5 e só a média de 90 pode entrar na tela v1 (repositório `charretia_previsor_movimentos_b3`)
quando o Ibovespa não está no decil 0? Este é o primeiro passo proposto: **uma configuração só, testada uma vez**. Nada
muda em produção por causa deste teste; se passar, a proposta é um painel "em observação" na v1, contado dali para frente.

- **X:** distância do Ibovespa (`^BVSP`) à média de 90, em desvios-padrão (a mesma de `escores`), padronizada no treino.
- **y:** "não caiu" do Ibovespa em **20** e em **45** pregões.
- **Modelo:** vizinhos mais próximos com **k = 5**. Nota do dia = fração dos 5 vizinhos do treino que não caíram.
- **Regra de aviso (a mesma do texto proposto para a tela):** avisa "não cai" quando **pelo menos 4 dos 5 vizinhos não
  caíram** (nota ≥ 0,8). Sem corte por quantil, o empate do estudo anterior deixa de existir; a cobertura é a que sair, e
  vai relatada. A cobertura do treino é medida com notas fora da amostra: cada dia do treino busca vizinhos só entre os
  dias a mais de h pregões dele (ele mesmo e os dias com retorno sobreposto ficam de fora).
- **Divisões:** as cinco de sempre, embargo de h pregões, peso igual por divisão. Cortes do decil 0 da média de 90 só no treino.
- **Acaso:** 500 séries que mantêm o tamanho de cada movimento e sorteiam a direção, **sementes 36000 a 36499**.
- **Leituras principais (4 tentativas, desconto pelo máximo padronizado entre elas):**
  1. KNN sozinho: frequência de "não caiu" nos dias avisados menos a taxa-base, em 20 e em 45 pregões.
  2. KNN fora do decil 0 (a ideia do usuário): frequência nos dias avisados **fora** do decil 0 menos a frequência em
     todos os dias fora do decil 0, em 20 e em 45 pregões.
- **Leituras secundárias, sem desconto:** KNN contra o decil 0 (diferença de frequência), quanto o KNN avisou, e
  quantos episódios os avisos fora do decil 0 formam.
- **Critério:** passa se o valor-p com desconto ficar abaixo de 0,05. O Ibovespa não tem período limpo (2022 a 2026 já
  foi visto); mesmo passando, a confirmação é a observação dali para frente.

**PREVISÃO DO ASSISTENTE:** não passa. Com uma média só, o KNN de k = 5 fica perto de um decil suavizado e barulhento;
fora do decil 0, espero entre −2 e +4 pontos, valor-p acima de 0,10. Cobertura entre 25% e 40% dos dias.

### DADOS — o KNN de k = 5 só com a média de 90 (02/12/2026) — ❌ REJEITADO

500 séries, sementes 36000 a 36499, 18 minutos. Em pontos percentuais; acaso entre parênteses (faixa de 5% a 95%).

| leitura principal | 20 pregões | 45 pregões |
|---|---|---|
| KNN sozinho (avisos menos taxa-base) | −0,2 (−1,7 a +1,9); valor-p 0,58 → com desconto 0,81 | −0,3 (−1,7 a +2,1); 0,62 → 0,84 |
| KNN fora do decil 0 (avisos fora do decil 0 menos todos os dias fora do decil 0) | −0,3 (−1,6 a +1,8); 0,60 → 0,83 | −0,9 (−1,6 a +1,8); 0,81 → 0,95 |

Secundárias: o KNN avisou em 33% dos dias em 20 pregões e em 36% em 45 (de 29% a 39% por divisão; no treino, fora da
amostra, de 30% a 40%). Contra o decil 0, −6,9 em 20 e −13,5 em 45. O decil 0 sozinho deu +6,7 e +13,2 (valor-p 0,48 e
0,19). Acurácia do `predict` menos "sempre não cai": −3,8 e −5,0. Fora do decil 0, os avisos formam só 1 a 5 episódios
por divisão, porque um aviso em um terço dos dias emenda os trechos.

Por divisão, fora do decil 0, em 20 pregões: −0,5, +1,7, +3,0, −4,4, −1,1; em 45: −3,5, +0,8, −1,9, +0,3, −0,2.

**Veredito:** rejeitado. Com só a média de 90, o KNN de k = 5 não separa dias bons de dias comuns, nem fora do decil 0.
A v1 fica como está. **Conferência da previsão:** acertou que não passa, que fora do decil 0 ficaria entre −2 e +4 e
com valor-p acima de 0,10, e a cobertura entre 25% e 40%.

## O KNN do Ibovespa com as médias duas a duas — 📌 registro escrito ANTES de rodar (02/12/2026)

Premissa do usuário: os decis 1 e 2 da v1 têm valor-p alto e estão em uso; qualquer ganho sobre eles interessa, e um
modelo complementar (uma "v1.1") pode ajudar a esclarecer as posições da v1. E talvez duas médias combinadas sejam
melhores que as quatro juntas.

- **X:** distâncias do Ibovespa às médias, em desvios-padrão, padronizadas no treino. **Sete combinações:** os seis
  pares (20+50, 20+90, 20+200, 50+90, 50+200, 90+200) e as quatro juntas, como referência rodada de novo nas mesmas séries.
- **y:** "não caiu" do Ibovespa em 20 e em 45 pregões. **k = 5, 11, 21 e 51.**
- **Correção do empate:** as notas do treino são calculadas fora da amostra (cada dia busca vizinhos só entre os dias
  a mais de h pregões dele); empates se desfazem pela distância média aos vizinhos (mais perto, mais alta). O KNN avisa
  nos dias de teste com nota igual ou acima do corte dos 10% mais altos do treino.
- **Réguas:** decis 1 e 2 da média de 90, cortes do treino. Cinco divisões, embargo de h, peso igual por divisão.
- **Leitura principal:** frequência de "não caiu" nos avisos do KNN menos a frequência nos dias do decil 1 (e do
  decil 2). **112 tentativas** (7 combinações × 4 k × 2 horizontes × 2 réguas); desconto pelo máximo padronizado.
- **Secundárias, sem desconto:** KNN sozinho menos a taxa-base; quanto o KNN avisou de fato.
- **Acaso:** 500 séries que mantêm o tamanho de cada movimento e sorteiam a direção, sementes 37000 a 37499.
- **Referência a bater** (estudo anterior, com a falha do empate): quatro médias, k = 5, 20 pregões, +10,6 contra o
  decil 1 e +8,7 contra o decil 2. **Critério:** passa com valor-p com desconto abaixo de 0,05. O Ibovespa não tem
  período limpo.

**PREVISÃO DO ASSISTENTE:** nenhum passa o desconto. Sem a falha do empate, a referência das quatro médias cai (para
algo entre +3 e +7 contra o decil 1). Algum par com a média de 20 fica entre os melhores em 20 pregões, mas com valor-p
cru acima de 0,01.

### DADOS — o KNN do Ibovespa com as médias duas a duas (02/12/2026) — ❌ não passa o desconto

500 séries, sementes 37000 a 37499, rodadas em três partes (o sistema interrompeu duas vezes por falta de memória;
a última parte rodou em primeiro plano). O KNN avisou de fato em 6% a 11% dos dias: a correção do empate funcionou.
Réguas sozinhas (menos a taxa-base): 20 pregões, decil 1 −4,2 e decil 2 −2,3; 45 pregões, +0,2 e 0,0.

**Os melhores** (KNN menos a régua, pontos percentuais; valor-p cru → com desconto pelas 112 tentativas):

| horizonte | médias | k | contra | resultado | KNN sozinho |
|---|---|---|---|---|---|
| 20 | 20+200 | 51 | decil 1 | **+13,1 (0,022 → 0,26)** | +8,9 |
| 20 | 20+200 | 51 | decil 2 | +11,2 (0,046 → 0,38) | +8,9 |
| 20 | 50+90 | 21 | decil 1 | +9,8 (0,044 → 0,40) | +5,6 |
| 20 | 50+90 | 51 | decil 1 | +9,9 (0,044 → 0,42) | +5,7 |
| 45 | 20+50 | 21 | decil 2 | +6,9 (0,072 → 0,59) | +6,9 |

**A referência das quatro médias, sem a falha do empate:** k = 5 em 20 pregões caiu de +10,6 para **+5,2** contra o
decil 1 (0,17 → 0,78); o melhor k das quatro médias passou a ser 11, com +8,2 (0,070 → 0,55). Quatro pares ficaram
acima dela em 20 pregões. Em 45 pregões nada passou de +7.

**O campeão por divisão** (20+200, k = 51, 20 pregões, contra o decil 1): −6,1, +22,2, +30,4, +38,6, **−19,8**. O ganho
vem de 2010 a 2021, quando o decil 1 foi ruim (36% a 39% de "não caiu"); em 2022 a 2026 o decil 1 teve 77,7% e o KNN,
57,9%. O par 50+90, k = 21, repete o desenho: −13,9, +8,1, +35,3, +37,1, −17,7.

**Veredito:** nenhuma combinação passa o desconto (o menor, 0,26). Em valor-p cru, o par 20+200 com k = 51 é o melhor
resultado do KNN até aqui contra a v1 (0,022), mas perde nas duas pontas da história, inclusive no período mais recente.

**Conferência da previsão:** acertou que nenhum passa, que a referência das quatro médias cairia para +3 a +7 com k = 5
(+5,2), e que um par com a média de 20 lideraria em 20 pregões com valor-p cru acima de 0,01 (20+200, 0,022). Não previ
que o melhor k seria o maior da grade (51).

## A ponta short: o KNN do Ibovespa contra o decil 9 e a zona 7 a 9 — 📌 registro escrito ANTES de rodar (12/12/2026)

Pedido do usuário: inverter o estudo das médias duas a duas e explorar a ponta short ("não ganhar, não subir").
Versão cortada pela metade, por decisão do usuário: **se houver indício, roda-se o teste completo** (com os decis 8 e 7).

- **Dados:** Ibovespa (`^BVSP`) baixado de novo em 12/12/2026, período `max`.
- **y:** o Ibovespa **caiu** em 20 e em 45 pregões (retorno menor ou igual a zero; o oposto de "não caiu").
- **X e modelo:** os mesmos do estudo das médias duas a duas — sete combinações (seis pares e as quatro juntas),
  k = 5, 11, 21 e 51, notas do treino fora da amostra, desempate pela distância média aos vizinhos.
- **Réguas:** o **decil 9** e a **zona 7 a 9** da média de 90, cortes do treino. O KNN avisa "cai" nos dias de teste com
  nota igual ou acima do corte do treino na mesma fração que a régua cobriu no treino (10% e 30%).
- **Leitura principal:** frequência de "caiu" nos avisos do KNN menos a frequência nos dias da régua (positivo: o KNN
  achou dias piores). **112 tentativas** (7 × 4 × 2 horizontes × 2 réguas); desconto pelo máximo padronizado.
- **Secundárias, sem desconto:** a régua sozinha e o KNN sozinho contra a taxa de queda; o retorno médio em h pregões
  nos avisos do KNN menos o da régua (a medida de "ganhar menos" do alerta da v1); quanto o KNN avisou de fato. E,
  descritiva, a frequência de "caiu" em cada um dos dez decis, por divisão.
- **Acaso:** 500 séries que mantêm o tamanho de cada movimento e sorteiam a direção, sementes 38000 a 38499.
- **Critério:** passa com valor-p com desconto abaixo de 0,05. **Indício** (para rodar o teste completo): algum valor-p
  cru abaixo de 0,05 que se repita, com o mesmo sinal, em pelo menos quatro das cinco divisões. O Ibovespa não tem
  período limpo.

**PREVISÃO DO ASSISTENTE:** nenhum passa o desconto. O decil 9 sozinho mostra pouca diferença em "caiu" (entre −3 e +3
pontos sobre a taxa de queda), porque o achado da v1 é de ganhar menos, não de cair. O KNN fica perto da régua (entre −4
e +4) e sem indício pelo critério acima.

### DADOS — a ponta short (12/12/2026) — ❌ o KNN não passa; o decil 9 sozinho, em 45 pregões, sim (leitura secundária)

500 séries, sementes 38000 a 38499, rodadas em primeiro plano em 13 etapas. Ibovespa de 27/04/1993 a 11/12/2026.

**O KNN contra a régua** (frequência de "caiu" nos avisos do KNN menos a da régua): nenhum valor-p cru abaixo de 0,05.
O melhor foi as quatro médias com k = 11 em 20 pregões contra o decil 9, **+7,1 (0,062 → 0,42)**, positivo em uma
divisão só (2010 a 2013, quando o decil 9 teve 7 dias). Todos os 15 melhores são contra o decil 9 em 20 pregões e têm
o mesmo desenho: 1 ou 2 divisões positivas em 5. Pelo critério registrado, **sem indício para o KNN**.

**As réguas sozinhas** (secundárias; "caiu" menos a taxa de queda, e retorno médio em h menos o retorno médio):

| | caiu menos taxa de queda | valor-p | retorno menos média | valor-p de "ganhar menos" |
|---|---|---|---|---|
| decil 9, 20 pregões | −0,4 | 0,80 | −1,3 | 0,30 |
| zona 7 a 9, 20 pregões | +5,0 | 0,12 | −1,1 | 0,056 |
| **decil 9, 45 pregões** | **+32,5** | **0,002** | **−6,4** | **0,012** |
| zona 7 a 9, 45 pregões | +15,4 | 0,006 | −3,2 | 0,008 |

Decil 9 em 45 pregões, por divisão ("caiu" no decil 9 contra a taxa de queda): 66% contra 31%; 100% contra 58% (7 dias,
1 episódio); 80% contra 42%; 77% contra 37%; 51% contra 44%. Positivo nas cinco, fraco de 2022 em diante. São 20
episódios ao todo (4, 1, 5, 4 e 6).

Frequência de "caiu" por decil, 45 pregões (descritiva), de 0 a 9:
2006 a 2009: 53 26 32 14 13 15 15 30 34 66 · 2010 a 2013: 34 60 65 51 54 63 63 82 81 100 ·
2014 a 2017: 19 46 56 45 40 29 24 41 60 80 · 2018 a 2021: 30 58 17 17 10 24 50 55 48 77 ·
2022 a 2026: 7 19 42 47 34 46 55 60 55 51.

**Leitura:** o decil 9 em 45 pregões **não é achado novo**. É o mesmo Ibovespa da revisão de 24 e 25/11/2026 (`PLAN.md`,
"A v1 na forma da v3": decil 9 do Ibovespa, −20,8 pontos de "não perder", valor-p corrigido 0,020), agora medido como
"caiu" e com cinco divisões. Confirma aquela leitura nos mesmos dados; não é uma réplica independente.

**Conferência da previsão:** acertou que o KNN não passa e fica sem indício. **Errou** o decil 9 sozinho: previ entre −3
e +3 pontos em "caiu"; em 20 pregões deu −0,4, mas em 45 deu +32,5. A previsão tratava o alerta da v1 como só "ganhar
menos"; em 45 pregões ele também é "cair mais".
