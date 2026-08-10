# Revisão Adversarial — `summary_ALL.xlsx` como guia técnico de *timing* de compra

> **Papel assumido:** adversário maximamente competente. Não sou o autor do sistema nem seu
> torcedor. Meu único objetivo é destruir a tese de que este relatório serve como **guia técnico
> para cronometrar a compra de uma ação**. Não avalio fundamentos, macro nem gestão de portfólio —
> **só *timing* de entrada, puro**. Onde o relatório for ambíguo, eu leio da forma mais desfavorável.
> Onde suavizar, eu endureço. Onde faltar, eu cobro.

**Arquivo sob ataque:** `src/output/summary_ALL.xlsx` (aba `ranking`, 88.200 linhas; aba `dicionário`, 24 linhas).
**Escopo dos dados:** 70 tickers B3 × 9 indicadores × grade de parâmetros × 3 horizontes (20/45/90d) × 2 famílias (logit/ols).
**Data da fonte:** arquivo gerado em 2026-08-09.

---

## 0. Veredito antecipado

Como guia de *timing* de compra, **o relatório reprova**. Não por um detalhe corrigível, mas por
três motivos independentes, cada um fatal sozinho:

1. **Ele não contém uma regra de entrada.** Um guia de *timing* precisa dizer *quando comprar, a que
   preço, e quando sair*. Este relatório responde a outra pergunta: "depois que o evento X ocorre,
   o preço em média está mais alto daqui a 20/45/90 dias?". Isso é uma **medição de associação
   histórica**, não um gatilho operável.
2. **O sinal que ele encontra é, na melhor das hipóteses, indistinguível de ruído.** Sob correção
   para testes múltiplos, sobram **29 achados em 42.497** (0,068%) — e mesmo esses são *in-sample*,
   sem custo, sem *out-of-sample*.
3. **A entrega ativa engana o leitor.** A ordenação-padrão empurra para o topo justamente as linhas
   que o próprio relatório marca como inválidas.

O resto deste documento é a acusação com as provas.

---

## 1. O que o relatório afirma ser × o que ele é

O `dicionário` descreve `family` como *"pergunta que o modelo responde: logit = 'subiu? (0/1)';
ols = 'quanto rendeu? (% contínuo)'"*. Ou seja, o produto mede **direção** e **magnitude** de um
retorno *forward* de janela fixa. Isso é um **estudo de evento retrospectivo**.

Um guia de *timing* de compra é outra coisa. Ele precisa de, no mínimo:

- **Gatilho de entrada** com data e preço executáveis;
- **Regra de saída** (alvo, stop, ou tempo);
- **Probabilidade de ganho e perda esperada** líquidas de custo;
- **Robustez fora da amostra** que estimou os parâmetros.

O relatório não entrega nenhum dos quatro. A distância entre "existe associação histórica" e
"compre aqui" é exatamente o furo que esta revisão explora.

---

## 2. Objeções estatísticas fatais

### 2.1 Testes múltiplos: o relatório é uma máquina de falsos positivos

- **44.100 ajustes logit** foram rodados. Entre os `status == ok` (42.497), `fisher_p < 0.05`
  aparece em **2.583 linhas (6,08%)**.
- Ao acaso, com α = 0,05, esperar-se-ia **~2.125** significativos **só por sorteio**. Ou seja, o
  excedente sobre o ruído puro é de ~458 linhas — e isso **antes** de qualquer correção.
- Aplicando **Benjamini-Hochberg (FDR 5%)** sobre os 42.497 `fisher_p`, sobrevivem **29 linhas**
  (0,068%). O relatório não aplica nenhuma correção e não expõe o problema na aba de ranking.

> **Acusação:** o `ranking` é, majoritariamente, uma coleção de coincidências. Qualquer leitor que
> "escolha o melhor" está fazendo *p-hacking* assistido por planilha. O `dicionário` admite em voz
> baixa — *"com n alto quase tudo fica significativo (exploratório)"* — mas essa ressalva está no
> canto errado (coluna `p_value`) e diz o **oposto** do que os dados mostram: aqui o *n* é alto e
> **quase nada** é significativo. A legenda, portanto, engana em ambas as direções.

### 2.2 O efeito típico é nulo ou negativo

- `lift` **mediano = 0,992**; **médio = 0,987**. Como `lift = 1` significa "igual à taxa-base", o
  evento **mediano deixa você *menos* propenso à alta** do que comprar num dia aleatório.
- `accuracy` **mediana = 0,563**, média 0,574 — e **in-sample**. Num período de 10 anos
  predominantemente altista, a taxa-base de "subiu em h dias" é alta; um acerto de 56% pode estar
  **abaixo** de "sempre comprar". O relatório **não** expõe a taxa-base, então nem dá para saber.

### 2.3 Ausência da taxa-base torna o `lift` ininterpretável

`lift = P(alta | onset) / P(alta)`. O denominador `P(alta)` **não existe em nenhuma coluna**. Sem
ele, o leitor não consegue converter `lift` em probabilidade absoluta de ganho — que é a única coisa
que importa para decidir uma compra. Um `lift` de 1,3 sobre uma base de 0,45 (→ 0,585) é uma coisa;
sobre uma base de 0,70 (→ 0,91) é outra completamente diferente. **O relatório omite o número que dá
sentido à sua própria chave de ranking.**

### 2.4 Tudo é *in-sample*

Não há divisão treino/teste, *walk-forward*, nem *hold-out*. `r2`, `coef`, `accuracy`, `lift` — todos
descrevem os **mesmos dados** que os produziram. Para *timing*, isso é desqualificante: o único número
que importa é o desempenho em dados que o modelo nunca viu, e ele **não é reportado**.

---

## 3. A entrega ativa engana (não é só omissão)

A aba `ranking` é ordenada por `lift` (logit) descendente. Mas `lift` vem da tabela de contingência
2×2, **independente do `status` do ajuste**. Consequência direta, verificável nas 10 primeiras
linhas logit do arquivo:

| # | ticker | setup | n_eventos | lift | fisher_p | **status** |
|---|--------|-------|-----------|------|----------|------------|
| 1 | CEAB3 | mma w200 persist3 h45 | 13 | 2,107 | 0,00006 | **`nao_convergiu`** |
| 2 | RDOR3 | alto_volume w20 h20 | 5 | 2,103 | 0,024 | **`nao_convergiu`** |
| 3 | RDOR3 | alto_volume w20 tol0.005 h20 | 5 | 2,103 | 0,024 | **`nao_convergiu`** |
| 4 | NATU3 | mma w200 h90 | 6 | 1,994 | 0,031 | **`nao_convergiu`** |
| 5 | NATU3 | mma w200 persist1 h90 | 5 | 1,994 | 0,062 | **`erro`** |

> **Acusação:** as cinco primeiras linhas que um humano abre — as mais "fortes" pela ordenação — são
> **quatro ajustes que não convergiram e um que deu erro**, todas com 5–13 eventos. O relatório
> coloca o próprio lixo na vitrine. Um usuário apressado compra CEAB3 porque a linha 1 grita
> `lift 2,1` e nunca olha a coluna `status` lá na ponta direita. A "melhoria" recente que passou a
> marcar `nao_convergiu` **não adianta nada** enquanto essas linhas continuarem no topo do ranking.

### 3.1 O que sobra depois das travas documentadas

Aplicando os filtros que o próprio projeto recomenda (`status == ok`, `n_eventos ≥ 20`,
`fisher_p < 0.05`): **2.223 linhas (5,04% do logit)**. Esse número é **exatamente o piso de ruído**
(≈5% esperado ao acaso). A "sobrevivência às travas" não é sinal de robustez — é o que o acaso
entrega. E o topo dessa lista filtrada é dominado por **um punhado de tickers** (CEAB3 aparece 5×
entre os 10 primeiros), o que cheira a idiossincrasia de um papel, não a padrão técnico
generalizável.

---

## 4. Não é um guia de *timing* — faltam as peças que definem *timing*

Mesmo que a estatística fosse impecável, o artefato **não instrui uma operação**:

1. **Sem preço de entrada.** O `onset` é detectado no fechamento do dia *t* (usa referência válida em
   *t−1*). Mas o alvo é `Close[t+h]/Close[t] − 1` — medido **a partir do fechamento de *t***. Você só
   conhece `Close[t]` **no fechamento de *t***. Entrar ao preço que fechou o pregão que acabou de
   gerar o sinal é **execução no mesmo *bar*** — otimista. A entrada realista é abertura de *t+1*, e o
   relatório **não modela isso**. Há *look-ahead* no sentido **operacional** (embora não no
   estatístico): o backtest compra num preço que, na prática, você não pega.
2. **Sem regra de saída.** `horizon` (20/45/90d) é uma **janela fixa de medição**, não um plano de
   saída. Um guia de *timing* precisa de alvo/stop/tempo como **variáveis de decisão**; aqui o
   horizonte é imposto, não otimizado nem justificado.
3. **Sem stop nem risco.** Nenhuma coluna fala de *drawdown*, perda máxima, ou distribuição do
   retorno adverso. `ols.coef` dá a média; a média esconde a cauda que estoura a conta.
4. **Direção e magnitude vivem em linhas separadas.** Para o *mesmo* setup, "com que frequência sobe"
   (logit/lift) e "quanto rende" (ols/coef) são **duas linhas distintas** que o `ranking` nunca junta.
   O leitor não consegue responder "sobe frequentemente **E** o suficiente para pagar o custo?" sem
   costurar as linhas à mão.
5. **Ambiguidade da data de execução em `persist`/`confirm`.** O `dicionário` diz que `persist{k}` e
   `confirm{k}` são carimbados **no k-ésimo dia** após o evento. Então a **data operável** de uma
   linha `persist3` **não é a data do onset** — é 3 dias depois. Qual data o trader usa para comprar?
   O relatório não deixa explícito, e a diferença é o problema inteiro num guia de *timing*.

---

## 5. Formulações suaves e ambiguidades (linha a linha do `dicionário`)

O adversário lê *weasel words* como confissões. Citações literais da aba `dicionário` e a tradução
crua:

| Texto do relatório | Leitura adversarial |
|---|---|
| *"~0.53 = pouco acima do acaso"* (accuracy) | Admite que o classificador mal supera cara-ou-coroa — e ainda assim `accuracy` é reportada como métrica. |
| *"com n alto quase tudo fica significativo (exploratório)"* (p_value) | Rótulo "exploratório" é um escudo: serve para o relatório nunca ser cobrado como conclusivo, mas ele é entregue como `ranking` — que **convida** à conclusão. E, ironicamente, os dados mostram o contrário (n alto, pouca significância). |
| *"Chave de ranking do logit"* (lift) | Elege como critério de ordenação a métrica **mais instável em evento raro** — e a mais fácil de inflar com `n_eventos` de um dígito. |
| *"NÃO serve para cross-ranking"* (r2) | Reconhece que a principal métrica de "poder explicativo" não compara indicadores entre si — mas o produto se chama `summary_ALL` e é lido como comparação entre indicadores. |
| *"à prova de falha"* (fisher_p) | "Não quebra" é confundido com "é confiável". Um p-valor que não lança exceção ainda é um p-valor de um entre 42 mil testes. |
| *"Poucos eventos = estimativa frágil; leia junto com r2/coef"* (n_eventos) | A fragilidade é **empurrada para o leitor** ("leia junto"), em vez de ser filtrada na origem. O ranking não força essa leitura; ele premia os frágeis (§3). |

**Ambiguidades estruturais não resolvidas:**

- **`status` não filtra o ranking.** Linhas `nao_convergiu`/`erro`/`sem_eventos` coexistem com `ok` na
  mesma aba ordenada. Ambíguo: o ranking é "resultados válidos" ou "todos os cálculos tentados"? Na
  prática é o segundo, disfarçado do primeiro.
- **Colunas de parâmetro esparsas.** `tol`, `mult`, `confirm`, `atr_period`, `low`, `N`, `n_std`
  aplicam-se a indicadores diferentes; numa linha qualquer, a maioria é `NaN`. O leitor precisa saber
  *a priori* quais colunas importam para cada `indicator` — o `dicionário` explica o significado, mas
  não qual combinação de colunas define univocamente um setup. Reproduzir uma linha exige
  conhecimento externo à planilha.
- **`accuracy` NaN no ols sem aviso na linha.** Metade do arquivo tem `accuracy` vazio por design; um
  leitor que ordene ou filtre por `accuracy` silenciosamente descarta toda a família ols.

---

## 6. Lacunas (o que um guia de *timing* teria e este não tem)

1. **Custos de transação, corretagem, emolumentos B3, *slippage* e *spread*.** Com aresta mediana ≈ 0
   e horizontes longos, custo realista provavelmente **apaga** qualquer *edge* dos poucos sobreviventes.
2. **Intervalo de confiança do `lift`/`coef`.** Só há estimativa pontual. Com `n_eventos` ~13, o IC do
   `lift` é largo o bastante para cruzar 1 — isto é, "não sei se ajuda ou atrapalha".
3. **Viés de sobrevivência.** `tickers_liquidos.xlsx` é a lista **líquida de hoje**; deslistados/quebrados
   são pulados. Para *timing*, isso enviesa para papéis que sobreviveram e subiram — exatamente onde
   qualquer sinal de "compra" parece bom em retrospecto.
4. **Regime único.** 10 anos de uma trajetória; sem partição por regime de volatilidade/tendência. O
   sinal pode ser um artefato do período. (Não é análise macro — é validação técnica: um sinal de
   *timing* precisa valer em mais de um caminho de preço.)
5. **Grau de liberdade do horizonte.** Três horizontes por setup, sem correção; escolher "o melhor
   horizonte" é mais um botão de *overfit* não contabilizado.
6. **Sem *baseline* competidor.** Nenhuma comparação contra "comprar e segurar" ou "comprar em dia
   aleatório". Sem *baseline*, `lift` e `accuracy` flutuam no vácuo.
7. **Sem contagem efetiva de testes independentes.** Setups vizinhos (`tol` 0 vs 0,005; `persist` 2 vs
   3) são quase idênticos e altamente correlacionados — a correção de multiplicidade sequer sabe
   quantos testes *independentes* existem, então até os 29 sobreviventes de BH estão superestimados.

---

## 7. Inconsistências entre documentação e dados

- **`dicionário` desatualizado.** A coluna `status` é descrita como *"ok / sem_eventos / separacao /
  erro"*. Os dados reais contêm **`nao_convergiu` (48 linhas)** e **zero `separacao`**. A legenda não
  documenta o status que aparece **no topo do ranking** (§3) — o pior lugar possível para uma omissão.
- **A legenda contradiz os dados** sobre significância (§5, linha `p_value`).

---

## 8. *Steelman* — o que, se algo, sobrevive ao ataque

Sendo justo com o alvo (para não atacar um espantalho):

- Existem **29 linhas** que passam por Benjamini-Hochberg a 5%. Uma delas, `BRAV3 rsi14 h90`
  (`lift 1,87`, `fisher_p 0,0004`, `accuracy 0,59`, `n_eventos 23`), é um candidato de aparência
  decente.
- O *pipeline* em si é honesto na engenharia: sem vazamento estatístico documentado, `onset` exige
  referência válida em *t−1*, `status` classifica ajustes de borda. O problema **não** é fraude de
  cálculo; é **interpretação** e **enquadramento**.

Mas mesmo o *steelman* cai para o mandato de *timing*: os 29 são **in-sample**, **sem custo**,
**sem OOS**, concentrados em poucos tickers, e selecionados de um universo onde a multiplicidade
efetiva é ainda maior que 42 mil. Um candidato *in-sample* não é um sinal de compra; é uma **hipótese
a ser testada fora da amostra**. O relatório entrega a hipótese vestida de conclusão.

---

## 9. O que uma versão defensável exigiria (checklist falsificável)

Para o relatório virar um guia de *timing* que eu **não** conseguisse demolir, ele precisaria, no mínimo:

- [ ] **Filtrar o `ranking`** para `status == ok` (nunca exibir `nao_convergiu`/`erro`/`sem_eventos`
      no ranking principal).
- [ ] **Coluna de taxa-base** `P(alta)` por (ticker, horizon), ao lado do `lift`.
- [ ] **Correção de multiplicidade** (BH-FDR) aplicada e uma coluna `q_value`; ranking pós-correção.
- [ ] **Validação *out-of-sample*** (*walk-forward*): reportar métrica em dados não usados no ajuste.
- [ ] **Regra de execução explícita**: entrada em abertura de *t+1*, com o preço efetivo usado no cálculo.
- [ ] **Saída como variável**: alvo/stop/tempo, com distribuição de retorno (não só a média).
- [ ] **Custos** embutidos no retorno reportado.
- [ ] **Intervalo de confiança** de `lift`/`coef`.
- [ ] **Replicação entre tickers** como critério de promoção (um setup que só funciona em CEAB3 não é
      técnico — é idiossincrático).
- [ ] **`dicionário` sincronizado** com os `status` realmente presentes.

Enquanto esses itens não existirem, a leitura adversarial honesta do `summary_ALL.xlsx` é:
**um gerador de hipóteses exploratórias apresentado com a ergonomia de um guia de compra** — e é
essa ergonomia (ordenar por `lift`, chamar de `ranking`, misturar status) que o torna perigoso para
quem o usa para cronometrar uma compra.

---

### Apêndice — números citados (reprodutíveis a partir do arquivo)

| Métrica | Valor |
|---|---|
| Linhas totais / logit / ols | 88.200 / 44.100 / 44.100 |
| `status`: ok / sem_eventos / nao_convergiu / erro / separacao | 85.054 / 3.086 / 48 / 12 / 0 |
| Logit `ok` com `fisher_p < 0,05` | 2.583 de 42.497 (6,08%) |
| Esperado ao acaso (α=0,05) | ~2.125 |
| Sobreviventes Benjamini-Hochberg (FDR 5%) | 29 (0,068%) |
| `lift` mediano / médio (logit ok) | 0,992 / 0,987 |
| `accuracy` mediana / média (logit ok, *in-sample*) | 0,563 / 0,574 |
| Linhas que passam `ok` + `n_eventos≥20` + `fisher_p<0,05` | 2.223 (5,04% ≈ piso de ruído) |
| Top-5 do ranking logit com status inválido | 4 de 5 (`nao_convergiu`×4… incl. 1 `erro`) |
