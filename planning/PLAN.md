# Modelo ML #1 (mma → retorno) — Plano de Implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

---

## ✅ STATUS (atualizado 2026-08-30): Tasks 1–13 + experimentos + tela em produção + linha da proteção

**Todas as 13 tasks abaixo estão implementadas, testadas e commitadas** (branch `feat/mma-ml`,
depois mesclada em `main`; **90 testes verdes**, offline). As caixas `- [ ]` no corpo das tasks são
o **registro histórico do build** (todas feitas) — não relê-las como pendências. O que mudou em
relação ao plano original e o que veio depois está resumido nesta seção; ela é a fonte de verdade
do estado atual.

**Desde 23/08/2026 há uma tela de publicação diária no ar**, em repositório próprio — ver a seção
"🚀 PRODUÇÃO" mais abaixo antes de mexer em `data.py`, `target.py`, `features_mma.py`,
`qualidade_dados.py` ou nas funções de faixa de `extremos.py`.

### 🎯 LINHA DA PROTEÇÃO (achados N a R, 30/08/2026) — leia antes de retomar

**O enquadramento mudou, por decisão do usuário, e não deve ser re-litigado.** O objetivo deixou de
ser maximizar retorno e passou a ser **achar um gatilho técnico forte para não perder**. Dinâmica de
operação, portfólio, seleção fundamentalista, ajuste de risco, compra de proteção e momento
macroeconômico entram na decisão **fora** deste estudo. O critério é a **proteção**; o excesso entra
só como piso de 1%.

A cadeia de salvaguardas, na ordem em que age (reconstruída — ver os erros registrados em cada achado):

1. **Grade sem poda** — 198 janelas × 7 horizontes = 1.386. Nada é removido por ter ido mal, para o
   denominador continuar significando alguma coisa.
2. **Validação encadeada**, cinco divisões, cortes de decil só do treino de cada uma, embargo igual
   ao horizonte. Teste vai de 1.409 para **5.137 pregões**.
3. **Episódios, não dias** — dias contíguos contam como uma observação.
4. **Proteção** = fração dos episódios com retorno seguinte positivo.
5. **Barra = a taxa-base do próprio papel**, nunca 50%. Sem isso, "protege" seria só a deriva.
6. **Limite inferior** (Clopper-Pearson) em vez da proporção crua, senão dois acertos em dois valem
   100%.
7. **Piso econômico de 1%** no excesso, para a lista curta.
8. **Permutação** por rotação circular, em dois níveis: marginal por setup e **corrigida pela busca
   inteira** — só a segunda autoriza conclusão.

| achado | pergunta | veredito |
|---|---|---|
| **N** | buscar o setup por papel pelo gradiente funciona? | **Não.** Escolher empata com não escolher; o critério é monotônico na janela e o ótimo foge com a borda |
| **O** | e trocando o alvo por proteção? | **Sim**, com a barra na taxa-base. A barra de 50% elegia setups que protegem menos que não fazer nada |
| **P** | sobrevive a vinte anos e cinco épocas? | **A proteção sim; o excesso não.** Frequência de ganhar é estrutura, tamanho do ganho não é |
| **P.2** | e com cortes recalibrados só no passado recente? | **Sim**, 6 de 7 setups. Não era calibração antiga |
| **Q** | é artefato da busca? | **Não** — valor-p corrigido pela busca = **0,0120** |
| **R** | quais gatilhos passam do piso econômico? | Duas faixas contíguas: **horizonte 45 / janelas 56–61** e **horizonte 90 / janelas 37–42** |

**Frase central da linha:** a média móvel aritmética prevê a **direção**, não a **magnitude**.

**Escopo do que foi testado:** um papel (GGBR4, 26 anos). A replicação em outros papéis continua
aberta — e a triagem de 22/08 já avisa que papéis não são evidências independentes, porque o efeito
é de mercado inteiro.

### O que divergiu do plano original (decisões do usuário, durante a execução)

- **Ticker:** `PETR4` → **`GGBR4`** (single-ticker); depois **painel pooled** de 4 papéis.
- **mma "lean":** `TOLS=[0.0]`, `PERSISTS=[1]` (só a confirmação do dia seguinte). Tolerância e
  níveis 2–4 de persistência **não agregavam consistência** — a `dist` contínua já codifica "quão
  acima" da média. O sinal cru (`signal`, = persist 0) sai sempre. Ver [[mma-persist-tol-add-nothing]].

### Experimentos pós-plano (implementados, testados, commitados)

| # | Experimento | Módulo | Config | Veredito empírico |
|---|---|---|---|---|
| A | **Dump das features** antes de virarem modelo (inspeção) | `run_mma_ml.py` | — | `src/output/mma_features_GGBR4.xlsx` |
| B | **Directional report** (sobe/desce via sklearn `classification_report`, impresso) | `ml_model.directional_report` | sempre | Miragem de taxa-base: acurácia ~0,6–0,68 só reflete que os papéis subiram; recall de "desce" ruim |
| C | **Surrogate decision tree** (graphviz + fallback matplotlib) | `viz.py` | sempre | `tree_{ticker}_{h}d.png/.dot` |
| D | **Dummies bearish** (`signal_down`/`persist_down`) | `features_mma.py` | — | **Testado e REVERTIDO** (commit `3fae6cf`): não melhorou |
| E | **Binning supervisionado** da `mma_dist` (cortes via `DecisionTreeClassifier`, one-hot) | `binning.py` | `BIN_DIST` (default **False**) | **Overfit**: R²_treino ↑, R²_teste ↓. Desligado por padrão |
| F | **Coluna de rótulo de bin** para inspeção | `binning.bin_labels` | `BIN_DIST` | `src/output/mma_dist_bins_{ticker}.xlsx` |
| G | **Painel pooled** (split por ticker, embargo=h, depois empilha) | `run_mma_ml.run_pipeline_multi` | `MULTI_TICKER=True` | **Reduziu overfit**: R²_teste subiu (−0,020/−0,036/−0,044) vs GGBR4 sozinho (−0,059/−0,137/−0,104), R²_treino caiu → gap encolheu |
| H | **Binning no painel pooled** (cortes do `DecisionTreeClassifier` sobre o treino agregado dos 4) | `run_pipeline_multi` + `binning.py` | `BIN_DIST=True` | **Confirmou o veredito E**: só h=20d melhorou (−0,020 → **+0,005**); h=90d **piorou** (−0,044 → −0,081) e R²_treino subiu em todos → gap maior. `mma_dist_w200_bin0` domina (p~1e-39) mas **não generaliza**. Cópia preservada em `mma_ml_report_pooled_4tickers_binned.xlsx` |
| I | **OLS × rede neural (MLP)** sobre as MESMAS features/split/padronização (GGBR4) | `mlp_compare.py` (novo) | `MLP_HIDDEN=(8,)`, `MLP_ALPHA=0.01` | **A rede é PIOR**: R²_treino dispara (0,39/0,58/0,66) e R²_teste desaba (−0,43/−0,43/−0,46) vs OLS (−0,057/−0,135/−0,082). Mais flexibilidade só ajusta ruído — não faltava modelo, falta sinal |
| J | **Varredura de janelas [3..200]**, um modelo por janela (OLS + `DecisionTreeRegressor`), GGBR4 | `sweep_windows.py` (novo) | `SWEEP_WINDOWS=range(3,201)` | **Nenhuma janela escapa do ≈0.** Melhor janela OLS pula **163 → 27 → 26** entre h=20/45/90 (sinal real manteria a mesma janela); melhor R²_teste sempre ~0,04–0,06; médias +0,006/+0,001/−0,054. Árvore: picos maiores (0,10–0,12) mas **média fortemente negativa** (−0,089/−0,069/−0,189) e só ~10–14% das janelas >0 → **particionar a dist NÃO ajuda OOS**, é variância |
| K | **Afastamento extremo** (decis do z da dist, 10 anos) — GGBR4 | `extremos.py` (novo) | `PERIOD="10y"` | **Sinal aparente, amostra insuficiente.** Decil extremo negativo rende acima da base, e a assimetria é +12/12; MAS o teste tinha **1 episódio** (w=200), a monotonicidade **não** se reproduzia (decil 4 > decil 0) e o IC degenerava. Veredito: inconclusivo, motivou o item 5.2 |
| L | **Afastamento extremo com histórico completo** (26 anos) — GGBR4 | `extremos.py` | `EXTREMOS_PERIOD="max"` | **Primeiro resultado NÃO-NULO e não-frágil.** Ver seção dedicada abaixo |

### Resultado central (honesto)

O melhor estado (painel pooled) leva o **R²_teste de "claramente negativo" para ≈0** — ou seja, o
modelo deixou de ser *pior* que prever a média, mas **não criou edge**. A `mma`, sozinha, prevê ~nada
do retorno futuro contínuo desses blue chips. É um resultado *melhor* (parou de se enganar) sem ser
*lucrativo*. Lição viés-variância: **mais dados** (pooling) reduz variância; **mais liberdade**
(binning) aumenta variância e piora OOS.

> **⚠️ Este veredito vale para a MÉDIA CONDICIONAL LINEAR sobre TODOS os dias — e só para ela.**
> O experimento L (abaixo) mostrou que, **condicionando nas caudas**, existe sinal. As duas coisas
> não se contradizem: R² mede variância explicada em toda a amostra, e um efeito que vive em 10%
> dos dias quase não move esse número. Não confundir "a mma não prevê o retorno médio" com
> "a mma não diz nada" — a segunda afirmação está agora **refutada** pelos dados.

### 🔑 Achado L — afastamento extremo da mma (GGBR4, 26 anos) — 2026-08-22

**O primeiro resultado não-nulo e não-frágil do rebuild.** Artefatos: `src/output/extremos_GGBR4.xlsx`
(abas decis/regime/amplitude/assimetria por horizonte + dicionário), `extremos_features_GGBR4.xlsx`
(o df usado, com datas, faixa do dia e marca treino/embargo/teste), `extremos_GGBR4_{h}d.png`.

Histórico 2000→2026 (6.687 pregões). Treino 2001-09→2021-06, teste 2021-07→2026-07.

**O que sustenta o achado:**
- **Gradiente monotônico que se reproduz FORA da amostra** (w=26, h=20d, teste): decil 0 = **+5,5%**
  → decil 9 = **−1,9%**, decrescendo quase limpo. Com 10 anos isso *não* acontecia (o decil 4
  rendia mais que o 0) — foi o histórico longo que revelou a forma.
- **16 episódios independentes** e distintos (set/2021, fev/2022, jun/2022, fev/2023, out/2023,
  jan/2024, jun/2024, ago/2024, abr/2025, fev/2026…), **14 deles positivos**. É replicação real.
- **IC 95% (bootstrap de blocos) exclui o zero**: w=26 h=20d [+1,3%, +6,8%] (16 episódios);
  w=26 h=45d [+1,7%, +7,7%] (9); w=26 h=90d [+5,8%, +10,0%] (5); w=50 h=90d [+12,3%, +16,2%] (7).
- **Assimetria +12/12** (todas as janelas × horizontes), até +25pp no h=90d. O decil extremo
  *positivo* rende **negativo** no teste (−1,9% / −5,3% / −8,4%): reversão nas duas pontas.
- **Excesso sobre a taxa-base de +4,5 a +12pp** (base incondicional é só +1,1% a +3,7%) — não é o
  "GGBR4 subiu no período".

**As três ressalvas honestas (não omitir ao relatar):**
1. **A janela curta carrega a evidência, não a 90/200.** Com 26 anos o corte do decil ficou mais
   exigente e a `w200` sobrou com **17-18 dias / 2 episódios** e IC degenerado. A intuição do
   usuário sobre o *fenômeno* se confirmou; sobre a *janela* específica, não.
2. **Dependência de época.** No h=20d o TREINO (2001-2021, inclui 2008) deu **−0,7%** no decil
   extremo, contra +5,6% no teste (2021-2026). É um regime recente, não uma lei estável.
3. **Pode ser prêmio de risco, não anomalia.** Afastamento extremo = volatilidade alta; retorno
   maior depois pode ser compensação por risco. O item **4.3 (drawdown antes da recuperação)**
   é o teste que separa as duas leituras.

**O que FALHOU no desenho (registrar para não repetir):** o separador de regime (item 3.1,
`mma_slope` no dia do evento) **não discrimina** — "mma subindo" teve n=0..5 em todas as
combinações. Estar 2+ desvios abaixo da média de 200d e ter essa média ainda subindo são condições
quase incompatíveis por construção. Um teste macro de verdade precisa do índice (BOVA11).

### 📌 PRÉ-REGISTRO — qualidade e endividamento explicam a deriva? (22 de agosto de 2026)

**Escrito ANTES de rodar qualquer coisa. Nenhum resultado foi observado até este ponto.**

**De onde veio a hipótese.** Ao comparar GGBR4, USIM5 e CSNA3 (experimento M), separei duas coisas
que eu antes misturava: o **efeito de reversão** (quanto o decil mais afastado rende acima da
própria deriva do papel) e a **deriva** (quanto o papel rende em média, sem sinal nenhum). O efeito
de reversão foi parecido nos três (+5,0, +7,0, +5,0 pontos percentuais); a **deriva** foi o que
variou muito (+2,2%, −0,9%, −4,6%) — e variou na ordem que o usuário atribuiu a qualidade de gestão
e alavancagem. A hipótese dele: **fundamentos determinam a deriva, não a força da reversão.**

**O problema que este pré-registro existe para resolver.** A classificação de qualidade é uma
fotografia do presente, e a deriva seria medida no passado recente — a NATU3 ficou endividada
*durante* a janela medida. Isso é viés de antecipação entrando pela variável explicativa. Com uma
classificação contaminada, um acerto não prova nada (empresas que se deram mal ficaram endividadas);
só um erro seria informativo. A solução: **duas ordenações, uma delas anterior à janela de teste.**

**Desenho.** Oito empresas do Índice Bovespa, multissetorial. Janela de teste **fixa em calendário**
(a partir de 2021-01-01, alinhada ao fim de 2020, que é a data da ordenação A) — e não o corte
percentual, senão cada papel teria uma janela diferente e as derivas não seriam comparáveis.
Substituição da SUZB3 por **KLBN11** (a SUZB3 tem volume financeiro mediano zero e 60% de dias com
preço parado antes da fusão com a Fibria; histórico inutilizável). Descartadas por qualidade de
dados: LREN3, CYRE3, WEGE3, RADL3 (20% a 31% de dias com preço parado).

**ORDENAÇÃO A — como o usuário via as empresas no fim de 2020** (é a que vale como previsão real):

| # | ticker | qualidade | endividamento | justificativa do usuário |
|---|---|---|---|---|
| 1 | PETR4 | alta | baixa | Saindo de endividamento colapsante, gestão recuperando equilíbrio |
| 2 | VALE3 | alta | médio | Alto investimento em novas plantas no norte do país |
| 3 | BBDC4 | média | médio | Pronta para se modernizar, com dinheiro para investir. Muito envolvida em política |
| 4 | ITUB4 | alta | baixo | Meio perdida na estratégia, apesar de alta liquidez. Não rentabilizava bem |
| 5 | NATU3 | média | baixo | Fazendo aquisições e planejando expansão global |
| 6 | BRKM5 | média | médio | Dependente de petróleo, competente, vantagens estratégicas para gerar caixa |
| 7 | MRVE3 | média | baixo | Baixa dívida, iniciou expansão para os Estados Unidos |
| 8 | KLBN11 | média | alta | Dependente de investimentos pesados para crescer, setor muito competitivo |

**ORDENAÇÃO B — como o usuário as vê hoje** (a versão contaminada, serve de controle):

| # | ticker | qualidade | endividamento | justificativa do usuário |
|---|---|---|---|---|
| 1 | ITUB4 | alta | baixo | Estratégia clara de rentabilizar o patrimônio. Ainda se modernizou |
| 2 | VALE3 | média | baixo | Baixa dívida e entrando em outros minerais, inclusive terras raras |
| 3 | PETR4 | baixa | baixa | Petróleo caro gerando muito caixa. Dobrará a produção em 10 anos |
| 4 | BBDC4 | média | baixo | Saiu de fase endividada e com muita provisão; recuperou o retorno sobre patrimônio |
| 5 | KLBN11 | alta | alta | Gerando caixa, com boa desalavancagem, mas depende do preço da commodity |
| 6 | MRVE3 | média | média | Desalavancando. Os investimentos nos Estados Unidos deram errado |
| 7 | NATU3 | média | alto | Investimentos globais deram errado, quase quebrou. Gera muito caixa operacional |
| 8 | BRKM5 | baixa | alta | Dívida impagável, problemas não operacionais. Vai pedir recuperação judicial |

As duas ordenações têm correlação de postos de aproximadamente **0,62** — parecidas o bastante para
serem ambas plausíveis, diferentes o bastante para darem respostas distintas. Os casos decisivos são
**ITUB4** (4º → 1º), **KLBN11** (8º → 5º), **PETR4** (1º → 3º) e **NATU3** (5º → 7º).

**Nota de credibilidade:** a ordenação A contém pelo menos duas escolhas contrárias ao consenso da
época — ITUB4 em 4º (o Itaú era amplamente visto como o melhor banco em 2020) e PETR4 em 1º. Não
são posições que a retrospectiva sugeriria, o que reforça que a ordenação A não é racionalização.

**O que será medido:** a correlação de postos de Spearman entre cada ordenação e a **deriva
realizada** de 2021 a 2026 (a taxa-base de cada papel, sem sinal nenhum), por horizonte.

**Critério de decisão, fixado agora:**

| resultado | conclusão |
|---|---|
| A prevê tão bem quanto (ou melhor que) B | **poder preditivo real** — a contaminação não era o motor |
| só B prevê | era **contaminação** — a classificação de hoje conhece o desfecho |
| nenhuma prevê | hipótese **refutada** |

**Limite de poder, também fixado agora:** com oito empresas, a ordenação perfeita por acaso tem
probabilidade de 1 em 40.320. Mas as empresas **não são independentes** (compartilham o mercado
brasileiro e o ciclo de commodities), então o p-valor de Spearman será otimista. Correlação de posto
abaixo de ~0,7 não deve ser tratada como evidência forte, qualquer que seja o p-valor.

### 📊 RESULTADO do pré-registro acima (rodado 22 de agosto de 2026, após o registro)

**Correlação de postos de Spearman entre a ordenação prevista e a deriva realizada de 2021 a 2026:**

| horizonte | A (fim de 2020 — a previsão real) | B (hoje — contaminada) |
|---|---|---|
| 20 dias | **+0,714** (p = 0,047) | +0,857 (p = 0,0065) |
| 45 dias | **+0,714** (p = 0,047) | +0,857 (p = 0,0065) |
| 90 dias | **+0,762** (p = 0,028) | +0,905 (p = 0,0020) |

Deriva realizada, do melhor ao pior (90 dias): PETR4 (+14,6%), ITUB4 (+6,9%), VALE3 (+3,9%),
BBDC4 (+3,0%), KLBN11 (−0,0%), NATU3 (−0,1%), MRVE3 (−3,0%), BRKM5 (−4,5%).

**Contra o critério fixado antes: resultado INTERMEDIÁRIO, que os meus critérios não previam.**
As duas ordenações preveem, mas B prevê consistentemente melhor (cerca de +0,15 de correlação).
Meu pré-registro era binário e a realidade veio contínua — é um defeito do meu desenho, não um
resultado ambíguo dos dados. Registrado como está, sem reinterpretação conveniente.

**Teste de sensibilidade (não pré-registrado — feito depois, e por isso vale menos):**

| exclusão | A (20/45/90 dias) | B (20/45/90 dias) |
|---|---|---|
| nenhuma | 0,714 / 0,714 / 0,762 | 0,857 / 0,857 / 0,905 |
| **sem PETR4** | **0,571 / 0,571 / 0,643** | 0,893 / 0,893 / **0,964** |
| sem BRKM5 | 0,750 / 0,750 / 0,786 | 0,893 / 0,893 / 0,857 |

**A ordenação A é carregada pela PETR4.** Sem ela, cai para 0,57–0,64 — abaixo do limiar de 0,7 que
eu mesmo fixei antes de rodar. A ordenação B, ao contrário, fica **mais forte** sem a PETR4 (0,96 em
90 dias), que é a assinatura típica de retrospectiva.

**Confundidor macroeconômico não resolvido (a alternativa mais forte):** a janela 2021-2026 no
Brasil teve juros altos e petróleo caro. Isso favorece petróleo (PETR4, 1º) e bancos (ITUB4 2º,
BBDC4 4º) e prejudica construção (MRVE3, 7º) e petroquímica alavancada que compra nafta (BRKM5, 8º).
A ordenação pode estar medindo **exposição macroeconômica ao regime do período**, e não qualidade de
gestão — e o próprio usuário invocou macro nas justificativas ("petróleo muito caro" a favor da
PETR4, "petróleo alto" contra a BRKM5). Com oito empresas de um só país em um só ciclo, as duas
explicações não se separam.

### ⚠️ Achado L ENFRAQUECIDO: a reversão à média não generalizou

Ao rodar o mesmo estudo nestas oito empresas multissetoriais, o **efeito de reversão** caiu muito:

| amostra | proporção com excesso positivo | excesso médio |
|---|---|---|
| siderúrgicas (GGBR4, USIM5, CSNA3) | **35/36** | +5,0 a +7,0 pontos percentuais |
| oito empresas diversas | **67/96 (70%)** | **+0,9 a +2,4 pontos percentuais** |

Excesso médio por papel: MRVE3 +5,4%, VALE3 +3,7%, BRKM5 +3,6%, ITUB4 +3,4%, KLBN11 +2,2%,
BBDC4 +2,1%, **PETR4 −1,9%, NATU3 −6,9%**.

**Conclusão:** o efeito forte do achado L parece ser **específico da siderurgia** — setor cíclico,
de alta volatilidade e ligado a commodities — e não um fenômeno geral da B3. Em duas das oito
empresas ele é francamente negativo. Registrar isso ao lado do achado L: ele não foi refutado, mas
seu alcance é muito menor do que a primeira leitura sugeria.

Observação sugestiva (não testada): as maiores reversões aparecem em papéis de deriva ruim (MRVE3,
BRKM5) e a PETR4, de melhor deriva, tem reversão negativa. Isso é compatível com **prêmio de risco**
— o excesso seria compensação por segurar posição em empresas problemáticas — mais do que com
ineficiência de mercado. O item 4.3 do icebox (drawdown antes da recuperação) é o teste disso.

### 📌 PRÉ-REGISTRO — o efeito acompanha a volatilidade do setor? (22 de agosto de 2026)

**Escrito ANTES de rodar. Nenhum resultado deste teste foi observado.**

**Motivo.** O efeito de reversão foi forte na siderurgia (+5 a +7 pontos percentuais, 35/36) e fraco
nas oito empresas multissetoriais (+0,9 a +2,4, 67/96). Duas explicações concorrem: (a) o efeito
acompanha **volatilidade e ciclicidade** — seria prêmio de risco; (b) o resultado da siderurgia foi
sorte. Testar um setor **defensivo e de baixa volatilidade** discrimina as duas.

**Grupo escolhido: bancos** — ITUB4, BBDC4, BBAS3, SANB11. Quatro nomes, a melhor qualidade de dados
da bolsa (2% a 5% de dias com preço parado, 28 a 210 milhões de reais por dia) e volatilidade anual
de **33% a 41%**, contra cerca de **50%** das siderúrgicas.

**Correção metodológica:** a siderurgia será **re-rodada junto**, na mesma janela de calendário
(a partir de 2021-01-01), porque a rodada anterior usou corte percentual e os números não seriam
comparáveis. Os sete papéis passam pelo mesmo protocolo, no mesmo período.

**Candidatas reprovadas por qualidade de dados** (registrado para não repetir a tentativa):
CMIG4 (volatilidade anual de 177%) e CPFE3 (355%) — valores impossíveis para distribuidoras de
energia, quase certamente desdobramentos não ajustados no histórico; ENGI11 e CPFE3 (25% de dias com
preço parado); TEND3 (40%); CYRE3 (20%); DIRR3 e JHSF3 (menos de 4 milhões de reais por dia).
MRFG3, JBSS3 e BRFS3 não baixam (mudanças societárias de 2025). **Lição: liquidez alta não garante
dado limpo — a volatilidade anual precisa entrar na verificação, foi ela que denunciou CMIG4/CPFE3.**

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** excesso de **+1 a +3 pontos percentuais**
nos bancos, contra +5 a +7 da siderurgia — positivo, porém nitidamente menor. Pista parcial que a
motiva: na rodada das oito empresas, ITUB4 deu +3,4% e BBDC4 +2,1%, cerca de metade da siderurgia.

**Critério de decisão, fixado agora:**

| resultado | conclusão |
|---|---|
| bancos nitidamente abaixo da siderurgia | efeito acompanha volatilidade → sustenta **prêmio de risco** |
| bancos ≈ siderurgia (+5 a +7) | previsão do assistente **errada**; efeito é geral e o resultado fraco das oito precisa de outra explicação |
| bancos ≈ zero ou negativo | efeito ainda mais restrito do que se pensava |

### 📊 RESULTADO — siderurgia versus bancos, mesma janela (22 de agosto de 2026)

**Excesso médio sobre a deriva do próprio papel** (sete papéis, janela de calendário 2021→2026):

| horizonte | siderurgia | bancos | razão |
|---|---|---|---|
| 20 dias | +3,33% | +0,60% | 5,5× |
| 45 dias | +3,63% | +1,34% | 2,7× |
| 90 dias | +7,39% | **+5,58%** | **1,3×** |
| média | +4,78% | +2,51% | 1,9× |

Por papel: GGBR4 +6,46%, SANB11 +4,85%, USIM5 +4,06%, CSNA3 +3,84%, ITUB4 +3,39%, BBDC4 +2,11%,
**BBAS3 −0,32%**.

**Veredito sobre a previsão do assistente (registrada antes):** *parcialmente correta.* A direção
acertou (bancos abaixo da siderurgia) e a faixa dos bancos acertou (previ +1 a +3; deu +2,5 de
média). **Errou** em duas coisas: a siderurgia veio **abaixo** da faixa prevista (+4,8, não +5 a +7 —
a re-rodada na janela de calendário baixou os números), e a **convergência em 90 dias não foi
prevista** — ali os bancos quase alcançam a siderurgia.

**🔴 O MECANISMO QUE EU PROPUS FOI REFUTADO.** Eu atribuí o efeito a volatilidade (prêmio de risco).
Testando isso diretamente, papel a papel, contra a volatilidade anual medida na própria janela:

| papel | volatilidade 2021-2026 | excesso |
|---|---|---|
| GGBR4 | 32,6% | +6,46% |
| SANB11 | **27,5%** | **+4,85%** |
| USIM5 | 43,7% | +4,06% |
| CSNA3 | **48,0%** | +3,84% |
| ITUB4 | 25,6% | +3,39% |
| BBDC4 | 29,7% | +2,11% |
| BBAS3 | **27,6%** | **−0,32%** |

Correlação de postos entre excesso e volatilidade: **ρ = +0,25, p = 0,59** — indistinguível de zero.
O caso decisivo: **SANB11 e BBAS3 têm volatilidade praticamente idêntica (27,5% e 27,6%) e excessos
opostos (+4,85% e −0,32%)**. Volatilidade não explica o efeito. A leitura de prêmio de risco, na
forma que eu propus, está morta — o item 4.3 continua valendo, mas não como confirmação desta via.

**O que de fato replicou:** o efeito **apareceu nos bancos**, contrariando a leitura de que era
específico da siderurgia. Em 90 dias, os quatro bancos são positivos e o grupo fica a 1,3× da
siderurgia. Ou seja, o achado L é **mais amplo** do que a rodada das oito empresas sugeria — a
fraqueza daquela rodada vinha de dois papéis específicos (PETR4 −1,9%, NATU3 −6,9%), não de ausência
geral do fenômeno.

**A regularidade mais robusta encontrada até agora:** o excesso **cresce monotonicamente com o
horizonte em 7 de 7 papéis**, sem exceção. Ressalva honesta: parte disso é mecânica — o retorno de
90 dias tem cerca de 2,1× a dispersão do de 20 dias, então qualquer diferença condicional escala
junto. O crescimento observado (3× a 4×) é maior que o mecânico (2,1×), mas não dramaticamente.

**Heterogeneidade dentro do grupo ≥ heterogeneidade entre grupos:** SANB11 (banco) supera dois dos
três siderúrgicos, e BBAS3 (banco) fica muito abaixo de todos eles. O rótulo setorial é um preditor
fraco do efeito. **Ainda não sabemos o que separa BBAS3 de SANB11.**

### 📊 VARREDURA DO GRADIENTE DOS DECIS — 198 janelas × 7 papéis (22 de agosto de 2026)

Módulo `sweep_decis.py`. Métrica: correlação de postos entre índice do decil e retorno futuro médio,
sinal invertido (positivo = decil mais afastado para baixo rende mais). Janela de teste 2021→2026.

**O que ficou SÓLIDO:**

1. **O gradiente é positivo no espectro INTEIRO de janelas**, em 6 dos 7 papéis. 3.516 de 4.158
   combinações (84,6%) positivas fora da amostra. Em h=20d, cada faixa de janela tem 5 a 7 dos 7
   papéis positivos. **Não há janela mágica — o efeito é amplo e insensível à janela.**
2. **Existe também no treino**, mais fraco: 60,7% / 76,3% / 83,8% positivo (h=20/45/90) contra
   82,7% / 83,2% / 87,8% no teste. Não é assinatura de superajuste (que seria treino ≫ teste), e sim
   de **dependência de época** — o período recente tem mais do efeito que 2000-2020.
3. **Em h=20d e h=45d, janelas mais longas dão gradiente mais forte**, e a tendência vale por papel
   (correlação de postos janela→gradiente positiva em **6 dos 7** papéis nos dois horizontes).

**O que NÃO ficou (e corrige leituras anteriores minhas):**

1. **🔴 Não existe janela ótima identificável.** O pico de cada papel cai em lugar diferente, e o
   mesmo papel muda de pico conforme o horizonte: CSNA3 pica em 13 / 130 / 27; SANB11 em 77 / 122 /
   7; BBAS3 em 109 / 87 / 15. **O "máximo em w≈120-150" da média é artefato de somar 7 curvas
   ruidosas** — a média de curvas ruidosas produz um morro suave que nenhuma delas tem.
2. **🔴 Em h=90d a tendência da janela some ou inverte**: só 3 dos 7 papéis mantêm correlação
   positiva entre janela e gradiente (BBAS3 −0,31, CSNA3 −0,32, ITUB4 −0,46). A regra "janela mais
   longa é melhor" **não vale no horizonte longo**.
3. **🔴 ERRO DE MÉTODO MEU, registrado:** antes de rodar eu escrevi que "curva suave ao longo das
   janelas indica estrutura". **Isso está errado.** Janelas vizinhas compartilham ~99% dos dados,
   então seus gradientes são obrigatoriamente parecidos — a suavidade é **mecânica** e ocorre com ou
   sem sinal. Ruído suave continua sendo ruído. A variação média entre janelas vizinhas (0,024 a
   0,034, contra dispersão total de ~0,37) confirma que a medida é estável, **não** que o efeito é
   real. Não usar suavidade como evidência em nenhuma análise futura.
4. **USIM5 contradiz**: gradiente médio −0,095, e correlação janela→gradiente negativa nos dois
   horizontes curtos. Um dos sete papéis vai na direção oposta, e não sabemos por quê.

**Cautela interpretativa:** o gradiente positivo em janelas muito curtas (3 a 25 dias, +0,24 em
h=20d) provavelmente é o **efeito de reversão de curto prazo** já conhecido na literatura, ligado a
microestrutura e ao repique entre pontas de compra e venda. Não há razão para supor que seja o mesmo
fenômeno das janelas de 150-200 dias. Duas coisas distintas podem estar somadas na mesma métrica.

**Consequência prática para a busca:** a pergunta "qual janela da média móvel usar?" tem como
resposta **"quase não importa"** — o que é, em si, mais robusto do que um ótimo estreito seria (um
pico agudo teria mais chance de ser superajuste). Mas também significa que **não há ganho a extrair
ajustando a janela**.

### 📊 TRIAGEM DOS 70 TICKERS LÍQUIDOS (22 de agosto de 2026)

Módulos novos: `qualidade_dados.py` (peneira) e `triagem.py` (perfil das DUAS caudas em retorno
absoluto). Fonte: `scripts legados/src/entrada/tickers_liquidos.xlsx`. Janela de teste 2021→2026.

**Filtro de qualidade: 42 aprovados de 70** (após a correção do treino útil — ver abaixo).
Reprovados por: **treino insuficiente** (13) ASAI3, BRAV3, CEAB3, CMIN3, CXSE3, RDOR3, RECV3,
ROXO34, VAMO3 (zero pregões úteis), HAPV3 (212), VBBR3 (242), IRBR3 (401), BPAC11 (507);
**volatilidade impossível** SUZB3 (408%), BRKM5 (4916%), CMIG4 (177%) — desdobramentos não
ajustados; **preço parado** UGPA3 (37%), RADL3 (31%), WEGE3 (29%), LREN3 (24%), CYRE3 (20%);
**liquidez** SMAL11, JHSF3, ALOS3, DIRR3, POMO4, SLCE3; IBOV11 não existe na fonte.

**🔧 Correção do "treino útil" (aplicada em 22/08/2026, após pergunta do usuário).** A primeira
rodada usou `period="max"` em todos, mas **"max" significa coisas diferentes por papel** — os
históricos vão de 2.069 a 6.687 pregões. Como a janela de teste é fixa em 2021-01-01, histórico
curto vira **treino curto**, e é o treino que define os cortes de decil. Pior: o aquecimento
consome **451 pregões** (média móvel de 200 + desvio móvel de 252). O HAPV3, com 2.069 pregões
aparentemente suficientes, sobrava com **212** — 21 observações por decil.
Consequências: (a) `qualidade_dados.treino_util` agora calcula o que sobra e reprova abaixo de 750;
(b) 9 papéis que antes **sumiam em silêncio** entre a peneira e o perfil agora são reprovados com
motivo explícito; (c) 4 papéis que passavam com treino de 212 a 507 pregões saíram. Antes: 55
aprovados e 46 perfis, sem explicação para a diferença. Agora: **42 aprovados e 42 perfis
completos**. Lição: verificar o número que a análise realmente consome, não o que a fonte entrega.

**🔴 O lado VENDIDO não se sustenta — pergunta respondida com dado.** O decil ALTO é negativo em
termos absolutos em apenas **20/42, 19/42 e 22/42** papéis (h=20/45/90) — ou seja, ~48%, um cara ou
coroa. Retorno absoluto mediano do decil alto: −0,54%, −1,30%, −2,19%. Em contraste, o **excesso**
sobre a base do próprio papel é consistentemente negativo (−1,5%, −2,9%, −7,2%). Confirma a
distinção levantada antes de medir: **render menos que a própria média não é cair.** Nenhuma tela
deste projeto deve emitir sinal de venda.

**Lado comprado replica amplamente:** excesso positivo em **39/42, 38/42, 36/42** papéis; mediana
+2,35%, +3,02%, +6,18%. Gradiente positivo em 35/42, 34/42, 38/42 (mediana +0,405 / +0,412 / +0,701).
(Números da rodada corrigida, com treino útil exigido; as contagens anteriores sobre 46 papéis
incluíam quatro com cortes de decil não confiáveis.)

**🔑 O achado que mais importa: o efeito está no ÍNDICE.** O BOVA11 mostra excesso positivo do decil
baixo nas **12 de 12** combinações de janela e horizonte (+1,1% a +13,4%) e gradiente positivo em
11 de 12. **Isso significa que o fenômeno é de MERCADO INTEIRO, não de seleção entre papéis.**

Consequência decisiva para a interpretação: **os 46 papéis não são 46 evidências independentes — são
46 vistas da mesma coisa.** Quando o mercado brasileiro cai muito abaixo da sua média móvel, ele
volta; cada componente herda isso. O número honesto de observações é o do BOVA11: **3 a 13 episódios
independentes**. Toda a "replicação transversal" acumulada até aqui vale muito menos do que parecia.

Consequência para a TELA: uma tela mostrando 46 papéis marcados ao mesmo tempo exibe **um sinal
repetido 46 vezes**, não 46 oportunidades. Sem deixar isso explícito, ela induz o leitor a achar que
tem 46 apostas independentes quando tem uma só. A tela precisa mostrar o estado do índice primeiro.

**Lição de processo:** a peneira de qualidade deveria ter rodado ANTES do teste pré-registrado das 8
empresas — a BRKM5 estava lá. A corrupção da BRKM5 é de 2002-2003, **fora** da janela de teste, então
a deriva medida (2021-2026) e o resultado do pré-registro **permanecem válidos**; mas os cortes de
decil daquele papel, calculados no treino, ficam suspeitos. Rodar `avalia_qualidade` antes de tudo.

### 🔑 Achado N — o setup por papel NÃO é identificável (GGBR4, 30 de agosto de 2026)

Módulo `setup_por_papel.py` (invólucro de entrada e saída) sobre duas funções puras novas em
`sweep_decis.py`: `melhor_setup` e a extensão de `sweep_gradiente` com episódios e intervalo de
confiança. Artefato: `src/output/setup_por_papel_GGBR4.xlsx` (abas `escolha`, `varredura`,
`dicionário`). Testes: 67 verdes, quatro deles novos.

**A premissa testada, do usuário:** *"não faz sentido produzir um modelo que acompanha a SANB11 com
horizonte 45 e janela 90 quando há outro setup de melhor acurácia"* — ou seja, cada papel tem o seu
próprio par (janela, horizonte). Junto veio a revisão de uma premissa nossa: a reversão de
curtíssimo prazo ligada à microestrutura do mercado, antes descartada, passou a interessar, e por
isso a varredura ganhou os horizontes de 1, 3, 5 e 10 pregões.

**O desenho que separa escolha de avaliação.** Varrer 198 janelas × 7 horizontes e reportar a
melhor produz número bonito até em dados aleatórios: o máximo de 1.386 medidas ruidosas é grande
por construção. Então a janela é escolhida pelo gradiente medido **no treino** (2000→2020), com
peneira de no mínimo oito episódios independentes no treino, e o número reportado é o que essa
mesma janela produziu **no teste** (2021→2026), sem retoque. Três referências ao lado: a janela 90
em uso na tela, a mediana de todas as janelas, e o máximo do teste — este último apenas como
**teto do superajuste**, para dimensionar quanto da diferença seria sorte.

| horizonte | janela escolhida | gradiente treino | gradiente teste | excesso | episódios | intervalo de confiança | janela 90 no teste | mediana das janelas |
|---|---|---|---|---|---|---|---|---|
| 1 | 194 | 0,770 | 0,564 | +0,37% | 4 | [−0,83%, +1,80%] | 0,673 | 0,576 |
| 3 | 7 | 0,697 | 0,188 | +0,28% | 59 | [−0,48%, +1,35%] | 0,697 | 0,721 |
| 5 | 50 | 0,818 | 0,903 | +1,11% | 13 | [−0,14%, +2,40%] | 0,758 | 0,794 |
| **10** | **75** | 0,564 | 0,794 | **+2,59%** | 5 | **[+1,02%, +4,02%]** | 0,830 | 0,855 |
| 20 | 190 | 0,782 | 0,927 | +4,51% | **2** | sem intervalo | 0,818 | 0,891 |
| 45 | 195 | 0,830 | 0,539 | +9,71% | **2** | sem intervalo | 0,358 | 0,564 |
| 90 | 196 | 0,745 | 0,903 | +11,39% | **2** | sem intervalo | 0,867 | 0,879 |

**🔴 A premissa NÃO passou. Quatro razões, em ordem de força:**

1. **A escolha não bate quem não escolhe.** A janela escolhida no treino superou a janela 90 em
   4 de 7 horizontes e superou a **mediana de todas as janelas** em apenas 3 de 7. Escolher deu o
   mesmo que não escolher. Pelo excesso, o placar é 3 melhores, 2 piores, 2 empates.
2. **O critério é monotônico na janela, não tem pico.** A correlação de postos entre janela e
   gradiente **no treino** é +0,70 a +0,86 nos horizontes 1, 20, 45 e 90 — "escolher a melhor
   janela" virou, na prática, "escolher a maior janela disponível". Quatro das sete escolhas caíram
   em 190–196, na **borda** da varredura. Estendendo a varredura até 400 (diagnóstico avulso), o
   ótimo do treino continua fugindo, agora para 330–340. Um ótimo que anda com a borda não é ótimo.
3. **A ordenação das janelas não sobrevive ao teste.** Correlação de postos entre gradiente de
   treino e de teste, entre as 198 janelas: +0,41 / +0,23 / **+0,01** / +0,32 / +0,17 / +0,38 nos
   horizontes de 1 a 45. Só o horizonte de 90 dias tem +0,74 — e é justamente onde o critério apenas
   pede a maior janela, que não precisa de busca nenhuma.
4. **Onde o efeito é grande, o `n` é 1.** Além da janela 220, **o decil extremo inteiro do teste é
   um único episódio** nos quatro horizontes. O gradiente de 0,9 ali é um evento repetido, não uma
   medida. Foi por isso que os intervalos de confiança dos horizontes 20, 45 e 90 saíram vazios.

**O que sobrou de pé:** um único setup dos sete tem intervalo de confiança excluindo o zero —
**horizonte 10, janela 75**, excesso de +2,59% em 5 episódios, intervalo [+1,02%, +4,02%]. Com sete
tentativas a 95%, um acerto é pouco acima do que o acaso entrega; vale como pista, não como achado.

### 📊 Episódios contra tamanho do efeito — a pergunta respondida

O usuário pediu para pesar "muitos episódios com retorno mediano contra raríssimos episódios com
retorno grande". A resposta é uma **troca monotônica, dentro de cada horizonte**, e a correlação de
postos entre episódios e excesso é **negativa nos sete** (−0,15 a −0,87):

| faixa de janela | episódios (mediana, h=45) | excesso médio no teste (h=45) |
|---|---|---|
| 3 a 10 | 6 | +0,81% |
| 11 a 25 | 9 | +2,60% |
| 26 a 50 | 10 | +5,11% |
| 51 a 100 | 4 | +4,72% |
| 101 a 150 | 2 | +6,17% |
| 151 a 200 | 2 | +9,60% |

A leitura correta **não** é "poucos episódios mentem". A troca é real e tem sentido econômico: janela
mais longa define um afastamento mais profundo e mais raro, e a volta depois dele é maior. O que a
troca decide é outra coisa — **qual das duas pontas dá uma estimativa confiável**, e isso quem
responde é o intervalo de confiança, que já devolve ausência de intervalo quando a amostra não
comporta três blocos. Regra prática que fica: **abaixo de cinco episódios independentes não se
reporta efeito**, por maior que ele pareça.

### 📊 A ponta curta foi testada e está vazia (GGBR4)

Os horizontes de 1 a 10 pregões entraram justamente para não descartar a reversão de curtíssimo
prazo por decreto. Medida, ela não está lá — janelas de 3 a 10 dias, no papel com 26 anos de
histórico:

| horizonte | 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| gradiente dos decis (teste) | −0,152 | +0,297 | −0,038 | −0,161 | +0,658 |
| excesso do decil extremo | −0,03% | +0,14% | −0,03% | −0,39% | +1,52% |

Zero até o horizonte de 10 pregões, e o efeito só aparece a partir de 20. Isso **corrige** a cautela
que eu havia registrado em 22/08: o gradiente positivo das janelas curtas não é microestrutura de
poucos dias, porque ele não existe nos horizontes de poucos dias. Seja o que for, precisa de pelo
menos um mês para se manifestar — o que o aproxima do mesmo fenômeno das janelas longas, não o
separa dele.

**Consequência para a tela:** nada muda. O par (90, 45) continua sendo escolha defensável num espaço
sem ótimo, e agora com um teste explícito mostrando que buscar setup por papel não entrega ganho.

### 🔑 Achado O — trocando o alvo: proteção contra perda, com o máximo de episódios (30/08/2026)

**A redefinição, do usuário:** *"o melhor setup é aquele que protege de perder com o maior número de
episódios. O excesso não importa. Importa o intervalo de confiança de que o evento não virará
negativo."* E, como corolário: se todos os setups devolvem a mesma coisa, vence o que reúne mais
episódios, porque é ele que comporta receber um segundo parâmetro depois (um nó de árvore).

É um alvo melhor que o do Achado N. O anterior perseguia o efeito mais forte, e o efeito mais forte
mora exatamente onde há um ou dois episódios — a busca terminava sempre onde nada pode ser medido.

**Como a proteção passou a ser medida.** No nível do **episódio**, não do dia: cada episódio vale
uma observação (o retorno médio dele saiu positivo, sim ou não), e o intervalo é o binomial exato
(Clopper-Pearson) sobre esse número. Isso dispensa o bootstrap e faz a exigência de amostra agir
sozinha — dois acertos em dois episódios dão limite inferior de 0,16, e os setups degenerados se
eliminam sem regra extra.

**A barra é a taxa-base, não a moeda honesta.** Primeira versão usava 0,5 e escolhia, no horizonte
de 10 pregões, um setup com 44 episódios e proteção de 68% — contra uma taxa-base de 55,5% e limite
inferior de 52,4%. Ou seja, protegia **menos que não fazer nada**, com confiança. A barra efetiva
passou a ser a maior entre 0,5 e a taxa-base do próprio papel no mesmo período. Corrigido em
`setup_mais_protegido`, com teste.

| horizonte | janela | episódios | positivos | proteção | limite inferior | taxa-base | ganho | excesso | aprovados |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 5 | **84** | 52 | 61,9% | 50,7% | 49,5% | +12,4 pp | +0,08% | 63/198 |
| 3 | 4 | **77** | 50 | 64,9% | 53,2% | 53,2% | +11,8 pp | +0,10% | 66/198 |
| 5 | 21 | 23 | 18 | 78,3% | 56,3% | 54,8% | +23,5 pp | +0,19% | 37/198 |
| **10** | **32** | 16 | 15 | **93,8%** | **69,8%** | 55,5% | **+38,2 pp** | +1,58% | 27/198 |
| 20 | 14 | 21 | 17 | 81,0% | 58,1% | 57,1% | +23,8 pp | +2,60% | 33/198 |
| **45** | — | — | — | — | — | 57,3% | — | — | **0/198** |
| 90 | 38 | 7 | 7 | 100% | 59,0% | 54,5% | +45,5 pp | +8,70% | 13/198 |

**O que muda com o alvo novo:**

1. **Agora existem setups aprovados** — 13 a 66 por horizonte, contra o resultado do Achado N, em
   que a busca não entregava ganho nenhum. A diferença não é dos dados, é do alvo: o gradiente e o
   excesso mediam o tamanho do efeito; a proteção mede a **consistência**, que é o que sobrevive.
2. **🔴 O horizonte de 45 pregões — o da tela — é o único com ZERO aprovados.** ⚠️ **CORRIGIDO pelo Achado P:** com validação encadeada são 70 aprovados. O zero era escassez de amostra da janela 2021-2026, não propriedade do horizonte. O parágrafo abaixo fica como registro do que a divisão única mostrava. Nenhuma das 198
   janelas protege acima da taxa-base com confiança de 95% naquele horizonte. O melhor deles
   (janela 30, 10 episódios, proteção de 90%) tem limite inferior de 55,5% contra taxa-base de
   57,3%. Isso é um resultado negativo direto sobre o par em produção.
3. **A ponta curta NÃO está vazia — corrige o que registrei no Achado N.** Lá eu concluí, pelo
   gradiente e pelo excesso, que os horizontes de 1 a 10 pregões não tinham nada. Sob a proteção
   eles têm: horizonte de 1 pregão com janela 5 protege 61,9% contra taxa-base de 49,5%, em **84
   episódios independentes**. O efeito é economicamente desprezível (+0,08%, abaixo de qualquer
   custo de operação) — que é exatamente por que o critério antigo não o via — mas a direção é
   consistente e a amostra é a maior de todas.
4. **A troca continua, agora navegável.** O ganho de proteção sobre a taxa-base cresce
   monotonicamente com a janela (+11 pontos percentuais nas janelas de 3 a 10; +45 nas de 151 a
   200) enquanto os episódios despencam (mediana de 69 para 2). A barra mais a regra do máximo de
   episódios aterrissa no meio, que é onde as duas coisas coexistem.

**Para o próximo passo (segundo nó da árvore):** um nó binário parte a amostra em duas. O setup do
horizonte de 10 pregões, com 16 episódios, viraria dois ramos de ~8 — fino demais. Os que comportam
um nó são os de 77 a 84 episódios (horizontes de 1 e 3 pregões), e o custo de escolhê-los é que o
efeito protegido ali é pequeno demais para operar sozinho. Essa é a decisão a tomar antes de
correlacionar com o BOVA11 ou com volume.

### ⚠️ Correção ao Achado N — a escolha por gradiente é instável entre execuções

Duas execuções do mesmo código, com minutos de diferença, deram escolhas diferentes no horizonte de
3 pregões: **janela 7 (gradiente de teste 0,188)** na primeira, **janela 173 (gradiente de teste
0,830)** na segunda. A tabela do Achado N registra a primeira; a planilha atual traz a segunda.

A causa está no empate: no treino daquele horizonte, os oito melhores gradientes são 0,6970 (janelas
173 e 182), 0,6848 (janelas 6 e 29) e 0,6606 (janelas 7, 174, 176). Uma revisão minúscula na série
do provedor de dados reordenou empates de terceira casa decimal — e a escolha pulou da ponta mais
curta do espectro para a mais longa, mudando o número reportado em 0,64.

Não é bug: é a demonstração mais limpa possível de que **o máximo entre 198 valores quase empatados
não é um objeto estável**. Reforça o veredito do Achado N em vez de enfraquecê-lo, e vale como
lição de método: quando o critério é um argumento de máximo sobre muitos candidatos parecidos,
reportar a estabilidade entre execuções é parte do resultado.

### 🔑 Achado P — validação encadeada: a proteção atravessa as épocas, o excesso não (30/08/2026)

Função nova `sweep_gradiente_encadeado` em `sweep_decis.py`, mais `divide_por_janela_calendario`
(teste fechado nos dois lados). Cinco divisões sucessivas, **treino acumulado**, cortes de decil
recalculados em cada uma — a disciplina anti-vazamento fica mais estrita, não menos.

**O problema que ela resolve.** Com uma divisão só, o teste da GGBR4 cobre 1.409 dos 6.691 pregões:
**79% da história nunca verificava nada**, servia apenas para calibrar cortes. Não faltava dado —
`EXTREMOS_PERIOD` já é `"max"` desde 22/08 — faltava janela de teste. Somando as cinco divisões o
teste vai a **5.137 pregões**, 3,6 vezes mais.

| horizonte | janela | episódios | positivos | proteção | limite inferior | taxa-base | excesso | aprovados | por época (acertos de episódios) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | **354** | 204 | 57,6% | 52,3% | 44,6% | −0,12% | 181/198 | 29/45 · 47/85 · 46/88 · 44/65 · 38/71 |
| 3 | 3 | 326 | 191 | 58,6% | 53,0% | 47,5% | −0,01% | 193/198 | 25/40 · 44/77 · 41/77 · 36/61 · 45/71 |
| 5 | 3 | 259 | 165 | 63,7% | 57,5% | 48,9% | +0,24% | 192/198 | 25/32 · 38/62 · 35/62 · 36/49 · 31/54 |
| 10 | 6 | 142 | 94 | 66,2% | 57,8% | 50,5% | −0,02% | 139/198 | 14/17 · 22/33 · 15/31 · 17/23 · 26/38 |
| 20 | 10 | 73 | 50 | 68,5% | 56,6% | 52,6% | +0,23% | 95/198 | 12/13 · 9/13 · 7/12 · 8/15 · 14/20 |
| 45 | 15 | 37 | 27 | 73,0% | 55,9% | 55,8% | −0,18% | **70/198** | 9/9 · 4/6 · 3/6 · 6/8 · 5/8 |
| **90** | **37** | 20 | **18** | **90,0%** | **68,3%** | 53,9% | **+2,82%** | 62/198 | 4/4 · 2/3 · 2/3 · 4/4 · 6/6 |

**1. ⚠️ CORREÇÃO ao Achado O: o horizonte de 45 pregões não é estéril.** Lá registrei "zero
aprovados em 198" e li isso como resultado negativo sobre o par em produção. Com o teste
multiplicado são **70 aprovados**. O zero era escassez de amostra da janela 2021-2026, não uma
propriedade do horizonte. A leitura correta é mais branda: naquele horizonte a evidência exige mais
história para aparecer, e ela aparece.

**2. A ressalva de dependência de época, aberta desde 22/08, está respondida — e a resposta se
divide em duas.** A coluna por época mostra a proteção **acima da taxa-base em todas as cinco
divisões**, em todos os horizontes. Inclui 2006-2009, que contém 2008. Não é regime recente.

Mas o **excesso** colapsa: −0,12% / −0,01% / +0,24% / −0,02% / +0,23% / −0,18% / +2,82%. Em
2021-2026 os mesmos setups davam +1,58%, +2,60% e +8,70%. Ou seja:

> **A frequência de ganhar sobrevive a vinte anos. O tamanho do ganho não.**

O decil extremo acerta mais vezes que a taxa-base e, mesmo assim, rende o mesmo que qualquer dia —
muitos ganhos pequenos compensados por perdas raras e grandes. É o achado mais desconfortável e
mais sólido da série, e ele reconcilia o Achado L com o resultado nulo do coeficiente de
determinação: sempre houve estrutura na **direção**, nunca na **média**.

**3. O efeito é amplo, não pontual.** De 62 a 193 das 198 janelas passam da barra, conforme o
horizonte. Confirma "não existe janela mágica" da varredura de 22/08, com o sinal invertido: não é
que nenhuma janela funcione, é que quase todas funcionam um pouco.

**4. O destaque:** horizonte de 90 pregões, janela 37 — **18 de 20 episódios positivos em 26 anos**,
positivo nas cinco épocas (4/4, 2/3, 2/3, 4/4, 6/6), limite inferior de 68,3% contra taxa-base de
53,9%, e o único com excesso relevante (+2,82%). É o candidato mais forte que o projeto produziu sob
protocolo honesto.

**Ressalvas a não omitir:**
- Parte do salto no número de aprovados é **mecânica**: mais dias de teste estreitam o intervalo, e
  a taxa-base de vinte anos é menor que a de 2021-2026 (44,6% contra 49,5% no horizonte de 1
  pregão), o que abaixa a barra por dois caminhos ao mesmo tempo.
- A regra "mais episódios entre os aprovados" agora escolhe **sempre a janela mais curta**, e é lá
  que a proteção é mais fraca. No horizonte de 1 pregão a escolhida protege 57,6%, enquanto janelas
  de 100 a 150 chegam a 85% com menos episódios. A regra continua correta para o objetivo declarado
  (sustentar um segundo nó de árvore), mas a decisão entre "muitos episódios fracos" e "poucos
  episódios fortes" voltou, agora numa faixa em que as duas pontas são mensuráveis.
- ~~Falta o teste do treino móvel~~ — **feito, ver Achado P.2 logo abaixo:** a proteção sobrevive
  à recalibração recente em 6 dos 7 setups.

### 🔑 Achado P.2 — treino móvel: os cortes de 2006 não estão sustentando nada (30/08/2026)

A segunda perna do Achado P, aprovada pelo usuário como teste posterior. Mesmas cinco divisões,
mesmo teste, **só muda de onde vêm os cortes de decil**: em vez do treino acumulado (tudo que veio
antes), uma janela fixa de **2.500 pregões**, cerca de dez anos. Parâmetro `janela_treino` em
`divide_por_janela_calendario` e em `sweep_gradiente_encadeado`.

**A pergunta:** no acumulado, a régua que lê 2026 ainda carrega a volatilidade de 2008. Se a
proteção só existisse por causa dessa calibração antiga, seria artefato — e no acumulado ficaria
invisível.

| horizonte | janela | proteção acumulado | proteção móvel | limite inferior acumulado | limite inferior móvel | episódios | escolha própria do móvel |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 57,6% | 58,1% | 52,3% | 52,7% | 354 → 344 | janela 4 (idêntica) |
| 3 | 3 | 58,6% | 57,6% | 53,0% | 52,0% | 326 → 314 | janela 3 (idêntica) |
| 5 | 3 | 63,7% | 62,6% | 57,5% | 56,3% | 259 → 254 | janela 3 (idêntica) |
| 10 | 6 | 66,2% | 63,7% | 57,8% | 55,0% | 142 → 135 | janela 4 |
| 20 | 10 | 68,5% | 68,9% | 56,6% | 57,1% | 73 → 74 | janela 9 |
| 45 | 15 | 73,0% | 73,5% | 55,9% | **55,6%** | 37 → 34 | janela 23 |
| 90 | 37 | 90,0% | 85,0% | 68,3% | 62,1% | 20 → 20 | janela 29 |

**O resultado é a ausência de resultado, e é o que se queria.** A proteção continua acima da
taxa-base em **6 dos 7** setups escolhidos pelo acumulado. A recalibração recente não derruba nada.

1. **A escolha independente do móvel cai quase no mesmo lugar:** janelas 4, 3, 3, 4, 9, 23, 29
   contra 4, 3, 3, 6, 10, 15, 37 do acumulado. Três idênticas, e nenhuma distante. Não há troca de
   regime na régua.
2. **O único que não passa é o horizonte de 45 pregões**, e por 0,2 ponto percentual (55,6% contra
   taxa-base de 55,8%). Com a janela que o próprio móvel elegeria (23), ele passa: 58,9% contra
   55,8%. Confirma o padrão: 45 pregões é o horizonte mais fraco da GGBR4, não um horizonte morto.
3. **O destaque sobrevive.** Horizonte de 90 pregões, janela 37: proteção de 85,0%, limite inferior
   de 62,1% contra taxa-base de 53,9%, excesso de **+2,47%**, positivo nas cinco épocas
   (4/4, 2/3, 2/3, 4/4, 5/6). O excesso de +2,82% do acumulado praticamente não se moveu — é o
   único horizonte em que o tamanho do efeito também resiste.
4. **E o excesso continua nulo em todo o resto:** −0,10%, −0,02%, +0,29%, −0,12%, +0,01%, +0,13%.
   O veredito central do Achado P fica intacto sob as duas calibrações: **a frequência de ganhar é
   estrutura; o tamanho do ganho não é.**

**O que isso ainda não testa:** o móvel valida a estabilidade da régua, não a do fenômeno em outro
papel. A replicação transversal continua aberta — e o Achado da triagem de 22/08 já avisa que
papéis não são evidências independentes, porque o efeito é de mercado inteiro.

### 🔑 Achado Q — teste de permutação: o padrão sobrevive à correção pela busca (30/08/2026)

Item 5.1 do icebox, marcado como prioridade alta desde 22/08. Módulo novo `permutacao.py`, doze
testes. Artefatos: `src/output/permutacao_GGBR4.xlsx` e `permutacao_GGBR4.png`.

**A hipótese nula: rotação, não embaralhamento.** Embaralhar os retornos dia a dia destruiria a
autocorrelação — retornos de 90 pregões de dias vizinhos compartilham 89 dias — e produziria uma
série que não se parece com mercado nenhum; o teste passaria fácil demais e a significância seria
artefato. Em vez disso a série de retorno é **girada** por um deslocamento circular aleatório de no
mínimo um ano. Isso preserva distribuição, dependência local e agrupamentos de crise, e destrói
exatamente uma coisa: o alinhamento entre estar no decil extremo e o que veio depois.

Detalhe que barateia tudo: os cortes de decil dependem só do escore padronizado, nunca do retorno.
Sob rotação os episódios são sempre os mesmos — mesma quantidade, mesmas datas. Calculam-se uma vez.

**Teste marginal** (cada setup como se tivesse sido fixado de antemão), 2.000 rotações:

| horizonte | janela | episódios | proteção | nulo médio | nulo percentil 95 | valor-p |
|---|---|---|---|---|---|---|
| 1 | 4 | 354 | 57,6% | 46,8% | 52,3% | **0,0005** |
| 3 | 3 | 326 | 58,6% | 49,2% | 54,6% | **0,0040** |
| 5 | 3 | 259 | 63,7% | 50,6% | 56,4% | **0,0005** |
| 10 | 6 | 142 | 66,2% | 53,5% | 59,9% | **0,0010** |
| 20 | 10 | 73 | 68,5% | 55,7% | 64,4% | **0,0095** |
| 45 | 15 | 37 | 73,0% | 59,0% | 70,3% | **0,0245** |
| 90 | 37 | 20 | 90,0% | 59,6% | 75,0% | **0,0005** |

Os sete passam. Nota importante: o nulo **não** é 50% — ele fica entre 46,8% e 59,6%, refletindo a
deriva do papel e a assimetria dos retornos. Comparar contra 50% teria inflado a significância.

**Teste corrigido pela busca**, 500 rotações, cada uma refazendo as 1.386 combinações:

```
estatística: limite inferior de 95% da proporção de episódios positivos
máximo observado: 73,5%
máximo do nulo:   média 58,9% | percentil 95 68,1% | máximo 78,2%
VALOR-P CORRIGIDO: 0,0120
```

**⚠️ A primeira versão do teste corrigido saiu inútil, e o erro merece registro.** Medindo pela
proteção crua, o máximo saturava em 100% — entre 1.386 combinações sempre existe alguma com dois
episódios que acerta os dois — e o valor-p saía 0,3194, refletindo a saturação e não a evidência. A
estatística certa é o **limite inferior**, que penaliza a amostra pequena por construção. O teste
`test_busca_global_usa_o_limite_inferior_e_nao_a_proporcao_crua` tranca isso, e o runner ainda
imprime a leitura saturada ao lado, rotulada como inútil, para o erro não ser refeito.

**O que se pode e o que não se pode afirmar:**

1. **✅ O padrão não é artefato da busca.** Encontrar, varrendo 1.386 combinações, evidência tão
   forte quanto a observada acontece em **1,2%** das grades sem relação nenhuma.
2. **⚠️ O candidato do Achado P, isolado, fica no limite.** O horizonte de 90 pregões com janela 37
   tem limite inferior de 68,3%, contra um percentil 95 do nulo de **68,1%**. Passa raspando. Ele
   continua sendo o melhor em excesso (+2,82%), mas como afirmação individual corrigida pela busca
   é marginal, não confortável.
3. **O ponto mais forte da grade é outro:** **horizonte de 3 pregões, janela 99** — 27 de 30
   episódios positivos (90,0%) contra taxa-base de 47,5%, limite inferior 73,5%, positivo nas cinco
   épocas (1/1, 6/8, 11/12, 3/3, 6/6). E excesso de **+0,15%**, isto é, nada. Volta o veredito do
   Achado P na forma mais nítida até agora: **onde a evidência é mais forte, o dinheiro é menor.**
4. **Um canto novo aparece:** as oito melhores combinações por limite inferior são todas de janela
   longa (99 a 162) com horizonte curtíssimo (1 e 3 pregões). Afastamento profundo seguido de
   repique imediato. Não é o mesmo fenômeno do Achado L, e não foi hipótese de ninguém — apareceu
   ao ordenar a grade pela medida certa.

**O que este teste ainda não cobre:** ele corrige pelo tamanho da busca em janelas e horizontes, mas
não pelas escolhas de desenho tomadas antes dela — dez faixas, decil extremo, escore padronizado com
desvio de 252 pregões, divisões de quatro anos. Cada uma dessas foi fixada por argumento, não por
varredura, mas nenhuma foi pré-registrada.

### 🔑 Achado R — a lista de gatilhos: duas faixas sobrevivem ao piso econômico (30/08/2026)

**Mudança de enquadramento declarada pelo usuário, registrada para não ser re-litigada:** o objetivo
não é maximizar retorno. É **achar um gatilho técnico forte para não perder**. Dinâmica de operação,
portfólio, seleção fundamentalista, ajuste de risco, compra de proteção e momento macroeconômico
entram na decisão **fora** deste estudo. Aqui o critério é a proteção crua; o excesso entra apenas
como **piso** — um gatilho cujo decil extremo rende igual a um dia qualquer não serve como gatilho.
Piso declarado: **1%**.

**302 das 1.386 combinações passam do piso.** As doze melhores por limite inferior formam **duas
faixas contíguas**, e nada mais:

| horizonte | janela | episódios | positivos | proteção | limite inferior | taxa-base | excesso |
|---|---|---|---|---|---|---|---|
| 45 | 57 | 28 | 25 | 89,3% | **71,8%** | 55,8% | +1,04% |
| 45 | 58 | 27 | 24 | 88,9% | 70,8% | 55,8% | +1,28% |
| 45 | 59 | 26 | 23 | 88,5% | 69,8% | 55,8% | +1,58% |
| 45 | 60 | 25 | 22 | 88,0% | 68,8% | 55,8% | +1,61% |
| 90 | 37 | 20 | 18 | 90,0% | 68,3% | 53,9% | +2,82% |
| 90 | 38 | 20 | 18 | 90,0% | 68,3% | 53,9% | +2,93% |
| 90 | 39 | 20 | 18 | 90,0% | 68,3% | 53,9% | +2,93% |
| 90 | 22 | 15 | 14 | 93,3% | 68,1% | 53,9% | +2,46% |
| 45 | 61 | 24 | 21 | 87,5% | 67,6% | 55,8% | +1,69% |
| 90 | 40 | 19 | 17 | 89,5% | 66,9% | 53,9% | +2,78% |
| 90 | 41 | 19 | 17 | 89,5% | 66,9% | 53,9% | +2,87% |
| 90 | 42 | 19 | 17 | 89,5% | 66,9% | 53,9% | +3,05% |

Todas com valor-p marginal de **0,0005 a 0,0015** no teste de permutação.

**🔴 O piso enviesa a lista, e isso não é do fenômeno.** O excesso escala com o horizonte: 1% em 90
pregões é frouxo, 1% em 1 pregão é quase impossível. Por isso as doze são de 45 e 90 pregões e
nenhuma é curta. A lista responde "onde há proteção **e** movimento", não "onde há mais proteção".

**A faixa do horizonte de 45 pregões é a novidade prática.** É o horizonte que a tela já usa, e a
faixa tem forma: as janelas 50 a 55 ficam em 78-82% de proteção, **a 56 sobe para 89,3%** e a queda
depois é lenta (87,5% na 61, 85,0% na 68). Positivo nas cinco épocas: 5/5, 5/6, 3/5, 5/5, 7/7.

⚠️ **Cuidado ao ler a faixa contígua.** Janelas vizinhas compartilham ~99% dos dados, então a
suavidade é **mecânica** — a lição registrada em 22/08 continua valendo, e a faixa **não** é
evidência independente. O que ela mostra é outra coisa, menor mas real: o resultado não depende de
acertar a janela exata. Trocar 57 por 60 custa 1,5 ponto percentual de proteção.

### O caso da (99, 3), pedida nomeadamente

| | |
|---|---|
| proteção | 90,0% (27 de 30 episódios) |
| taxa-base | 47,5% |
| limite inferior | **73,5%** — o maior da grade inteira |
| por época | 1/1 · 6/8 · 11/12 · 3/3 · 6/6 |
| permutação marginal | observado 90,0% contra nulo médio de 53,3% e percentil 95 de 66,7% — **p = 0,0005** |
| excesso | **+0,15%** |

Estatisticamente é o ponto mais forte que a grade produziu. **Mas ele não passa do piso de 1% que o
próprio usuário definiu** — o excesso é um sétimo do piso. As duas coisas são consistentes: ele
acerta a direção com altíssima frequência e o movimento é minúsculo, que é o veredito do Achado P
levado ao extremo.

**Onde ele estava na planilha** (a pergunta do usuário): na aba **`varredura_encadeada`, linha 296**.
Não está em `protecao` porque aquela aba traz só o setup **eleito** de cada horizonte, e no horizonte
de 3 pregões a regra elegeu a janela 3 (326 episódios). E na aba `varredura` — a de divisão única,
2021-2026 — a mesma combinação aparece com **5 episódios**, 100% de proteção e limite inferior de
47,8%: a leitura de 30 episódios só existe na validação encadeada.

### Config atual (fonte de verdade = `src/robusta_ml/config.py`)

`TICKER="GGBR4"`, `MULTI_TICKER=True`, `TICKERS=["GGBR4","VALE3","PETR4","ITUB4"]`, `PERIOD="10y"`,
`WINDOWS=[10,26,50,200]`, `TOLS=[0.0]`, `PERSISTS=[1]`, `HORIZONS=[20,45,90]`, `SLOPE_LAG=5`,
`MIN_EVENTS=5`, `TEST_FRAC=0.2`, `VIF_THRESHOLD=10.0`, `CORR_THRESHOLD=0.8`,
`STANDARDIZE_DUMMIES=True`, `BIN_DIST=False`, `DIST_BINS_MAX_LEAF=3`, `DIST_BIN_MIN_LEAF=0.05`.

### Como rodar (a partir da raiz do projeto)

```powershell
uv run pytest                                              # 30 testes, offline
$env:PYTHONPATH="src"; uv run python -m robusta_ml.run_mma_ml   # baixa preços, escreve src/output/*.xlsx
```

Com `MULTI_TICKER=True` (atual) → escreve `src/output/mma_ml_report_pooled_4tickers.xlsx`.
Com `MULTI_TICKER=False` → single-ticker: `mma_ml_report.xlsx` + dump de features + surrogate trees.

### Backlog aberto (próximas fases)

- **Fase 2 — Regularização:** OLS × Ridge × Lasso sobre o X pooled (regularização tende a empurrar o
  R²_teste de "≈0 por baixo" para "≈0 por cima").
- **Fase 3 — Cross-asset:** features de BOVA11/SMAL11; desgastar mais a `mma`.
- Adicionar mais tickers ao painel (curva "R²_teste × tamanho da base" = exercício de viés-variância).
- Dummies de rompimento **short** (lado vendido) — já testadas isoladas (exp. D) e revertidas; revisitar em conjunto.

---

## 🚀 PRODUÇÃO — tela diária CharretIA (2026-08-23)

O achado L saiu do laboratório. A tela de triagem diária está **no ar**:

**https://giovannicharret.github.io/charretia_previsor_movimentos_b3/**

| | |
|---|---|
| repositório | [`charretia_previsor_movimentos_b3`](https://github.com/GiovanniCharret/charretia_previsor_movimentos_b3) — **separado deste** |
| local | `C:\Users\gioch\Documents\Python_Projects\charretia_previsor_movimentos_b3` |
| publicação | GitHub Actions → Pages, a cada push na `main` e às 18h30 de Brasília em dias úteis |
| parâmetros | janela 90, horizonte 45 pregões, índice BOVA11, 5 papéis exibidos |
| testes de lá | 17, offline |

### O que a tela encodifica das nossas conclusões

Cada decisão de desenho é uma conclusão desta pesquisa virada interface:

- **O índice vem primeiro, e ocupa a maior área.** O efeito é de mercado inteiro (aparece no próprio
  BOVA11, 12 de 12 combinações), então os papéis são detalhamento dele. Tratá-los como apostas
  independentes é o erro central que a página existe para impedir.
- **Só o lado comprado.** O decil alto rende abaixo da média do próprio papel, mas só é negativo em
  termos absolutos em cerca de metade dos casos (20/42, 19/42, 22/42). Render menos que a própria
  média não é cair — não sustenta venda.
- **Episódios independentes em toda linha**, e a escala de evidência medida por eles, não pelo
  tamanho do retorno.
- **Dois rótulos de alerta verificados antes de qualquer elogio:** "bate a base, mas perde" (excesso
  positivo com retorno absoluto negativo) e "contradiz o padrão" (excesso negativo dentro da zona).
- **Cinco papéis, não 41.** Tabela longa sugere 41 oportunidades independentes — o mesmo erro.
- **Planilha de estudo baixável** por papel exibido, com a coluna `conjunto` marcando
  `treino`/`embargo`/`teste`/`sem_retorno`. É a disciplina anti-vazamento **auditável por fora**.
- **Peneira de qualidade antes de tudo:** liquidez, preço parado, volatilidade impossível
  (desdobramento não ajustado) e **treino útil** após aquecimento. Hoje aprova 42 de 70.

### ⚠️ Obrigação de resincronização

O repositório de lá **não importa `robusta_ml`** — ele carrega uma **cópia** em `nucleo/`:

| lá | daqui |
|---|---|
| `data.py`, `target.py`, `features_mma.py`, `qualidade_dados.py` | cópia literal de `src/robusta_ml/` |
| `faixas.py` | `add_dist_zscore`, `quantis_do_treino`, `atribui_faixa`, `conta_episodios`, `divide_por_calendario` de `extremos.py` |
| `config.py` | dez constantes reescritas |

Enquanto os dois viviam juntos, `tests/test_distribuicao_sincronizada.py` comparava os dois lados a
cada execução da suíte e falhava se divergissem. Na separação o usuário optou (23/08/2026) por
**resincronização manual**, com a proveniência registrada no README de lá — hoje o commit
`e55455b`. **Nada automático avisa da deriva.** Ao mudar qualquer daqueles arquivos aqui, avisar.

### 📅 Janela de observação — uma semana (23/08/2026 → 30/08/2026)

O usuário pediu para **observar a tela em produção por uma semana** antes de retomar os avanços.
O que vale acompanhar, e por quê:

- **O placar `ok N | fora M` estabiliza?** Hoje 42/28. Queda brusca nos aprovados é sintoma de fonte
  de dados, não de mercado.
- **O decil do BOVA11 se move de forma plausível?** Hoje 3 (terreno neutro). Se ele entrar na zona
  0–2, é a primeira vez que a tela terá algo a dizer — e é justamente aí que o desenho será testado.
- **Papéis reprovando por "volatilidade impossível"** — cada um é um desdobramento não ajustado que
  entrou na série. É o modo de falha mais provável da fonte.
- **A composição dos 5 exibidos gira ou fica travada?** Se os mesmos papéis aparecem todo dia, o
  escore está lento demais para uso diário e o horizonte de 45 pregões talvez não sirva a esta tela.
- **A execução das 18h30 realmente dispara.** Agendamento do GitHub atrasa e, em repositório com
  pouca atividade, pode ser suspenso — vale conferir que os dias úteis têm execução.

**Retomar depois disso:** item 4.3 do icebox (drawdown máximo antes da recuperação) e 5.1 (teste de
permutação, prioridade alta).

## 🧊 ICEBOX — hipótese do afastamento extremo da mma (2026-08-22)

**A afirmação empírica do usuário sendo testada:** *"Quando uma empresa se afasta demais da mmaX
(90 ou 200), algo relevante está acontecendo. Para a GGBR4 — ótima empresa, bem administrada — se
ela se afasta negativamente, é sinal de que algo no macro aconteceu, ou um mero ruído que abre
oportunidade."*

**Por que a hipótese NÃO foi refutada pelo R²≈0** (as três razões que a sustentam):
1. Testamos a **média condicional**; a afirmação é sobre as **caudas** (~2% dos dias). 50 linhas em
   2.500 não movem o R² global — a métrica está cega para o fenômeno descrito.
2. A frase descreve uma **mistura** (macro vs. ruído). Se metade dos eventos continua caindo e
   metade reverte, a média condicional é *exatamente zero* e o R² é zero — **com estrutura enorme
   presente**. Nosso teste soma os dois casos e vê nada. É o argumento mais forte a favor.
3. "Afastar demais" é **não-linear** (U / taco de hóquei); o OLS ajusta uma reta, e reta sobre U dá
   inclinação ~0.

**Escopo travado pelo usuário:** só `mma`, só GGBR4. Sem outros indicadores, sem outros tickers.

### Aprovado para agora (companion `planning/html/IDEIAS_MMA_EXTREMOS.html`, 2026-08-22)

`1.1` z-score da dist · `2.1` curva de decis · `2.3` assimetria neg vs pos · `3.1` inclinação da mma
como regime · `3.4` estrutura a termo entre janelas.
`1.2` (percentil do treino) veio como dúvida e está **embutido no 2.1** — decis *são* percentis
calculados só no treino; é a régua que os demais usam, não um teste separado.

### Icebox — testar em seguida (ordem do usuário: "salve para a gente testar em seguida")

O usuário adiou estes **por limite de absorção, não por rejeição** — quer poucos itens por vez.
Retomar assim que a primeira leva fechar.

- **2.2 — Event study.** Isolar os N dias extremos e olhar a *distribuição completa* dos retornos
  futuros (média, mediana, taxa de acerto, dispersão) contra a base incondicional. Sem R².
- **3.2 — Velocidade do afastamento.** Quantos dias a `dist` levou de ~0 até o extremo: colapso
  rápido (choque) vs. erosão lenta (deterioração estrutural).
- **3.3 — Duração/persistência no extremo.** Dias consecutivos abaixo do limiar: espeto de um dia
  vs. regime de três meses.
- **4.1 — Tempo até reencontrar a média.** Alvo de sobrevivência: em quantos dias o preço volta à
  `mma200`? Curto em ruído, longo/nunca em macro. Reformulação mais natural de "oportunidade" que o
  retorno em horizonte fixo.
- **4.2 — Probabilidade de recuperação em N dias.** Versão classificação binária do 4.1.
- **4.3 — Drawdown máximo antes da recuperação.** Captura o risco ("quanto ainda dói antes de
  melhorar"), não só o retorno.
- ~~**5.1 — Teste de permutação para o evento.**~~ **FEITO em 30/08/2026 — ver Achado Q.**
  Valor-p corrigido pela busca = 0,0120.
  Descrição original: Embaralhar o alvo e medir com que frequência o acaso
  produz o efeito observado no decil extremo. **PRIORIDADE ALTA** — agora é viável (16 episódios) e
  é o que fecharia a conta contra o acaso.
- ~~**5.2 — Estender o histórico**~~ ✅ **FEITO (2026-08-22)** via `EXTREMOS_PERIOD="max"` (knob
  separado do `PERIOD` global, para não alterar silenciosamente o pipeline OLS). 10y → **26 anos**;
  episódios no teste foram de **1 → 16**. Foi o que transformou o experimento K (inconclusivo) no
  achado L. Ver seção "🔑 Achado L" acima.
- **4.3 subiu de prioridade** (drawdown antes da recuperação): é o teste que separa *edge* de
  *prêmio de risco*, a ressalva nº 3 do achado L.

**Fora do escopo atual, mas o passo mais decisivo do Grupo 3:** um teste de macro *de verdade*
precisa do índice (BOVA11) para separar "o mercado caiu" de "só a GGBR4 caiu". Conecta com a Fase 3.

**⚠️ Limite honesto a carregar para qualquer um destes:** eventos extremos são poucos **e
agrupados** — os 2% mais baixos de 2.500 dias são ~50 dias, mas vêm em blocos (uma crise gera 30
dias seguidos), então os **episódios independentes** podem ser 4 ou 5. Com retornos futuros
sobrepostos, é possível que a conclusão honesta seja *"não dá para saber com 1 ticker e 10 anos"*.
Isso não é fracasso — é o motivo de existirem o pooling e o histórico longo (5.2).

---

**Goal (plano original):** Construir, em `src/robusta_ml/`, um modelo OLS interpretável que relaciona os gatilhos da `mma` (como o legado os constrói — com tolerância e persistência) ao retorno futuro contínuo, com poda de colinearidade e validação temporal honesta.

**Architecture:** Pipeline linear de funções puras e testáveis (offline) + um entrypoint fino de I/O. Por horizonte (20/45/90d): split temporal com embargo → poda de features quase-constantes → correlação/VIF → padronização (stats do treino) → OLS statsmodels → relatório com R² treino vs teste.

**Tech Stack:** Python (uv), pandas, numpy, statsmodels (OLS + VIF), yfinance (rede, isolada), openpyxl (relatório xlsx).

**Design de referência:** `planning/2026-08-10-mma-ml-design.md` (+ `.html`). **Crítica que guia tudo:** `planning/ADVERSARIAL_REVIEW.md`. **mma legado (referência):** `scripts legados/src/robusta/indicators/mma.py`.

## Global Constraints

- **Branch primeiro.** Não trabalhar na `main`. Criar `git checkout -b feat/mma-ml` antes da Task 1.
- **Pacote novo:** todo código em `src/robusta_ml/`. Imports são `from robusta_ml.<mod> import ...`. **Nunca** editar `scripts legados/` (referência apenas).
- **Docstrings/comentários (CLAUDE.md):** toda função com docstring "por quê + fases numeradas (Entrada → Fase 1 → … → Saída)"; **toda linha comentada**. O código nas tasks abaixo mostra a lógica essencial; ao implementar, adicione a documentação completa exigida.
- **TDD sempre:** teste falha primeiro, implementação mínima, teste passa, commit. Testes **offline** (sem rede — `data.py` não é unit-testado).
- **pyproject.toml** já tem `pythonpath=["src"]` e `testpaths=["tests"]` — não mexer. `uv run pytest` roda sem flags.
- **Grades da mma:** `window ∈ {10,26,50,200}`, **`tol ∈ {0.0}`**, **`persist ∈ {1}`** (valores
  finais — ver STATUS acima; o plano original usava `tol ∈ {0.0,0.015,0.03}`, `persist ∈ {0..4}`).
  **Horizontes:** `{20,45,90}`. `MIN_EVENTS=5`, `SLOPE_LAG=5`, `TEST_FRAC=0.2`, `VIF_THRESHOLD=10.0`,
  `CORR_THRESHOLD=0.8`, `STANDARDIZE_DUMMIES=True`.
- **Convenção de nomes de coluna (travada, usada por todas as tasks):**
  - valor (intermediário, NÃO é feature): `mma_w{w}`
  - `mma_state_w{w}_t{tol}` · `mma_signal_w{w}_t{tol}` · `mma_persist_w{w}_t{tol}_k{k}` (Int8)
  - `mma_dist_w{w}` · `mma_slope_w{w}` (float)
  - alvo: `ret_{h}d` (float)

---

### Task 1: Scaffold do pacote + `config`

**Files:**
- Create: `src/robusta_ml/__init__.py` (vazio)
- Create: `src/robusta_ml/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: módulo `config` com constantes `TICKER, TICKER_SUFFIX, PERIOD, WINDOWS, TOLS, PERSISTS, HORIZONS, SLOPE_LAG, MIN_EVENTS, TEST_FRAC, VIF_THRESHOLD, CORR_THRESHOLD, STANDARDIZE_DUMMIES, OUTPUT_DIR`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_config.py
from robusta_ml import config

def test_config_matches_legacy_grids():
    assert config.TICKER == "PETR4"
    assert config.WINDOWS == [10, 26, 50, 200]
    assert config.TOLS == [0.0, 0.015, 0.03]
    assert config.PERSISTS == [0, 1, 2, 3, 4]
    assert config.HORIZONS == [20, 45, 90]
    assert config.MIN_EVENTS == 5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL (`ModuleNotFoundError: robusta_ml`)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/config.py
TICKER = "PETR4"
TICKER_SUFFIX = ".SA"
PERIOD = "10y"
WINDOWS = [10, 26, 50, 200]
TOLS = [0.0, 0.015, 0.03]
PERSISTS = [0, 1, 2, 3, 4]
HORIZONS = [20, 45, 90]
SLOPE_LAG = 5
MIN_EVENTS = 5
TEST_FRAC = 0.2
VIF_THRESHOLD = 10.0
CORR_THRESHOLD = 0.8
STANDARDIZE_DUMMIES = True
OUTPUT_DIR = "src/output"
```
Also create empty `src/robusta_ml/__init__.py`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/__init__.py src/robusta_ml/config.py tests/test_config.py
git commit -m "feat(ml): scaffold robusta_ml package + config grids"
```

---

### Task 2: `target.add_forward_returns`

**Files:**
- Create: `src/robusta_ml/target.py`
- Test: `tests/test_target.py`

**Interfaces:**
- Produces: `add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame` — acrescenta `ret_{h}d = Close[t+h]/Close[t] − 1`; últimas `h` linhas `NaN`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_target.py
import numpy as np, pandas as pd
from robusta_ml.target import add_forward_returns

def test_forward_return_and_nan_tail():
    df = pd.DataFrame({"Close": [10.0, 11.0, 12.0, 13.0]})
    out = add_forward_returns(df, horizons=[2])
    assert np.isclose(out["ret_2d"].iloc[0], 12/10 - 1)
    assert np.isclose(out["ret_2d"].iloc[1], 13/11 - 1)
    assert out["ret_2d"].iloc[2:].isna().all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_target.py -v`
Expected: FAIL (`ModuleNotFoundError` / function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/target.py
import pandas as pd

def add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    for h in horizons:
        df[f"ret_{h}d"] = df["Close"].shift(-h) / df["Close"] - 1.0
    return df
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_target.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/target.py tests/test_target.py
git commit -m "feat(ml): forward continuous returns (ret_{h}d), no y flags"
```

---

### Task 3: Features — gatilhos legados por (window × tol)

**Files:**
- Create: `src/robusta_ml/features_mma.py`
- Test: `tests/test_features_mma.py`

**Interfaces:**
- Produces: `_add_trigger_columns(df, window: int, tol: float, persists: list[int]) -> pd.DataFrame` — acrescenta `mma_w{w}` (valor), `mma_state_w{w}_t{tol}`, `mma_signal_w{w}_t{tol}`, e `mma_persist_w{w}_t{tol}_k{k}` para cada k>0 em `persists`. Lógica *leakage-safe* portada do `mma.py` legado.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_features_mma.py
import pandas as pd
from robusta_ml.features_mma import _add_trigger_columns

def test_state_signal_respect_tol_and_no_warmup_phantom():
    # window=2, tol=0: above só em t2 (20>15), cruzamento genuíno em t2.
    df = pd.DataFrame({"Close": [10.0, 10.0, 20.0, 20.0, 10.0]})
    out = _add_trigger_columns(df, window=2, tol=0.0, persists=[0])
    assert out["mma_state_w2_t0.0"].tolist() == [0, 0, 1, 0, 0]
    assert out["mma_signal_w2_t0.0"].tolist() == [0, 0, 1, 0, 0]

def test_persist_fires_on_kth_day_after_onset():
    # window=2: above em t2,t3,t4 (sequência); onset em t2.
    df = pd.DataFrame({"Close": [10.0, 10.0, 20.0, 30.0, 40.0, 10.0]})
    out = _add_trigger_columns(df, window=2, tol=0.0, persists=[1, 2])
    assert out["mma_persist_w2_t0.0_k1"].tolist() == [0, 0, 0, 1, 0, 0]
    assert out["mma_persist_w2_t0.0_k2"].tolist() == [0, 0, 0, 0, 1, 0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_features_mma.py -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/features_mma.py
import pandas as pd

def _add_trigger_columns(df: pd.DataFrame, window: int, tol: float, persists: list[int]) -> pd.DataFrame:
    vcol = f"mma_w{window}"
    df[vcol] = df["Close"].rolling(window).mean()
    above = df["Close"] > df[vcol] * (1 + tol)
    df[f"mma_state_w{window}_t{tol}"] = above.astype("Int8")
    cross = above & ~above.shift(1, fill_value=False) & df[vcol].notna().shift(1, fill_value=False)
    df[f"mma_signal_w{window}_t{tol}"] = cross.astype("Int8")
    streak = above.groupby((above != above.shift()).cumsum()).cumcount() + 1
    for k in persists:
        if k <= 0:
            continue
        fires = above & (streak == k + 1) & cross.shift(k, fill_value=False)
        df[f"mma_persist_w{window}_t{tol}_k{k}"] = fires.astype("Int8")
    return df
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_features_mma.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/features_mma.py tests/test_features_mma.py
git commit -m "feat(ml): mma legacy trigger columns (state/signal/persist) per window×tol"
```

---

### Task 4: Features — contínuas (`dist`, `slope`) por janela

**Files:**
- Modify: `src/robusta_ml/features_mma.py`
- Test: `tests/test_features_mma.py`

**Interfaces:**
- Produces: `_add_continuous_columns(df, window: int, slope_lag: int) -> pd.DataFrame` — acrescenta `mma_dist_w{w}` = `Close/mma_w{w} − 1` e `mma_slope_w{w}` = `mma_w{w}/mma_w{w}.shift(slope_lag) − 1`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_features_mma.py  (append)
import numpy as np
from robusta_ml.features_mma import _add_continuous_columns

def test_dist_and_slope():
    df = pd.DataFrame({"Close": [10.0, 10.0, 20.0]})
    out = _add_continuous_columns(df, window=2, slope_lag=1)
    # mma_w2 = [nan, 10, 15]; dist = Close/mma - 1
    assert np.isnan(out["mma_dist_w2"].iloc[0])
    assert np.isclose(out["mma_dist_w2"].iloc[2], 20/15 - 1)
    # slope(lag1) = mma/mma.shift(1) - 1 = [nan, nan, 15/10 - 1]
    assert np.isclose(out["mma_slope_w2"].iloc[2], 15/10 - 1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_features_mma.py::test_dist_and_slope -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/features_mma.py  (append)
def _add_continuous_columns(df: pd.DataFrame, window: int, slope_lag: int) -> pd.DataFrame:
    vcol = f"mma_w{window}"
    if vcol not in df:
        df[vcol] = df["Close"].rolling(window).mean()
    df[f"mma_dist_w{window}"] = df["Close"] / df[vcol] - 1.0
    df[f"mma_slope_w{window}"] = df[vcol] / df[vcol].shift(slope_lag) - 1.0
    return df
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_features_mma.py -v`
Expected: PASS (todos)

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/features_mma.py tests/test_features_mma.py
git commit -m "feat(ml): continuous mma features dist/slope per window"
```

---

### Task 5: `build_features` (assembler + nomes das features)

**Files:**
- Modify: `src/robusta_ml/features_mma.py`
- Test: `tests/test_features_mma.py`

**Interfaces:**
- Consumes: `_add_trigger_columns`, `_add_continuous_columns`.
- Produces: `build_features(df, windows: list[int], tols: list[float], persists: list[int], slope_lag: int = 5) -> tuple[pd.DataFrame, list[str]]` — devolve o df enriquecido e a lista de colunas de feature (state/signal/persist/dist/slope; **exclui** `mma_w{w}` valor e OHLCV).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_features_mma.py  (append)
from robusta_ml.features_mma import build_features

def test_build_features_names_and_count():
    df = pd.DataFrame({"Close": [10.0, 11, 12, 13, 14, 13, 12, 11, 12, 13]})
    out, feats = build_features(df, windows=[2, 3], tols=[0.0, 0.02], persists=[0, 1, 2], slope_lag=1)
    # por (window×tol): state + signal + persist{1,2} = 4; ×2 janelas ×2 tols = 16 dummies
    # + contínuas dist/slope por janela = 4  → 20 features
    assert len(feats) == 20
    assert "mma_state_w2_t0.0" in feats
    assert "mma_persist_w3_t0.02_k2" in feats
    assert "mma_dist_w2" in feats and "mma_slope_w3" in feats
    # valor e Close NÃO são features
    assert "mma_w2" not in feats and "Close" not in feats
    # todas as colunas de feature existem no df
    assert all(c in out.columns for c in feats)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_features_mma.py::test_build_features_names_and_count -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/features_mma.py  (append)
def build_features(df, windows, tols, persists, slope_lag=5):
    feats = []
    for w in windows:
        _add_continuous_columns(df, window=w, slope_lag=slope_lag)
        feats += [f"mma_dist_w{w}", f"mma_slope_w{w}"]
        for tol in tols:
            _add_trigger_columns(df, window=w, tol=tol, persists=persists)
            feats.append(f"mma_state_w{w}_t{tol}")
            feats.append(f"mma_signal_w{w}_t{tol}")
            for k in persists:
                if k > 0:
                    feats.append(f"mma_persist_w{w}_t{tol}_k{k}")
    return df, feats
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_features_mma.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/features_mma.py tests/test_features_mma.py
git commit -m "feat(ml): build_features assembler over window×tol×persist + continuous"
```

---

### Task 6: `collinearity.drop_near_constant`

**Files:**
- Create: `src/robusta_ml/collinearity.py`
- Test: `tests/test_collinearity.py`

**Interfaces:**
- Produces: `drop_near_constant(X: pd.DataFrame, min_events: int = 5) -> tuple[pd.DataFrame, list[str]]` — remove colunas constantes e dummies binárias com menos de `min_events` uns. Devolve `(X_reduzido, dropadas)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_collinearity.py
import numpy as np, pandas as pd
from robusta_ml.collinearity import drop_near_constant

def test_drop_near_constant():
    X = pd.DataFrame({
        "dummy_raro": [0, 0, 0, 1, 0, 1, 0, 0, 0, 0],   # 2 uns < 5 → dropa
        "dummy_ok":   [0, 1, 1, 1, 1, 1, 1, 0, 0, 0],   # 6 uns → mantém
        "constante":  [3, 3, 3, 3, 3, 3, 3, 3, 3, 3],   # variância 0 → dropa
        "continua":   np.arange(10.0),                   # mantém
    })
    Xr, dropped = drop_near_constant(X, min_events=5)
    assert set(dropped) == {"dummy_raro", "constante"}
    assert list(Xr.columns) == ["dummy_ok", "continua"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_collinearity.py -v`
Expected: FAIL (module/function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/collinearity.py
import pandas as pd

def drop_near_constant(X: pd.DataFrame, min_events: int = 5):
    keep, dropped = [], []
    for c in X.columns:
        col = X[c]
        if col.nunique(dropna=True) < 2:                 # constante
            dropped.append(c); continue
        vals = set(pd.unique(col.dropna()))
        is_dummy = vals <= {0, 1}
        if is_dummy and float(col.sum()) < min_events:    # dummy rara
            dropped.append(c); continue
        keep.append(c)
    return X[keep], dropped
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_collinearity.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/collinearity.py tests/test_collinearity.py
git commit -m "feat(ml): drop_near_constant guard (min_events) before VIF"
```

---

### Task 7: `collinearity.correlation_report`

**Files:**
- Modify: `src/robusta_ml/collinearity.py`
- Test: `tests/test_collinearity.py`

**Interfaces:**
- Produces: `correlation_report(X: pd.DataFrame, threshold: float = 0.8) -> list[tuple[str, str, float]]` — pares `(col_a, col_b, r)` com `|r| > threshold` (diagnóstico).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_collinearity.py  (append)
from robusta_ml.collinearity import correlation_report

def test_correlation_report_flags_duplicate():
    base = np.arange(20.0)
    X = pd.DataFrame({"a": base, "b": base * 2 + 1, "c": (base % 3)})  # a,b perfeitamente correlacionadas
    pairs = correlation_report(X, threshold=0.8)
    flagged = {tuple(sorted((p[0], p[1]))) for p in pairs}
    assert ("a", "b") in flagged
    assert all(abs(r) > 0.8 for _, _, r in pairs)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_collinearity.py::test_correlation_report_flags_duplicate -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/collinearity.py  (append)
def correlation_report(X: pd.DataFrame, threshold: float = 0.8):
    corr = X.corr()
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if pd.notna(r) and abs(r) > threshold:
                pairs.append((cols[i], cols[j], float(r)))
    return pairs
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_collinearity.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/collinearity.py tests/test_collinearity.py
git commit -m "feat(ml): correlation_report (|r|>threshold pairs)"
```

---

### Task 8: `collinearity.prune_by_vif`

**Files:**
- Modify: `src/robusta_ml/collinearity.py`
- Test: `tests/test_collinearity.py`

**Interfaces:**
- Produces: `prune_by_vif(X: pd.DataFrame, vif_threshold: float = 10.0) -> tuple[pd.DataFrame, list[tuple[str, float]], pd.DataFrame]` — remove iterativamente a feature de maior VIF enquanto houver VIF > threshold. Devolve `(X_reduzido, dropadas[(col, vif)], vif_table[feature, vif])`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_collinearity.py  (append)
from robusta_ml.collinearity import prune_by_vif

def test_prune_by_vif_removes_redundant():
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=200)
    X = pd.DataFrame({
        "x1": x1,
        "x1_dup": x1 + rng.normal(scale=1e-3, size=200),  # quase idêntica a x1
        "x3": rng.normal(size=200),                        # independente
    })
    Xr, dropped, vif_table = prune_by_vif(X, vif_threshold=10.0)
    dropped_cols = {c for c, _ in dropped}
    assert dropped_cols & {"x1", "x1_dup"}          # uma das colineares saiu
    assert "x3" in Xr.columns                        # a independente ficou
    assert (vif_table["vif"] <= 10.0 + 1e-6).all()   # nada acima do limiar sobra
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_collinearity.py::test_prune_by_vif_removes_redundant -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/collinearity.py  (append)
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor

def _vifs(X: pd.DataFrame) -> list[float]:
    arr = X.values.astype(float)
    return [variance_inflation_factor(arr, i) for i in range(arr.shape[1])]

def prune_by_vif(X: pd.DataFrame, vif_threshold: float = 10.0):
    X = X.copy()
    dropped = []
    while X.shape[1] > 1:
        vifs = _vifs(X)
        max_i = int(np.argmax(vifs))
        if vifs[max_i] <= vif_threshold:
            break
        dropped.append((X.columns[max_i], float(vifs[max_i])))
        X = X.drop(columns=X.columns[max_i])
    final = _vifs(X) if X.shape[1] >= 1 else []
    vif_table = pd.DataFrame({"feature": list(X.columns), "vif": final})
    return X, dropped, vif_table
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_collinearity.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/collinearity.py tests/test_collinearity.py
git commit -m "feat(ml): iterative VIF pruning (drop highest VIF>threshold)"
```

---

### Task 9: `ml_model.temporal_split`

**Files:**
- Create: `src/robusta_ml/ml_model.py`
- Test: `tests/test_ml_model.py`

**Interfaces:**
- Produces: `temporal_split(n: int, embargo: int, test_frac: float = 0.2) -> tuple[np.ndarray, np.ndarray]` — índices posicionais: treino = `[0, n − n_test − embargo)`, teste = `[n − n_test, n)`. Sem sobreposição; embargo = `h` linhas descartadas na fronteira.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ml_model.py
import numpy as np
from robusta_ml.ml_model import temporal_split

def test_temporal_split_embargo_and_no_overlap():
    train, test = temporal_split(n=100, embargo=20, test_frac=0.2)
    assert train.tolist() == list(range(0, 60))     # 80 - 20
    assert test.tolist() == list(range(80, 100))     # últimos 20
    assert set(train).isdisjoint(set(test))          # sem sobreposição
    # a fronteira [60,80) é o embargo (descartada)
    assert 70 not in train and 70 not in test
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ml_model.py -v`
Expected: FAIL (module/function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/ml_model.py
import numpy as np

def temporal_split(n: int, embargo: int, test_frac: float = 0.2):
    n_test = int(round(n * test_frac))
    test_start = n - n_test
    train_end = max(0, test_start - embargo)
    return np.arange(0, train_end), np.arange(test_start, n)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ml_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/ml_model.py tests/test_ml_model.py
git commit -m "feat(ml): temporal_split with embargo (anti look-ahead)"
```

---

### Task 10: `ml_model.standardize`

**Files:**
- Modify: `src/robusta_ml/ml_model.py`
- Test: `tests/test_ml_model.py`

**Interfaces:**
- Produces: `standardize(X_train, X_test, dummy_cols=None, standardize_dummies=True) -> tuple[pd.DataFrame, pd.DataFrame]` — z-score usando **média/desvio do treino** (ddof=0), aplicado a ambos. Se `standardize_dummies=False`, as colunas em `dummy_cols` ficam cruas. Desvio 0 vira 1 (evita divisão por zero).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ml_model.py  (append)
import pandas as pd
from robusta_ml.ml_model import standardize

def test_standardize_uses_train_stats_only():
    X_train = pd.DataFrame({"a": [0.0, 2.0, 4.0, 6.0]})   # média 3, desvio(ddof=0)=~2.236
    X_test = pd.DataFrame({"a": [3.0, 3.0]})               # = média do treino → vira 0
    Xtr, Xte = standardize(X_train, X_test)
    assert abs(Xtr["a"].mean()) < 1e-9                     # treino centrado em 0
    assert (Xte["a"].abs() < 1e-9).all()                   # teste padronizado c/ stats do treino
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ml_model.py::test_standardize_uses_train_stats_only -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/ml_model.py  (append)
def standardize(X_train, X_test, dummy_cols=None, standardize_dummies=True):
    mean = X_train.mean()
    std = X_train.std(ddof=0).replace(0, 1.0)
    if not standardize_dummies and dummy_cols:
        for c in dummy_cols:
            mean[c] = 0.0
            std[c] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ml_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/ml_model.py tests/test_ml_model.py
git commit -m "feat(ml): standardize with train-only stats (no leakage)"
```

---

### Task 11: `ml_model.fit_ols` + `evaluate`

**Files:**
- Modify: `src/robusta_ml/ml_model.py`
- Test: `tests/test_ml_model.py`

**Interfaces:**
- Consumes: nada de tasks anteriores (recebe X/y prontos).
- Produces:
  - `fit_ols(X_train_std: pd.DataFrame, y_train: pd.Series)` → resultado do `statsmodels` OLS (com constante).
  - `evaluate(res, X_train_std, y_train, X_test_std, y_test) -> dict` → `{r2_train, r2_test, n_train, n_test}` (R² de teste é *out-of-sample*, pode ser negativo — honesto).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ml_model.py  (append)
import numpy as np
from robusta_ml.ml_model import fit_ols, evaluate

def test_fit_ols_recovers_planted_relationship():
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    y = 2.0 * x + rng.normal(scale=0.01, size=400)
    X = pd.DataFrame({"x": x})
    Xtr, ytr = X.iloc[:300], pd.Series(y[:300])
    Xte, yte = X.iloc[300:], pd.Series(y[300:])
    res = fit_ols(Xtr, ytr)
    assert abs(res.params["x"] - 2.0) < 0.05          # coef recuperado
    m = evaluate(res, Xtr, ytr, Xte, yte)
    assert m["r2_test"] > 0.9 and m["n_test"] == 100
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ml_model.py::test_fit_ols_recovers_planted_relationship -v`
Expected: FAIL (function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/ml_model.py  (append)
import statsmodels.api as sm

def fit_ols(X_train_std, y_train):
    X = sm.add_constant(X_train_std, has_constant="add")
    return sm.OLS(y_train.astype(float), X).fit()

def evaluate(res, X_train_std, y_train, X_test_std, y_test):
    Xte = sm.add_constant(X_test_std, has_constant="add")
    pred = res.predict(Xte)
    ss_res = float(((y_test.values - pred.values) ** 2).sum())
    ss_tot = float(((y_test.values - y_test.values.mean()) ** 2).sum())
    r2_test = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "r2_train": float(res.rsquared),
        "r2_test": r2_test,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ml_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/ml_model.py tests/test_ml_model.py
git commit -m "feat(ml): fit_ols + out-of-sample evaluate (R² train vs test)"
```

---

### Task 12: `data.load_prices` (+ helper puro `normalize_ohlcv`)

**Files:**
- Create: `src/robusta_ml/data.py`
- Test: `tests/test_data.py` (só o helper puro; `load_prices` toca a rede e NÃO é unit-testado)

**Interfaces:**
- Produces:
  - `normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame` — ordena por índice ascendente e devolve colunas `Open, High, Low, Close, Volume` (puro).
  - `load_prices(ticker: str, period: str) -> pd.DataFrame` — baixa via yfinance e chama `normalize_ohlcv` (único ponto de rede).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_data.py
import pandas as pd
from robusta_ml.data import normalize_ohlcv

def test_normalize_orders_and_selects_ohlcv():
    idx = pd.to_datetime(["2020-01-03", "2020-01-01", "2020-01-02"])
    df = pd.DataFrame({
        "Open": [3, 1, 2], "High": [3, 1, 2], "Low": [3, 1, 2],
        "Close": [3, 1, 2], "Volume": [3, 1, 2], "Extra": [9, 9, 9],
    }, index=idx)
    out = normalize_ohlcv(df)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert out.index.is_monotonic_increasing
    assert out["Close"].tolist() == [1, 2, 3]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_data.py -v`
Expected: FAIL (module/function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/data.py
import pandas as pd
import yfinance as yf

_OHLCV = ["Open", "High", "Low", "Close", "Volume"]

def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_index()
    return out[_OHLCV].copy()

def load_prices(ticker: str, period: str) -> pd.DataFrame:
    raw = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return normalize_ohlcv(raw)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_data.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/robusta_ml/data.py tests/test_data.py
git commit -m "feat(ml): load_prices (yfinance) + pure normalize_ohlcv"
```

---

### Task 13: `run_mma_ml` — pipeline + entrypoint + relatório

**Files:**
- Create: `src/robusta_ml/run_mma_ml.py`
- Test: `tests/test_run_mma_ml.py` (testa `run_pipeline` com preços sintéticos, offline)

**Interfaces:**
- Consumes: `target.add_forward_returns`, `features_mma.build_features`, `collinearity.drop_near_constant`/`prune_by_vif`, `ml_model.temporal_split`/`standardize`/`fit_ols`/`evaluate`, `config`.
- Produces:
  - `run_pipeline(prices, windows, tols, persists, horizons, slope_lag, min_events, test_frac, vif_threshold, standardize_dummies) -> dict[int, dict]` — por horizonte: `{r2_train, r2_test, n_train, n_test, dropped_near_constant, dropped_vif, coefs}`.
  - `main() -> None` — I/O: baixa PETR4, roda `run_pipeline` com `config`, imprime e salva `OUTPUT_DIR/mma_ml_report.xlsx`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_run_mma_ml.py
import numpy as np, pandas as pd
from robusta_ml.run_mma_ml import run_pipeline

def _synthetic_prices(n=400):
    # tendência + ruído determinístico, OHLCV mínimo (só Close importa aqui)
    rng = np.random.default_rng(7)
    close = 10 + np.cumsum(rng.normal(0.05, 1.0, size=n))
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": 1.0}, index=idx)

def test_run_pipeline_reports_per_horizon():
    prices = _synthetic_prices()
    rep = run_pipeline(
        prices, windows=[5, 10], tols=[0.0, 0.02], persists=[0, 1, 2],
        horizons=[5, 10], slope_lag=5, min_events=5, test_frac=0.2,
        vif_threshold=10.0, standardize_dummies=True,
    )
    assert set(rep.keys()) == {5, 10}
    for h, r in rep.items():
        assert {"r2_train", "r2_test", "n_train", "n_test", "coefs"} <= set(r)
        assert r["n_train"] > 0 and r["n_test"] > 0
        assert isinstance(r["coefs"], pd.DataFrame)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_run_mma_ml.py -v`
Expected: FAIL (module/function missing)

- [ ] **Step 3: Write minimal implementation**

```python
# src/robusta_ml/run_mma_ml.py
from pathlib import Path
import pandas as pd
from robusta_ml import config
from robusta_ml.data import load_prices
from robusta_ml.target import add_forward_returns
from robusta_ml.features_mma import build_features
from robusta_ml.collinearity import drop_near_constant, correlation_report, prune_by_vif
from robusta_ml.ml_model import temporal_split, standardize, fit_ols, evaluate

def run_pipeline(prices, windows, tols, persists, horizons, slope_lag,
                 min_events, test_frac, vif_threshold, standardize_dummies):
    df, feats = build_features(prices.copy(), windows, tols, persists, slope_lag)
    df = add_forward_returns(df, horizons)
    reports = {}
    for h in horizons:
        # linhas com features e alvo válidos (descarta warm-up e cauda NaN)
        cols = feats + [f"ret_{h}d"]
        d = df[cols].dropna().reset_index(drop=True)
        n = len(d)
        train_idx, test_idx = temporal_split(n, embargo=h, test_frac=test_frac)
        y = d[f"ret_{h}d"]
        X = d[feats]
        X_train_full = X.iloc[train_idx]
        # poda de colinearidade SÓ no treino
        X_train_nc, dropped_nc = drop_near_constant(X_train_full, min_events)
        X_train_vif, dropped_vif, _vif = prune_by_vif(X_train_nc, vif_threshold)
        kept = list(X_train_vif.columns)
        dummy_cols = [c for c in kept if "state" in c or "signal" in c or "persist" in c]
        Xtr_std, Xte_std = standardize(
            X_train_vif, X.iloc[test_idx][kept], dummy_cols, standardize_dummies)
        res = fit_ols(Xtr_std, y.iloc[train_idx])
        metrics = evaluate(res, Xtr_std, y.iloc[train_idx], Xte_std, y.iloc[test_idx])
        coefs = pd.DataFrame({"feature": res.params.index,
                              "coef": res.params.values,
                              "p_value": res.pvalues.values}).sort_values(
            "coef", key=lambda s: s.abs(), ascending=False)
        reports[h] = {**metrics, "dropped_near_constant": dropped_nc,
                      "dropped_vif": [c for c, _ in dropped_vif], "coefs": coefs}
    return reports

def main() -> None:
    prices = load_prices(f"{config.TICKER}{config.TICKER_SUFFIX}", config.PERIOD)
    rep = run_pipeline(prices, config.WINDOWS, config.TOLS, config.PERSISTS,
                       config.HORIZONS, config.SLOPE_LAG, config.MIN_EVENTS,
                       config.TEST_FRAC, config.VIF_THRESHOLD, config.STANDARDIZE_DUMMIES)
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out / "mma_ml_report.xlsx", engine="openpyxl") as writer:
        for h, r in rep.items():
            print(f"[h={h}d] R² treino={r['r2_train']:.4f}  teste={r['r2_test']:.4f}  "
                  f"n_train={r['n_train']} n_test={r['n_test']}  "
                  f"dropadas(nc={len(r['dropped_near_constant'])}, vif={len(r['dropped_vif'])})")
            r["coefs"].to_excel(writer, sheet_name=f"coefs_{h}d", index=False)
    print(f"Relatório salvo em {out}/mma_ml_report.xlsx")

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_run_mma_ml.py -v`
Expected: PASS

- [ ] **Step 5: Run the full suite + a real smoke run**

Run: `uv run pytest`
Expected: todos verdes.
Run (rede, opcional — baixa PETR4): `$env:PYTHONPATH="src"; uv run python -m robusta_ml.run_mma_ml`
Expected: imprime R² treino/teste por horizonte e salva `src/output/mma_ml_report.xlsx`.

- [ ] **Step 6: Commit**

```bash
git add src/robusta_ml/run_mma_ml.py tests/test_run_mma_ml.py
git commit -m "feat(ml): run_pipeline + entrypoint (per-horizon report, xlsx)"
```

---

## Fases seguintes (fora deste plano — ver `planning/2026-08-10-mma-ml-design.md` §9)

- **Fase 2 — Regularização:** OLS × Ridge × Lasso sobre o mesmo X.
- **Fase 3 — Cross-asset:** features de BOVA11/SMAL11; desgastar mais a mma.
- **Backlog aberto:** dummies de rompimento **short** (lado vendido), entre outros.

## Self-review (feito ao escrever)

- **Cobertura do spec:** dados/alvo (T2, T12), features legadas+contínuas (T3–T5), colinearidade em 3 passos (T6–T8), validação temporal+embargo+padronização (T9–T10), OLS+avaliação OOS (T11), pipeline+relatório (T13). ✓
- **Sem placeholders:** todo passo tem teste e implementação reais. ✓
- **Consistência de tipos/nomes:** nomes de coluna e assinaturas travados nas Global Constraints e reusados entre tasks (`build_features → feats`; `kept`/`dummy_cols` no pipeline; `mma_persist_..._k{k}`). ✓
- **Pendência de design registrada:** `STANDARDIZE_DUMMIES=True` (decisão reversível de 1 linha em `config.py`).
