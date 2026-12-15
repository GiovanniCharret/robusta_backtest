# Modelo ML #1 (mma → retorno) — Plano de Implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

---

## ✅ STATUS (atualizado 2026-12-13): Tasks 1–13 + experimentos + páginas v1, v3 (com a v3.2 e a tela da v6), v4 em observação e método + lista pro

**Todas as 13 tasks abaixo estão implementadas, testadas e commitadas** (branch `feat/mma-ml`,
depois mesclada em `main`; **116 testes verdes** hoje, offline, depois da faxina de 30/11/2026 (eram 135, ficaram 97) e do painel de classificação). As caixas `- [ ]` no corpo das tasks são
o **registro histórico do build** (todas feitas) — não relê-las como pendências. O que mudou em
relação ao plano original e o que veio depois está resumido nesta seção; ela é a fonte de verdade
do estado atual.

**Desde 23/08/2026 há publicação diária no ar**, em repositório próprio. Em **07/09/2026** ela
passou de uma para **três páginas** (triagem, gatilhos de proteção e método), e em **12/10/2026**
para **quatro**, com a faixa extrema (v3, o indício do achado W). Em **04/11/2026** a tela de
gatilhos (v2) foi **descontinuada** e, no mesmo dia, entrou a v4 (bancos e elétricas, em observação):
são de novo **quatro** páginas (ver o retorno de uso abaixo). São 96 testes do lado de lá — ver
a seção "🚀 PRODUÇÃO" mais abaixo antes de mexer em `data.py`, `target.py`, `features_mma.py`,
`qualidade_dados.py` ou nas funções de faixa de `extremos.py`. **Os artefatos sincronizados à mão**:
o `nucleo/`, os três arquivos `estudo/faixa_extrema_*.csv` (v3), os dois `estudo/setores_*.csv` (v4) e a lista de papéis
`lista_tickers_liquidos.xlsx`. O `estudo/setups.csv` (v2) saiu de lá com a v2; **não rodar mais
`robusta_ml.exporta_setups`**, que o recriaria.

**Fase encerrada em 07/09/2026.** A linha da proteção saiu do laboratório e está publicada.

**Primeiro retorno de uso real (12/10/2026), depois de um mês acompanhando os alertas:**
- O usuário monta posição olhando os horizontes de **45 e 20 pregões**; os de 3, 5 e 10 entram como
  reforço do mesmo gatilho, não como alternativa. Isto é preferência de uso, e **não revoga** o
  registro de 05/09/2026 de que o estudo não privilegia horizonte nenhum.
- A tela de gatilhos passou a ser **uma tabela só, com um papel por linha**, ordenada pela soma dos
  dias dos horizontes em que o papel dispara; os números da linha vêm do maior horizonte, e a coluna
  de proteção crua saiu (fica o limite inferior). Mudança só do lado da publicação, registrada como
  **nota na v2** — a próxima versão nasce quando o modelo mudar. Testes de lá: 67 → 82.
- Abriu-se uma **fase de exploração com um papel só** (VALE3, período `max`) — ver a seção logo
  abaixo. Seis ideias testadas, nenhuma adotada; o pacote `robusta_ml` não mudou (122 testes).

**Segundo retorno de uso real (04/11/2026), depois de duas semanas com a v3:**
- **A v2 (gatilhos de proteção) foi descontinuada.** Nas palavras do usuário, ela "perdeu a
  funcionalidade para a v3, que é mais criteriosa e melhor elaborada". Fica **só o registro dos
  avanços**: a versão continua em `versoes.py` (estado "descontinuada", com nota de 04/11/2026 e a
  receita de retorno pelo commit `84bfcb5` de lá), publicada na página de método.
- Do lado de lá saíram `alertas.html`, `gerar_alertas.py`, `template_alertas.html`,
  `estudo/setups.csv`, `estudo/PROVENIENCIA.md` e os testes da v2; as duas contas de download
  (`pregoes_necessarios`, `periodo_do_download`) foram para `gerar_extremos.py`, que passou a
  gravar o `saida/estado.json`. O contador da barra de abas agora conta **destaques da faixa
  extrema**. Testes de lá: 122 → 93 (os 29 a menos eram da v2; entraram 6 que garantem que nada
  aponta para a página retirada).
- **Aqui nada mudou no código.** `exporta_setups.py`, `rank_protecao.py` e os achados N a U ficam
  como registro e para reprodução; só não alimentam mais tela nenhuma.
- **No mesmo dia, o teste por setor e a v4.** Agrupar por setor não separou os papéis, mas
  elétricas e bancos no decil 0 ficaram no topo. Eles viraram uma **hipótese travada**, publicada
  como v4 ("em observação"). Ver a seção "Hipótese travada e a v4 da tela", abaixo do resultado do
  teste por setor.

**Terceiro retorno, 13/12/2026 — o colado que caiu sozinho, a lista pro e o dólar** (detalhes nas
seções de 13/12/2026, do "PRÉ-REGISTRO — os papéis colados no setor e no Ibovespa" ao "RESULTADO —
fase 3, teste do dólar disparando"):
- **Achado do dia:** o papel do terço mais colado ao próprio grupo que chega ao corte de 2,5% da v3
  com o grupo fora do fundo **caiu em 68% dos dias** nos 45 pregões seguintes (49% num dia qualquer),
  retorno médio −11,3%, 19 episódios, valor-p 0,005. Hipótese nascida dos dados (a réplica fora da
  lista ficou sem casos); os episódios curtos subiram e os longos caíram. É o primeiro sinal do
  projeto para **desmontar posição** (proteção, não venda a descoberto).
- **Na tela (publicado, commit `957c83b` de lá; laboratório fixado em `f995c5d`):** a **v3.2** marca a
  linha da v3 com **"caiu sozinho"** (cor de alerta, fora da contagem de destaques), e a marca abre a
  **tela da v6** (`colados.html`): o que quer dizer, desde quando o papel cai sozinho e quem é
  acompanhado (38 papéis). Gravada todo dia por `gerar_extremos.py`.
- **A lista de papéis passou a ser a do usuário:** `src/entrada/tickers_liquidos_pro.xlsx` (134
  papéis, grupos por negócio, controladora, receita dolarizada). A de `scripts legados/` é legado. A
  v3 mede 129 papéis com corte.
- **Fase 3 (dólar) encerrada sem sinal:** a receita dolarizada aparece fraca nos preços (petróleo e
  grãos andam contra o dólar) e o dólar disparando não muda a leitura da v3. Reabrir só com a
  classificação refinada (quem ganha com o dólar e quem ganha com a commodity), por decisão do usuário.
- **Pendências:** os limiares da amplitude (v3.1) seguem os de 70 papéis; os roteiros de
  `estudos/dolar/` e estes registros não foram commitados (o usuário dispensou em 13/12/2026).

### 🧹 Faxina de 30/11/2026 — 56 arquivos fora do repositório

Decisão do usuário na revisão de conteúdo (137 arquivos, todos decididos). Nenhuma conclusão mudou:
os vereditos seguem neste documento. O último commit com tudo é `131dd76`; para recuperar um arquivo,
`git checkout 131dd76 -- <caminho>`.

| tema | o que saiu |
|---|---|
| linha dos mínimos quadrados, de agosto | `binning`, `collinearity`, `mlp_compare`, `run_mma_ml`, `sweep_windows`, `viz` e os seis testes |
| proteção por episódio, fora da tela | `permutacao`, `setup_por_papel`, `triagem` e os dois testes |
| desenho e revisão crítica de agosto | `2026-08-10-mma-ml-design` e `ADVERSARIAL_REVIEW` (`.md` e `.html`) |
| planos encerrados do rebuild nº 1 | a pasta `planning/finished.read_only/` (nove arquivos) |
| páginas de outra pesquisa | cinco páginas de `planning/html/`; ficou `IDEIAS_MMA_EXTREMOS.html` |
| galeria de exemplos de HTML | vinte páginas; ficou a `01-exploration-code-approaches.html`, par do `PROMPT_COMPANION_HTML.md` |
| notas pessoais | `rede_neural_modelo_asap.py` |

Saíram também, por dentro dos arquivos que ficaram: 28 constantes do `config.py` que só os módulos
retirados liam; as funções `evaluate` e `directional_report` (`ml_model.py`) e
`setup_mais_protegido` (`sweep_decis.py`), que nenhum módulo chamava; e `graphviz` do
`requirements.txt`.

Testes: 135 → 97; 35 eram dos módulos retirados e três, das funções retiradas. O teste de `fit_ols`
ficou, sem a parte que media com `evaluate`. **As menções a esses arquivos no resto
deste documento são registro histórico** e ficaram como estavam. Os números do achado Q (teste de permutação) só se refazem
depois de recuperar `permutacao.py`.

### 📌 PRÉ-REGISTRO — métricas de classificação sobre as regras da v1 e da v3, exemplo com a VALE3 (30/11/2026)

**Escrito ANTES de rodar.** Pedido do usuário, que estuda `scikit-learn`: ler as regras que **já
existem** como classificadores (matriz de confusão, acurácia, curva CAP — *cumulative accuracy
profile*, perfil de acurácia acumulada — e `r2_score`). É **descrição, não teste**: nada muda na v1
nem na v3, e nenhuma janela é escolhida pelo resultado. Primeiro só a **VALE3**, numa página de
exemplo da v3 para o usuário avaliar; os roteiros vêm depois, se ele aprovar.

**Desenho.** O da v3, sem mudança: nove janelas, 20 e 45 pregões, cortes de 2,5% e 5% do treino de cada
divisão, embargo igual ao horizonte, contagem por dia. A regra prevê "sobe" nos dias abaixo do corte
e "não sobe" nos demais. A nota da CAP é o **percentil do dia no treino da própria divisão**. O
`r2_score` usa a regra como regressor de dois valores: o retorno médio do treino abaixo e acima do
corte. **Placebo:** 500 séries que mantêm o tamanho do movimento de cada dia e sorteiam a direção, com
cortes refeitos; aparece como faixa de 5% a 95%, **sem valor-p e sem veredito**.

**PREVISÃO DO ASSISTENTE:** acurácia abaixo de "sempre sobe" em todas as 36 leituras; `r2_score` entre
−0,05 e +0,02; a CAP quase na diagonal, com algum ganho só no começo; a maioria das leituras dentro
da faixa do placebo.

**Ordem combinada com o usuário (30/11/2026):** 1) este exemplo; 2) os indicadores; 3) os sete modelos
de `minhas_notas/ML_classification_templates` (frente nova, com pré-registro próprio). A coluna
"gráficos" já existiu na v3 (11 a 23/11/2026) e saiu por excesso de detalhe.

### 📊 RESULTADO — métricas de classificação, exemplo com a VALE3 (30/11/2026)

**Rodado depois do registro acima**, 500 séries, pregões até 30/11/2026. Página em
`planning/html/exemplo_painel_v3_VALE3.html`; roteiros de rascunho fora do pacote. As 36 leituras batem
com `mede_faixa_extrema` (mesma frequência, dias e taxa-base).

- **Acurácia:** de 45,7% a 48,4%, abaixo de "sempre sobe" (53,4% e 54,7%) nas 36.
- **`r2_score`:** de −0,051 a −0,006.
- **Curva CAP inteira:** dentro da faixa do acaso nas 18 tabelas.
- **Excesso de frequência contra a faixa do acaso:** 31 das 36 leituras dentro. Acima, só em 20 pregões:
  médias de 5, 10, 20 e 30 no corte de 2,5%, e de 30 no de 5%. Em 45 pregões, nenhuma. São médias
  vizinhas que repetem os mesmos dias, sem correção: **descrição de um papel, não indício**.

**A previsão do assistente** acertou a acurácia, a CAP e a maioria dentro da faixa, e errou por pouco o
mínimo do `r2_score` (−0,051, contra −0,05).

**Decisão do usuário (30/11/2026):** ficam quatro painéis — as nove médias contra o acaso, a matriz de
confusão, as métricas com a régua e a curva CAP. Saem a época por época, o `r2_score`, as 18 tabelas, o
"como ler" e a linha ilustrativa da coluna. A coluna "painel" entra na v3, antes de "dados" (resposta A).

**Implementado (30/11/2026):** aqui, `painel_classificacao.py` (15 testes, 97 → 112) mede e exporta um
arquivo por papel para `estudo/painel/` do repositório irmão. Lá, `painel.py` e `template_painel.html`
gravam a página só dos destaques do dia, e a tabela da v3 ganha a coluna; a v4 fica sem. A regra da
v3 não mudou.

**Só os destaques do dia (pedido do usuário, 30/11/2026):** medir os 82 papéis leva mais de uma hora,
porque cada um é medido 501 vezes (uma com preços reais e 500 sorteadas). O padrão passou a ser medir só
os destaques, lidos de `saida/estado.json` da publicação; `--todos` mede a lista. Testes: 112 → 116.

**A medida passa para o GitHub (decisão do usuário, 30/11/2026).** Os preços da tela eram do dia, mas a
régua da v3 (cortes e frequências) estava parada em **19/10/2026**, porque só o laboratório a media e
nada avisava. A publicação passa a baixar este repositório num commit fixado (`LAB_COMMIT`, no
`publicar.yml` de lá), medir a régua da v3 e o painel dos destaques todo dia, e mostrar "régua medida em".
Se a medida falhar ou perder mais de 5% dos papéis (`confere_regua.py`), vale a régua do repositório. A
regra da v3 não muda. **Para a fase de observação:** até a primeira publicação com o fluxo novo, os
destaques vêm da régua de 19/10; dali em diante, da régua do dia. São dois períodos, e não se somam sem
dizer. Simulado em 30/11: 8 papéis na faixa viram 6, e os destaques passam de VULC3 e POMO4 para só
VULC3. Régua da v4 (04/11) e amplitude (26/11) ficam como estão, por decisão pendente.

**Próximo passo combinado:** os sete modelos, com pré-registro próprio.

### 📌 PRÉ-REGISTRO — sete modelos sobre as flags de 2,5%, contra a v3 (01/12/2026)

**Escrito ANTES de abrir os dados reais** (antes só se mediu o tempo, numa série sorteada). Pedido do
usuário: comparar os sete modelos de `minhas_notas/ML_classification_templates` com a v3, usando a
**flag do percentil de 2,5%** como variável independente e **"não perdeu dinheiro"** (retorno em 45
pregões acima de zero) como variável dependente. A árvore de 24/11/2026 (pré-registro "a árvore de
decisão sobre os papéis padronizados, contra a v3") usou outra coisa: o **afastamento contínuo** de
uma média por vez, em que ela mesma escolhia o corte. Com a flag, é a primeira vez.

**Desenho.**
- **Papéis e divisões:** os do teste de 24/11 (70 com mais história, cinco divisões, treino acumulado
  e empilhado, embargo de 45, cada papel dividido antes de empilhar). Preços até 30/11/2026. Só entram
  dias com as nove médias medidas, para todos os modelos e a v3 lerem os mesmos dias.
- **Variáveis:** (A) **uma flag**, uma média por vez; (B) **as nove flags juntas**, o teste principal.
  A flag é 1 quando o afastamento fica abaixo do corte de 2,5% do treino do próprio papel.
- **Modelos, com os parâmetros dos notebooks:** regressão logística, vizinhos mais próximos (5, com os
  empatados entrando todos, porque dias de mesma flag são idênticos), máquina de vetores de suporte
  linear e de núcleo radial, Bayes ingênuo gaussiano, árvore por entropia sem limite, floresta de dez
  árvores por entropia. Padronização pelo treino. Dias de mesmo padrão são agrupados com peso, o que
  dá o ajuste exato (conferido contra o `scikit-learn` linha a linha em dados sorteados; a floresta
  sorteia dias com reposição, com números sorteados próprios).
- **Divisão aleatória dos notebooks (`train_test_split`): não usada**, porque põe no treino dias
  vizinhos dos de teste, com retornos sobrepostos.

**Leituras.**
1. **A previsão do modelo** (`predict`): matriz de confusão, acurácia, precisão e cobertura, contra
   "sempre sobe" e contra a v3. Descrição.
2. **O sinal do modelo**, para comparar falando tão pouco quanto a v3: os padrões de maior nota no
   treino até cobrir 2,5% dos dias de treino. Excesso de frequência por dia sobre a taxa-base do papel,
   peso igual por papel (mínimo de 5 dias). A v3 é a média das nove médias, como em 24/11.

**Placebo:** 200 simulações, uma moeda por data para os 70 papéis, com cortes, flags e modelos refeitos.

**Testes (sete):** a diferença entre o sinal de cada modelo e a v3, contra o placebo. **Um modelo
melhora a v3 só se** a diferença for positiva e o valor-p, corrigido por Holm entre os sete, ficar
abaixo de 5%. Fora disso, "não melhora". A flag única (A) é descrição: com uma variável de dois valores,
todo modelo só pode dar duas respostas.

**PREVISÃO DO ASSISTENTE:** em A, quase todos os modelos dizem "sobe" nos dois grupos, porque as duas
frequências passam de 50%; a acurácia será a de "sempre sobe". Em B, o `predict` quase não se afasta de
"sempre sobe", e as máquinas de vetores de suporte são as mais próximas dele. O sinal da árvore, dos
vizinhos e da floresta será parecido entre si (escolhem padrões raros) e abaixo da v3; o da logística
e o do Bayes, perto da v3. Nenhum melhora a v3.

### 📊 RESULTADO — sete modelos sobre as flags de 2,5%, contra a v3 (01/12/2026)

**Rodado depois do registro acima**, com as 200 simulações. Planilha em
`src/output/sete_modelos_resultado.xlsx`; roteiro de rascunho `sete.py`, fora do pacote.

| sinal (nove flags, 45 pregões) | excesso | placebo médio | menos a v3 | placebo da diferença (média / 95%) | valor-p | com Holm |
|---|---|---|---|---|---|---|
| v3 (média das nove) | +6,7 | +1,0 | — | — | — | — |
| regressão logística | +13,8 | +4,6 | +7,8 | +3,8 / +9,8 | 0,13 | 0,66 |
| vizinhos mais próximos | +13,1 | +3,6 | +7,1 | +2,7 / +9,5 | 0,085 | 0,59 |
| floresta | +13,1 | +3,7 | +6,9 | +2,9 / +9,4 | 0,11 | 0,66 |
| árvore | +12,8 | +3,7 | +6,8 | +2,8 / +9,4 | 0,11 | 0,66 |
| Bayes ingênuo | +11,8 | +3,2 | +5,2 | +2,4 / +9,9 | 0,17 | 0,66 |
| máquina de vetores linear | +8,7 | +0,7 | +1,9 | −0,2 / +8,7 | 0,25 | 0,66 |
| máquina de vetores radial | −0,1 | +0,3 | −6,9 | −0,6 / +6,4 | 0,93 | 0,93 |

**Veredito: nenhum dos sete melhora a v3.** Seis diferenças são positivas, mas em preços sem memória os
modelos também superam a v3 (perto de +3 pontos em cinco deles), e nenhuma passa de 5%, nem sem correção.

- **A flag única não distingue modelos.** Nos 45 casos (nove médias × cinco divisões), a alta passa de
  57% no treino dentro **e** fora da faixa; os sete dizem "sobe" nos dois grupos, com uma exceção (Bayes).
- **A previsão (`predict`) com nove flags** vira "sempre sobe" em seis modelos (acurácia de 55,3% a 55,4%,
  contra 55,4%). O Bayes é o oposto: calado em 91% dos dias, com precisão de 58,3%, contra 57,8% da v3
  em pelo menos uma média.
- **O que o sinal aprendeu:** quase sempre exige a flag da média de **200** (83% a 100% dos dias marcados
  pela logística). Juntando os dias, sem peso por papel, a precisão do sinal é de 59,8% a 62,4% (seis
  modelos; a radial, 56,3%, porque numa divisão marcou 95% do treino), contra 60,0% da v3 na média de 200
  e 62,7% na de 90.
- **Valor-p contra o acaso, sem comparar com a v3 (secundário, pedido do usuário em 01/12):** linear 0,005;
  vizinhos, árvore e floresta 0,010; logística 0,020; Bayes 0,030; radial 0,63; v3 0,090.
- **Secundário, sem registro:** contra o placebo, o sinal sozinho dá valor-p de 0,005 (linear) a 0,03
  (Bayes) em seis modelos, e a v3, 0,09. São lidos depois de ver os dados; não são achado.
- **A previsão do assistente** acertou a flag única, o "sempre sobe" (menos no Bayes) e o veredito. Errou o
  sinal: previu árvore, vizinhos e floresta abaixo da v3, e vieram acima; e previu que as duas
  máquinas de vetores seriam as mais próximas de "sempre sobe" (só a linear foi).

### 📌 PRÉ-REGISTRO — KNN e v3 lado a lado, só a VALE3 (01/12/2026)

**Escrito ANTES de rodar.** Pedido do usuário, para estudo de aprendizado de máquina: o KNN (*k-nearest
neighbors*, vizinhos mais próximos) com a VALE3, sem subtrair a v3 e sem síntese. É **estudo, não
teste**: o KNN foi escolhido depois de ver os sete modelos (seção "RESULTADO — sete modelos sobre as
flags de 2,5%"), e a VALE3 está entre aqueles 70 papéis. Não há veredito nem correção.

**Desenho (respostas do usuário: 1A, 3 de 5, 3A).**
- **Entrada:** o afastamento normalizado da v3, uma média por vez; nove médias × 20 e 45 pregões, 18
  tabelas. **Alvo:** retorno acima de zero. Preços do período `max`, baixados em 01/12/2026.
- **KNN:** k = 5, como no notebook; padronização pelo treino. Diz "sobe" com 3 dos 5 vizinhos ou mais.
- **v3:** cortes de 2,5% e 5% do treino. As duas regras leem os **mesmos dias de teste**, com a mesma
  taxa-base; cinco divisões por data, treino acumulado, embargo igual ao horizonte.
- **Acaso:** as mesmas 500 séries para as duas (`sorteia_direcao`, sementes 31000 a 31499), com cortes e
  vizinhos refeitos. Valor-p de um lado, (1 + séries iguais ou acima) ÷ (1 + séries medidas).
- **Medidas:** matriz de confusão, precisão, cobertura, acurácia, curva CAP e valor-p do excesso de
  precisão sobre a taxa-base e da razão da CAP. Na CAP, dias de nota igual entram em linha reta.
- **Saída:** `planning/html/knn_v3_VALE3.html`, com todos os dados, por divisão e dia a dia.

**PREVISÃO DO ASSISTENTE:** o KNN fala em 50% a 65% dos dias, com precisão a menos de 3 pontos da
taxa-base na maioria das 18 tabelas, razão da CAP entre −0,05 e +0,08 e valor-p acima de 0,10 na
maioria. Os 5 vizinhos vêm de 3 ou mais episódios na mediana, porque são dias próximos em
afastamento, e não em data.

### 📊 DADOS — KNN e v3 lado a lado, só a VALE3 (01/12/2026)

**Rodado depois do registro acima**, 500 séries. Sem síntese, a pedido do usuário: todos os números estão em
`planning/html/knn_v3_VALE3.html` (roteiro de rascunho `knn_vale.py`, fora do pacote). Conferência: as
previsões do KNN são iguais às do `scikit-learn` nas 18 tabelas e cinco divisões, e as 36 leituras da v3
batem com `mede_faixa_extrema`. Pregões de 07/01/2000 a 01/12/2026 (o último pode estar incompleto).

**A previsão do assistente** errou quanto o KNN fala (66% a 75% dos dias, contra 50% a 65%) e acertou a
precisão (a menos de 1 ponto da taxa-base nas 18), a razão da CAP (de −0,040 a +0,032), os valores-p acima de
0,10 (nas 18, nas duas medidas) e os episódios dos vizinhos (mediana 4 ou 5).

### 📌 PRÉ-REGISTRO — KNN e v3 na VALE3 com o mesmo X filtrado (01/12/2026)

**Escrito ANTES de rodar.** Pedido do usuário: na rodada anterior (seção "DADOS — KNN e v3 lado a lado, só
a VALE3") o KNN lia todos os dias e a v3 só a cauda. Agora as duas leem **os mesmos dias**.

**O que muda.** Em cada média, horizonte, divisão e corte (2,5% e 5% do treino), o X fica só com os dias
abaixo do corte, **no treino e no teste**. O KNN (k = 5, "sobe" com 3 de 5) treina e responde só neles. São
36 tabelas. O resto é igual: alvo, cinco divisões, embargo e as mesmas 500 séries (sementes 31000 a
31499), com cortes e vizinhos refeitos. Preços até 30/11/2026, para não usar o pregão incompleto de 01/12.

**Consequência do filtro.** Dentro da cauda a v3 diz "sobe" em todos os dias: a precisão dela é a taxa-base
da cauda, e os falsos e os verdadeiros negativos são zero por construção. O KNN só pode escolher parte
desses dias. Por isso há duas bases: a **da cauda** (a da v3) e a **de todos os dias** de teste.

**Medidas:** precisão do KNN menos a da v3, nos mesmos dias; excesso de cada regra sobre a taxa-base de todos
os dias; razão da CAP dentro da cauda (KNN pelos votos, v3 pela profundidade); matrizes, curvas e valores-p
crus, de um lado. Estudo, sem veredito e sem correção.

**PREVISÃO DO ASSISTENTE:** o KNN fala em 70% a 95% dos dias da cauda; a precisão dele menos a da v3 fica
entre −5 e +5 pontos na maioria das 36; valores-p dessa diferença acima de 0,10 na maioria; a razão da
CAP do KNN dentro da cauda, entre −0,2 e +0,2.

### 📊 DADOS — KNN e v3 na VALE3 com o mesmo X filtrado (01/12/2026)

**Rodado depois do registro acima**, 500 séries, preços até 30/11/2026. Sem síntese: os números das 36 tabelas
estão em `planning/html/knn_v3_VALE3_mesmo_x.html` (roteiro de rascunho `knn_cauda.py`, fora do pacote).
Conferência: previsões do KNN iguais às do `scikit-learn`; as 36 leituras da v3 batem com
`mede_faixa_extrema`.

**A previsão do assistente** acertou quanto o KNN fala (73% a 98% da cauda, contra 70% a 95%), salvo em
três tabelas acima de 95%; a diferença para a v3 (de −3,9 a +3,3 pontos, as 36 dentro de ±5); os valores-p da
diferença acima de 0,10 (as 36; o menor é 0,110); e a razão da CAP do KNN (de −0,18 a +0,18).

### 📌 PRÉ-REGISTRO — KNN na cauda, cinco papéis, nove distâncias juntas (01/12/2026)

**Escrito ANTES de rodar.** Continuação do estudo de aprendizado de máquina na cauda (seção "DADOS — KNN e v3
na VALE3 com o mesmo X filtrado"). Decisões do usuário: cinco papéis de segmentos diferentes, as nove
distâncias juntas, só o KNN por enquanto e **prova final trancada**.

**🔒 A trava.** O refinamento usa só preços **até 31/12/2021** (os arquivos são cortados antes de qualquer
conta, então nenhum retorno passa dessa data). O período de **2022 a 2026 só será aberto uma vez**, quando o
usuário escolher um modelo, com registro próprio. Ressalva: nos sete modelos e na VALE3 isolada, 2022 a 2026
já foi visto; nos outros quatro papéis, nunca um a um.

**Papéis:** VALE3, PETR4, BBDC3, LREN3 e KLBN11. O usuário mandou trocar a SUZB3 pela KLBN4; a KLBN4 não passa
na peneira de liquidez com treino utilizável, e entra a **KLBN11**, a unit da mesma empresa, que só tem
teste em 2018 a 2021. Escolha do assistente, a confirmar.

**Desenho.**
- **Divisões:** 2006, 2010, 2014 e 2018 (quatro anos cada), treino acumulado, embargo igual ao horizonte,
  cada papel dividido antes de empilhar, peneira por divisão.
- **X:** os nove afastamentos normalizados do dia. O dia entra quando **pelo menos uma** das nove médias está
  abaixo do corte (2,5% ou 5%) do treino do próprio papel; filtro igual no treino e no teste.
- **y:** retorno em 20 ou 45 pregões acima de zero. São quatro conjuntos (dois horizontes × dois cortes).
- **KNN:** distância euclidiana, padronização pelo treino empilhado, "sobe" com mais da metade dos votos.
  k = **5** (o principal, "3 de 5") e a curva de k = 11, 21, 51 e 101, toda mostrada.
- **v3:** diz "sobe" em todos os dias do conjunto. Na CAP, ordena pelo menor percentil entre as nove médias.
- **Acaso:** 500 séries (sementes 32000 a 32499), **uma moeda por data para os cinco**, com cortes, cauda,
  padronização e vizinhos refeitos; as mesmas para KNN e v3 e para todos os k.
- **Medidas:** matrizes, precisão do KNN e da v3 nos mesmos dias, excesso sobre a taxa-base (a do próprio papel
  em todos os dias de teste), razão da CAP na cauda, valores-p crus, de um lado. Episódios contados no
  calendário comum (um por mercado). Por divisão, por papel e dia a dia.

**Como se escolhe.** Nada é escolhido aqui. Se o usuário escolher um k olhando a curva, isso fica registrado
como escolha feita nestes dados, e só a prova final conta.

**PREVISÃO DO ASSISTENTE:** com k = 5, o KNN fala em 70% a 90% da cauda e a diferença de precisão para a v3 fica
entre −3 e +4 pontos nos quatro conjuntos. Com k maior, ele fala em quase tudo e a diferença encolhe para
perto de zero. A razão da CAP do KNN cresce com k e passa de +0,05 em algum conjunto. Nenhuma diferença
com valor-p abaixo de 0,05 em k = 5.

### 📊 DADOS — KNN na cauda, cinco papéis, nove distâncias juntas (01/12/2026)

**Rodado depois do registro acima**, 500 séries, preços até 31/12/2021 (último dia de teste: 01/12/2021).
**2022 a 2026 continua trancado.** Números das 20 combinações em `planning/html/knn_cauda_cinco_papeis.html`
(roteiro de rascunho `knn_nove.py`, fora do pacote). Conferência: as previsões do KNN são iguais às do
`scikit-learn` nos 300 ajustes conferidos.

| conjunto (pregões / corte) | dias | episódios | v3 | KNN k = 5 | diferença | valor-p | razão da CAP: KNN k = 5 / v3 |
|---|---|---|---|---|---|---|---|
| 20 / 2,5% | 1.425 | 45 | 58,4% | 56,2% | −2,1 | 0,88 | −0,05 / +0,15 |
| 20 / 5% | 2.298 | 32 | 56,0% | 55,5% | −0,4 | 0,61 | 0,00 / +0,13 |
| 45 / 2,5% | 1.404 | 17 | 66,4% | 68,1% | +1,7 | 0,18 | +0,11 / +0,16 |
| 45 / 5% | 2.255 | 12 | 62,1% | 64,4% | +2,3 | 0,074 | +0,09 / +0,17 |

Nenhuma das 20 diferenças tem valor-p abaixo de 5% (o menor é 0,074). Dentro da cauda, a ordem pela profundidade
(v3) tem razão da CAP maior que a do KNN nas 20; nos quatro conjuntos, +0,13 a +0,17, com valor-p de 0,012 a
0,062, sem correção.

**A previsão do assistente** acertou a faixa da diferença em k = 5, a ausência de valor-p abaixo de 0,05 e a razão
acima de +0,05. Errou um pouco quanto o KNN fala (68% a 75%, contra 70% a 90%) e errou que a razão cresce com
k: em 45 pregões ela cai, e em 20 ela sobe e desce.

### 📌 PRÉ-REGISTRO — a grade do KNN, uma média por vez, quase 100 papéis (01/12/2026)

**Escrito ANTES de rodar no real** (antes só se mediu o tempo, em três séries sorteadas de sementes 99001 a 99003).
Continuação da seção "DADOS — KNN na cauda, cinco papéis, nove distâncias juntas". Decisões do usuário: uma
média por vez (a profundidade não se dilui), ranking de janela, horizonte e k, treino com todos os papéis,
peso igual por divisão, e os dois rankings (exigindo metade e livre). A KLBN11 ficou confirmada.

**🔒 A trava continua.** Os preços são cortados em 31/12/2021 antes de qualquer conta. O usuário escolhe **um**
setup olhando este ranking, e 2022 a 2026 é aberto **uma vez**, com registro próprio. Ressalva: a v3, os sete
modelos e a VALE3 isolada já foram medidos nesse período.

**Papéis:** os 78 da `tickers_liquidos.xlsx` com alguma divisão aprovada até 2021 (19, 44, 59 e 78 nas quatro).
**Divisões:** 2006, 2010, 2014 e 2018, quatro anos cada, treino acumulado, embargo igual ao horizonte, cada papel
dividido antes de empilhar. Só dias com as nove médias medidas.

**A grade (630):** janelas 5, 10, 20, 30, 45, 60, 90, 130 e 200; horizontes 10, 15, 20, 30 e 45 pregões; cortes de
2,5% e 5%; k = 5, 11, 21, 51, 101, 201 e 501 (se o k passa do tamanho da cauda de treino, vale a cauda toda).
- **X:** o afastamento normalizado daquela média só. O dia entra quando está abaixo do corte do treino do próprio
  papel; filtro igual no treino e no teste. **y:** retorno do horizonte acima de zero.
- **KNN:** "sobe" com mais da metade dos votos. **v3:** "sobe" em todos os dias do conjunto.

**A medida do ranking.** Em cada divisão, precisão do KNN menos a da v3 nos mesmos dias; depois a **média das quatro
com peso igual** (divisão em que o KNN não diz "sobe" nenhuma vez vale zero). A ordem é pela **nota**: essa média
menos a média dela no acaso, dividida pelo desvio dela no acaso.
- **Ranking exigindo:** só combinações em que o KNN fala em pelo menos metade da cauda (média das quatro divisões).
- **Ranking livre:** as 630.

**Acaso:** 500 séries (sementes 33000 a 33499), uma moeda por data para todos os papéis, com cortes, cauda e vizinhos
refeitos. Valor-p cru, de um lado, por combinação; e o **valor-p descontado pela procura**: em cada série fica a
maior nota entre as combinações daquele ranking (a exigência refeita na série), e a campeã real é comparada com as
500 maiores. Descrição, fora do ranking: acurácia, matrizes, excesso sobre a taxa-base do papel na divisão, razão da
CAP na cauda (a ordem da v3 é o percentil do dia no treino do papel), episódios no calendário comum, por divisão.
Dia a dia só das dez primeiras de cada ranking.

**Como se lê.** Nada é aprovado aqui; o valor-p descontado diz se a campeã passa do que a procura acha por sorte. Olhar
também se as vizinhas na grade ajudam e se as quatro divisões têm o mesmo sinal. **Teste único de novidade:** a
prova final.

**PREVISÃO DO ASSISTENTE:** a nota da campeã fica entre 2 e 3,5 nos dois rankings, com valor-p descontado acima de
0,10 nos dois. A diferença da campeã que exige metade fica entre +1 e +5 pontos. O exemplo do usuário (90 / 15 / k = 5)
fica entre −2 e +2 nos dois cortes. A maior parte das combinações de k = 5 fica a menos de 2 pontos da v3.


### 📊 DADOS — a grade do KNN, uma média por vez, quase 100 papéis (01/12/2026)

**Rodado depois do registro acima**, 630 combinações, 500 séries, preços até 31/12/2021. **Correção ao registro:** dos 78
aprovados na peneira, só **67** têm os 300 dias de treino para entrar num teste; por divisão são 11, 25, 45 e 67 (o
registro dizia 19, 44, 59 e 78). **2022 a 2026 continua trancado.** Os números estão em `planning/html/knn_grade_uma_media.html` (roteiros de rascunho `grade.py`,
`grade_run.py` e `monta_grade.py`, fora do pacote). Uma primeira rodada foi interrompida por falta de memória sem
gravar nada; a segunda refez tudo com as mesmas sementes. Conferências: votos idênticos aos do `scikit-learn` nos
2.520 ajustes; as 2.520 diferenças por divisão recontadas a partir das matrizes.

- **Os dois rankings são iguais:** nas 630 o KNN fala em pelo menos 64% da cauda, então a exigência não tira nenhuma.
- **A campeã** (média de 10, 15 pregões, corte de 5%, k = 11): +1,2 ponto sobre a v3 (o acaso dá +0,7), nota 0,66,
  valor-p cru 0,21, descontado 0,998. Nas séries sorteadas, a maior nota tem mediana perto de 3, e só uma das 500
  fica abaixo da real. A campeã da sorte é, em regra, maior que a nossa.
- **Nenhuma das 630** tem valor-p cru abaixo de 5% (o menor é 0,092); em 17% das séries também não há nenhuma. A
  diferença é positiva em 189 das 630; a acurácia passa da acurácia da v3 em 50.
- **O exemplo do usuário** (média de 90, 15 pregões, k = 5): −0,2 (valor-p 0,66) e −0,5 (0,86). Em 45 pregões, 2,5% e
  k = 5, as nove médias dão de −1,1 a +0,4 (o +1,7 dos cinco papéis com as nove juntas não se repetiu).
- A v3 nesses dias, com peso igual por divisão: em 45 pregões e 2,5%, excesso de +2,8 a +10,8, com valores-p de 0,076
  a 0,20 (nenhum abaixo de 5% nas 90; esta leitura não é a do achado W, que junta os dias e a média das janelas).

**A previsão do assistente** errou a nota da campeã (0,66, contra 2 a 3,5), que ficou abaixo até do esperado pela
sorte. Acertou os valores-p descontados, a diferença da campeã (+1,2), o exemplo do usuário e os k = 5 a menos de 2
pontos da v3 (todos).


**Diário dos modelos (01/12/2026):** a pedido do usuário, os outros modelos seguem um por vez no mesmo formato, e o
registro de cada um fica em `planning/DIARIO_MODELOS_NA_CAUDA.md`. A queda isolada ou ampla não entra agora.


### 🔴 Achado W — a proteção por episódio é, em grande parte, mecânica (12/10/2026) — LEIA ANTES DE USAR QUALQUER NÚMERO DE PROTEÇÃO

**Como apareceu.** Ao abrir a pesquisa da contramão (o decil alto indica saída ou venda?), a mesma
medida da proteção, espelhada, devolveu 77% de episódios com queda no decil 9 — enquanto, contando
dias, o decil 9 fica na taxa-base. Duas pontas opostas com resultado forte na medida por episódio e
nulo na medida por dia pediram um controle.

**O controle.** Os retornos diários reais da VALE3 foram embaralhados (mesma distribuição, mesma
deriva, nenhuma dependência entre dias) e viraram séries de preços artificiais, em que a média móvel
não pode prever nada por construção. Frequência de retorno seguinte positivo, janelas 10, 26, 57 e
90, cinco divisões, média de 30 séries:

| decil | horizonte | medida | VALE3 real | preços sem memória | taxa-base |
|---|---|---|---|---|---|
| 0 | 3 | **média do episódio** (a "proteção") | 84,7% | **75,3%** | 52,0% |
| 0 | 20 | média do episódio | 82,7% | **77,5%** | 53,8% |
| 0 | 45 | média do episódio | 82,5% | **79,3%** | 55,0% |
| 0 | 3 | todos os dias | 54,7% | 51,9% | 52,0% |
| 0 | 20 | todos os dias | 56,8% | 55,3% | 53,8% |
| 0 | 20 | só o primeiro dia do episódio | 60,5% | 53,4% | 53,8% |
| 9 | 3 | média do episódio | 27,4% | **32,1%** | 52,0% |
| 9 | 20 | média do episódio | 36,8% | **36,9%** | 53,8% |

**O mecanismo.** O tamanho do episódio é decidido pelo que acontece depois. Uma queda que reverte
logo encerra o episódio e vira um episódio curto e positivo; uma queda que continua estica o MESMO
episódio, que conta uma vez só. Dar o mesmo peso a cada episódio multiplica os casos que
reverteram. No decil alto acontece o espelho: os picos que devolvem viram muitos episódios curtos e
negativos. Nenhum dia usa informação do futuro para ser incluído — o viés está no peso, não no corte.

**O que isso muda:**

- **A barra estava errada.** A proteção por episódio vinha sendo comparada com a taxa-base por dia
  (52% a 55%). A comparação correta é com o que a mesma medida devolve em preços sem memória: cerca
  de 75% a 79% na VALE3. O que sobra de real no decil 0 é da ordem de **3 a 9 pontos**, não de 30.
- **O teste de rotação não protegia contra isso.** Rotacionar os retornos desfaz justamente o
  vínculo mecânico entre o episódio e o seu desfecho, então o nulo dele ficava perto da taxa-base.
  Os valores-p dos achados Q, S e U (0,0120, 0,0020, 0,0220) mediram principalmente o efeito
  mecânico. O nulo correto é o de preços com retornos embaralhados.
- **Os números publicados na tela** (limite inferior contra taxa-base) carregam essa comparação.
- **O que continua de pé:** contando dias, o decil 0 da VALE3 fica 2 a 3 pontos acima da taxa-base
  nos horizontes de 3 e 20 pregões (contra menos de 1 ponto nas séries sem memória), e o primeiro
  dia do episódio em 20 pregões dá 60,5% contra 53,4%. É coerente com o achado L (gradiente no
  retorno médio) e com a frase central: efeito pequeno na direção. Mas ainda **sem teste** no nulo
  correto.

**Contramão (a pergunta que originou isto):** medido por dia ou pelo primeiro dia, o decil 9 da
VALE3 fica na taxa-base — não há sinal de queda. O retorno médio seguinte do decil 9 é perto de
zero nos horizontes curtos (0,01% em 3 pregões contra 0,21% de um dia qualquer), o que sugere
"deixa de render", não "cai". O decil 8 é o melhor da metade de cima. Nada disso foi testado ainda.

**Limites deste registro:** 30 séries embaralhadas, quatro janelas, três horizontes, um papel. O
tamanho do efeito mecânico (75% contra taxa-base de 52%) não deixa dúvida sobre a existência dele;
o tamanho exato do que sobra de real precisa da varredura refeita com o nulo correto.

#### Passo 1 feito (12/10/2026): os 61 papéis do ranking contra o placebo

Cada papel (período `max`, divisões aprovadas pela peneira) comparado com 100 séries de preços sem
memória, em dois placebos: retornos embaralhados, e o mais rigoroso, que mantém o tamanho do
movimento de cada dia (os períodos agitados ficam onde estavam) e sorteia só a direção. Nove janelas
fixadas antes (5 a 200), cinco horizontes. Resultados em `src/output/placebo_ranking.csv`.

Decil 0, **placebo rigoroso**, mediana entre os 61 papéis. Por acaso, esperam-se 3 papéis com
valor-p abaixo de 5%.

| horizonte | proteção por episódio: real / placebo | papéis significativos | efeito por dia: real / placebo | papéis significativos |
|---|---|---|---|---|
| 3 | 78,9% / 76,1% | 5 | +1,1 / 0,0 pontos | 3 |
| 5 | 78,6% / 76,4% | 5 | +1,2 / 0,0 | 2 |
| 10 | 77,9% / 76,6% | 1 | +1,1 / +0,1 | 4 |
| 20 | 79,2% / 77,2% | 3 | +2,6 / +0,3 | 4 |
| 45 | 82,9% / 78,3% | 4 | +3,9 / +0,4 | **9** |

- **Papel a papel, a proteção por episódio não se distingue do efeito mecânico**: o número de papéis
  significativos fica no nível do acaso em todos os horizontes. Com o placebo de retornos
  embaralhados, menos rigoroso, seriam de 9 a 12 — a diferença entre os dois placebos mostra que
  parte do que parecia sinal vinha dos períodos de agitação.
- **A direção é consistente, mas pequena**: de 56% a 69% dos papéis ficam acima do próprio placebo
  (50% seria acaso), com 2 a 5 pontos de diferença na mediana.
- **Só o efeito por dia em 45 pregões passa do acaso** (9 papéis em 61): TAEE11, EGIE3, PRIO3,
  ITUB4, BBDC3, DIRR3, ISAE4, ITSA4 e BOVA11. Em 20 pregões: MBRF3, PRIO3, EGIE3 e ITSA4. EGIE3,
  PRIO3 e ITSA4 aparecem nos dois. Os papéis não são independentes entre si, então nem os 9 valem
  como 9 confirmações.
- **O primeiro dia do episódio não mostra nada** em horizonte nenhum.
- **Papéis de referência, em 20 e 45 pregões**: VALE3, GGBR4, LREN3 e EMBJ3 não se distinguem do
  placebo em nenhuma das medidas. A GGBR4, origem dos achados N a R, fica **abaixo** do placebo na
  proteção por episódio (73,6% contra 80,9% em 20 pregões).
- **Decil 9 (contramão)**: nada acima do acaso em nenhuma medida. Por dia, o decil 9 fica
  ligeiramente acima do placebo nos prazos curtos — continuação, não devolução.

**Conclusão do passo 1.** A linha da proteção, como medida e publicada, descreve principalmente o
efeito mecânico da contagem por episódio. O que sobra é um efeito pequeno por dia (1 a 4 pontos
acima da taxa-base), consistente na direção e só acima do acaso no horizonte de 45 pregões, em
poucos papéis. É coerente com o resultado central antigo: a média móvel sozinha não cria vantagem
relevante.

#### Passo 2 feito (12/10/2026): a profundidade do corte, medida por dia, com os papéis juntos

**Por que foi feito.** O usuário observou que, se tudo fosse placebo, os métodos dariam resultados
indiferentes — e alguns vão melhor que outros. A conferência na VALE3 mostrou duas coisas: cada
método tem o **seu próprio nível de placebo** (de 71% a 83% de proteção por episódio, conforme a
duração dos episódios que ele forma; o percentil de 30% tem sobra zero), e, descontado o placebo,
aparece uma escada na medida por dia: quanto mais fundo o corte, maior o efeito.

**Desenho fixado antes de rodar.** 59 papéis (sem BOVA11 e SMAL11), período `max`; distância
dividida pelo desvio-padrão móvel do próprio papel; percentil do próprio papel, só do treino;
medida = dias acionados com retorno seguinte positivo menos a taxa-base do próprio papel, média de
nove janelas; junção com peso igual por papel. Placebo conjunto: **uma moeda por data**, a mesma
para todos os papéis, para manter o movimento conjunto do mercado (200 simulações). Família
principal: percentis de 2,5%, 5% e 10% nos horizontes de 20 e 45 pregões. O de 30% é o controle.

Excesso por dia sobre a taxa-base, em pontos (entre parênteses, o valor-p contra o placebo conjunto):

| corte | 3 pregões | 5 | 10 | **20** | **45** |
|---|---|---|---|---|---|
| percentil 2,5% | +2,1 (0,23) | +2,3 (0,24) | +2,0 (0,37) | **+4,2 (0,15)** | **+7,3 (0,035)** |
| percentil 5% | +1,2 (0,27) | +1,2 (0,32) | +1,2 (0,39) | **+3,1 (0,13)** | **+5,2 (0,065)** |
| percentil 10% | +0,8 (0,19) | +0,8 (0,27) | +0,9 (0,32) | **+2,2 (0,11)** | **+3,8 (0,070)** |
| percentil 30% (controle) | −0,2 (0,63) | −0,4 (0,73) | −0,4 (0,71) | +0,5 (0,39) | +1,6 (0,18) |

- **A escada aparece em todos os horizontes**, e o controle de 30% fica em zero nos prazos curtos,
  como previsto. O efeito cresce com o horizonte. De 36 a 45 dos 59 papéis têm excesso positivo no
  corte de 2,5%.
- **Mas o placebo conjunto é largo**: só por acaso, o excesso chega a 5,4 pontos em 20 pregões e a
  6,8 em 45 no corte de 2,5%. Os dias extremos caem nas mesmas datas para quase todos os papéis
  (as quedas são do mercado inteiro), então 59 papéis valem muito menos que 59 amostras.
- **Só um dos seis testes principais passa de 5%** (2,5% em 45 pregões), e não resiste à correção
  por seis testes. A média da família principal dá +4,3 pontos contra limite de 4,6 (valor-p 0,07).
  A diferença entre os cortes de 2,5% e 30% (a escada) dá valor-p 0,035 em 45 pregões e 0,12 em 20.
- A versão ponderada pelos dias acionados dá números menores e a mesma leitura.

**Veredito.** O padrão é o que um efeito real concentrado nos dias mais extremos produziria:
ordenado, na direção certa, maior nos prazos longos, com o controle em zero. Mas **não se separa do
acaso com segurança**, e os dados disponíveis provavelmente não permitem separar: são poucos
episódios de queda do mercado inteiro em vinte e seis anos. Fica como **indício**, não como achado.

#### Passo 3 feito (12/10/2026): a v3 da tela — "Faixa extrema"

Decisão do usuário: *"Temos uma v3. Não é um achado sólido, mas um indício muito interessante."*
Uma página nova mostra quem fechou abaixo do percentil de 2,5% e quem está abaixo do de 5%; a
página de gatilhos (v2) **continua no ar**, porque conta a evolução da pesquisa.

- **Laboratório:** módulo novo `faixa_extrema.py` (9 testes; suíte em 131). `mede_faixa_extrema`
  conta dias, com corte só do treino, média de nove janelas; `cortes_faixa_extrema` dá os limiares
  sobre a história completa. Exporta `estudo/faixa_extrema_cortes.csv` e
  `faixa_extrema_medidas.csv` para o repositório irmão, com proveniência própria.
- **Publicação:** `gerar_extremos.py` e `extremos.html`, quarta aba do site. A linha de cada papel
  traz em quantas das nove janelas ele está abaixo do corte, a frequência por dia e o limite
  inferior em 20 e 45 pregões, a taxa-base e o período medido. Testes de lá: 82 → 97.
- **O limite inferior por papel usa o número de episódios como tamanho de amostra** (dias seguidos
  não são independentes). Com menos de dez episódios extremos por papel, ele fica em torno de 20% a
  30% — abaixo da taxa-base — em quase todas as linhas. É o retrato correto de que papel a papel o
  efeito não é detectável, e a página diz isso no quadro "Um indício, não um achado".
- **A tela de gatilhos ganhou um aviso no topo** explicando que a medida dela não passou no
  controle. Na página de método, a v3 entrou como vigente e a v2 passou a "mantida", com nota e
  receita de retorno.
- No primeiro dia gerado (pregão de 09/10/2026) nenhum papel estava na faixa extrema — o caso comum.

**Ajustes da v3 em 13/10/2026, a pedido do usuário** (todos do lado da publicação):

- A lista de papéis passou a ser `lista_tickers_liquidos.xlsx` (100 papéis, coluna `ticker`), a
  mesma daqui; `rank_protecao.carrega_tickers` aceita a coluna nova. A faixa extrema foi reexportada
  para a lista nova: 98 papéis com corte, 82 com medida. A tela de gatilhos (v2) continua com os 61.
- A tabela da v3 segue o desenho da v2: papel, médias móveis no extremo (de nove), horizonte (45
  pregões; 20 na falta do de 45), **frequência**, taxa-base e período medido. O limite inferior saiu
  da tela — com cerca de dez episódios por papel ele ficava em 20% a 30% e foi lido como placebo.
- **Só aparece o papel cuja frequência supera a própria taxa-base.** Os demais ficam no arquivo do
  dia, e a página diz quantos ficaram de fora. Ressalva registrada: com tão poucos episódios, ficar
  um pouco acima ou abaixo da taxa-base é em boa parte sorte; o filtro limpa a tela, não comprova.
- **Planilha de estudo na v2 e na v3**, como na v1: um arquivo do Excel por papel exibido, com a
  série linha a linha e o arranjo de treino e teste de cada divisão da validação encadeada, mais o
  resumo por divisão com as duas contas (por dia e por episódio). Testes de lá: 97 → 115.

**Ajuste de 19/10/2026:** a coluna das médias passou a mostrar EM QUAIS janelas o papel está no
extremo, no formato da v2 ("10–30 (3)"), e só no corte da tabela em que ele aparece — o texto
"1 de 9 · 2 abaixo de 5%" misturava os dois cortes. A frequência e a taxa-base da linha passaram
a ser as DESSAS janelas (média simples entre elas), e não a média das nove; o laboratório exporta
agora também `faixa_extrema_por_janela.csv`. Cada linha vem de menos episódios — a incerteza por
papel, que já era grande, aumenta.

**Pendente:** a pesquisa da contramão (sinal de saída) — os mesmos decis não servem; se continuar,
precisa de outra variável, já medida contra o placebo desde o início.
Arquivos: `src/output/conjunto_observado.csv`, `conjunto_placebo.csv`, `conjunto_por_papel.csv`.

### 🔬 FASE DE EXPLORAÇÃO NA VALE3 (12/10/2026 em diante) — seis ideias testadas, nenhuma adotada

Depois de um mês de uso real da tela, o usuário abriu uma fase de exploração com **um papel só**
(VALE3, período `max`, 6.717 pregões), para testar ideias com custo baixo. Os roteiros ficaram fora
do pacote, como rascunho; os resultados vão para `src/output/`. **Um papel serve para explorar, não
para concluir** — o que sobreviver precisa replicar antes de virar achado.

| ideia | o que se mediu | veredito |
|---|---|---|
| **Moda e mediana da distância, contra os decis** | Onde caem a moda, a mediana e a média da distância padronizada | **Sem caminho novo.** Nas janelas de 10 a 90 as três coincidem e a distribuição tem um pico só; a mediana é, por definição, a fronteira entre os decis 4 e 5. Só a janela de 200 tem topo achatado (moda em −0,11, mediana em +0,42) |
| **Regime da média de 200** (o gatilho curto protege diferente acima e abaixo dela?) | Proteção por episódio em cada regime, com a taxa-base medida dentro do regime; rotação circular só da série de regime | **Abandonada pelo usuário.** Na VALE3, em 20 pregões, 85% abaixo contra 68% acima (valor-p 0,037, mas o horizonte foi escolhido nos mesmos dados). Réplica com a hipótese travada: GGBR4 +13,3 pontos (valor-p 0,147), LREN3 +6,9 (0,349). Mesma direção nos três, nenhuma réplica significativa; o teste tem pouca força com cerca de 20 episódios por regime |
| **Outras formas de cortar a distância** (profundidade do percentil, curva monótona, árvore rasa, mistura de gaussianas, k-means) | Todas ajustadas só no treino de cada divisão, medidas pela proteção por episódio, 99 janelas × 5 horizontes | **O decil fica.** Ver abaixo |

**A comparação das regras de corte** (mediana entre todas as combinações):

| regra | dias acionados | episódios | proteção | limite inferior | combinações aprovadas | instabilidade do corte entre divisões |
|---|---|---|---|---|---|---|
| percentil 2,5% | 5,9% | 21 | 87,1% | 65,3% | 24% | 0,33 |
| percentil 5% | 8,7% | 31 | 88,6% | 70,8% | 52% | 0,27 |
| **percentil 10% (o decil 0)** | 14,0% | 37 | **89,5%** | **74,3%** | 65% | 0,25 |
| percentil 15% | 20,3% | 45 | 87,5% | 72,2% | 71% | 0,24 |
| percentil 20% | 26,9% | 45 | 85,9% | 71,8% | 69% | 0,24 |
| percentil 30% | 39,5% | 46 | 85,5% | 69,2% | 69% | 0,25 |
| curva monótona (5 pontos acima da taxa-base) | 6,2% | 19 | 87,2% | 63,6% | 21% | 0,70 |
| árvore rasa | 33,6% | 41 | 84,8% | 69,6% | 65% | 0,68 |
| mistura de três gaussianas | 36,8% | 47 | 85,0% | 71,5% | 70% | — |

O que a tabela diz:

- **O decil 0 já estava no melhor ponto**: maior proteção e maior limite inferior. Entre 10% e 15% há
  uma troca pequena (um pouco menos de proteção por mais episódios e mais aprovações).
- **Os episódios param de crescer depois de 15%.** Cortes mais largos acionam mais dias, mas os
  dias novos se fundem aos episódios que já existiam.
- **As três regras "inteligentes" não ganham de um percentil fixo.** A curva monótona escolhe cortes
  fundos e instáveis (o corte varia quase três vezes mais entre as divisões); a árvore e a mistura
  equivalem a um percentil de 20% a 35%.
- **O k-means** foi medido só na forma: com dez grupos, o mais baixo fica com 1% a 2% dos dias —
  poucos episódios e corte dependente dos dias mais extremos.
- **A proteção quase não muda entre 2,5% e 30% dos dias.** O efeito não mora numa cauda fina; é um
  efeito largo de "estar abaixo da média", coerente com a frase central da linha.

Os dias acionados pelo percentil de 10% somam 14% do teste, e não 10%, porque o corte vem do treino
e o teste de cada divisão teve mais dias extremos que o passado dela.

**Normalização e linha de referência** (mesmo protocolo, percentil de 10%, mediana entre 99 janelas × 5 horizontes):

| variante | episódios | proteção | limite inferior | combinações aprovadas | aprovadas em 20 pregões | dias em comum com a atual |
|---|---|---|---|---|---|---|
| distância ÷ desvio-padrão móvel (a atual) | 37 | 89,5% | 74,3% | 65% | 33% | — |
| min-max móvel de 252 pregões | 36 | 80,0% | 62,5% | 63% | 25% | 48,5% |
| distância crua, sem normalizar | 40 | 88,9% | 75,0% | 72% | 49% | 78,3% |
| média móvel exponencial no lugar da simples | 42 | 90,5% | 75,3% | 72% | 60% | 95,3% |

- **Min-max: rejeitado.** Perde quase dez pontos de proteção e aciona dias diferentes (menos da
  metade em comum): vira "posição dentro da faixa do último ano", que é outro sinal. O min-max da
  história inteira nem foi testado: usaria o futuro e, por ser transformação crescente, daria os
  mesmos decis da distância crua.
- **ARIMA como linha de referência: não se sustenta.** Ajustado ao preço da VALE3, o ARIMA(0,1,1)
  devolve theta entre +0,01 e +0,06 em todos os treinos: a previsão dele é praticamente o fechamento
  de ontem (janela equivalente menor que um pregão). A "distância até o ARIMA" vira o retorno de um
  dia, e não um afastamento acumulado. A forma estrutural dele é a **média exponencial**, que foi
  testada com as nossas janelas.
- **Média exponencial: não replicou, a simples fica.** Na VALE3 parecia ligeiramente melhor (60%
  de combinações aprovadas em 20 pregões contra 33%), mas a réplica com tudo travado desfez a
  impressão. Diferença do limite inferior em 20 pregões (exponencial − simples), com teste de
  rotação da série de retornos: **GGBR4 −5,8 pontos** (a exponencial gera menos episódios e piora
  em todos os horizontes), **LREN3 +6,2** (valor-p 0,117) e a própria **VALE3 +1,2** (valor-p
  0,390). O ganho de aprovações na VALE3 vinha de algumas combinações cruzarem o piso de 30
  episódios, não de proteção maior.
- **Distância crua: empata com a normalizada dentro de um papel.** A divisão pelo desvio-padrão se
  justifica para comparar papéis entre si; na VALE3 sozinha ela não acrescenta proteção.

**Percentil de 15%: registrado e não perseguido** (decisão do usuário, 12/10/2026). Nos horizontes
de 20 e 45 pregões ele aprova um pouco mais combinações (42% contra 33% em 20 pregões), mas é
diferença pequena, de um papel só, e adotá-la seria ajustar o corte aos mesmos dados.

**Saldo da rodada:** nenhuma das seis ideias supera o que está em produção — média simples,
distância dividida pelo desvio-padrão móvel, decil 0. Duas delas (regime da média de 200 e média
exponencial) pareceram promissoras na VALE3 e **não replicaram** em GGBR4 e LREN3 com a hipótese
travada; é a mesma lição dos achados S e T, de que um resultado nascido e medido no mesmo papel
costuma ser o caso mais favorável.

**Dúvida didática respondida, sem teste:** trocar a função de ativação só se aplica ao experimento
da rede neural (`mlp_compare.py`, que usa a unidade linear retificada). A linha da proteção não tem
função de ativação nenhuma, e naquele experimento o problema era ausência de sinal, não a forma da
não linearidade.

### 📌 PRÉ-REGISTRO — somar os casos por setor (04/11/2026)

**Escrito ANTES de rodar. Nenhum resultado deste teste foi observado.**

**Mudança de regra, aprovada pelo usuário.** O setor entra como **forma de agrupar** papéis, e não
como seleção fundamentalista. A declaração de que dados fundamentalistas estão fora de escopo
continua valendo para todo o resto. E o protocolo da fase de exploração ("só a VALE3") ganha uma
exceção: um teste por setor precisa, por natureza, de vários papéis. Todos usam o período máximo,
em roteiro de rascunho, sem tocar no pacote nem na tela.

**Motivo (do usuário).** A distância normalizada da v3 venceu o problema de poucos casos, mas pôs
no mesmo bolo papéis de volatilidade baixa por **qualidade** e papéis de volatilidade baixa por
**falta de atratividade** (o exemplo dele: um setor resiliente e outro preso num ciclo, como a
celulose). Somar os casos dentro do setor aumenta o número de casos sem misturar mineradora com
elétrica. A pergunta-chave: **na v3, só os cortes de 2,5% e 5% se separaram do acaso; por setor,
o decil 0 da v2 (corte de 10%) passa a bater o placebo em algum setor?**

**Classificação.** O setor (e não o subsetor, que é mais fino e deixaria menos papéis por grupo) de
`minhas_notas/all_ticker_financial_indicators.xlsx`, completado para 22 papéis com
`scripts legados/fundamental.py` (o site Fundamentus, sem editar o legado). ROXO34 (Nubank) e
XPBR31 (XP Inc.) entram como bancos, por decisão do usuário. A tabela fica em
`src/output/setores.csv`. **A classificação é a de hoje**: um papel que mudou de setor ao longo
dos anos fica com o rótulo atual (efeito provavelmente pequeno, aceito).

**Quem entra.** Setores com **três papéis medidos ou mais**, depois da peneira de qualidade por
divisão. "Diversos" fica de fora, porque é uma sobra de classificação e não um setor. Os fundos de
índice (BOVA11, SMAL11, IBOV11) ficam de fora porque não têm setor. Antes da peneira são 15 setores e
74 papéis. "Madeira e Papel", o setor da celulose, tem só dois papéis e **não entra**. Regra do
usuário: **se os setores maiores não derem resultado contra o placebo, os menores não serão
testados.**

**Medida (a mesma do passo 2 do achado W).**
- **Por papel:** a distância até a média simples, dividida pelo desvio-padrão móvel de 252 pregões
  do próprio papel. O corte é o percentil do próprio papel, calculado só no treino de cada divisão
  aprovada, com embargo igual ao horizonte.
- **Excesso por papel:** a fração dos **dias** na faixa com retorno seguinte positivo, menos a
  taxa-base do papel, em média sobre as nove janelas fixas.
- **Por setor:** a média dos excessos com **peso igual por papel**.
- **Cortes:** 2,5%, 5% e 10% (o decil 0 da v2). **Horizontes:** 20 e 45 pregões.

**Placebo.** Mil simulações. Em cada data, **uma moeda para todos os papéis** decide o sinal do
desvio do retorno do dia em relação à média do papel. Isso mantém o movimento conjunto, inclusive
dentro de cada setor, e desfaz só a memória de direção.

**Testes, fixados agora.**
1. **Principal: os setores diferem entre si?** Para cada um dos seis pares de corte e horizonte, a
   estatística é o desvio-padrão, entre setores, do excesso do setor. O valor-p é a fração das
   simulações em que essa estatística é igual ou maior que a observada. São seis testes, lidos
   juntos.
2. **Secundário: cada setor bate o placebo?** Para cada setor, corte e horizonte, o valor-p é a
   fração das simulações com excesso do setor igual ou maior que o observado. A correção é a de
   Benjamini e Hochberg sobre **todos** os testes secundários juntos, a 5%.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado.**
- **Teste principal: não significativo.** O teste de 22/08/2026 (siderurgia contra bancos, sete
  papéis, sem placebo) já encontrou diferença maior dentro dos setores do que entre eles.
- **Teste secundário: nenhum setor passa a correção no corte de 10%.** No corte de 2,5%, até dois
  setores podem ter valor-p bruto abaixo de 5%, mas não sobrevivem à correção.

**Critério de decisão, fixado agora.**

| resultado | conclusão |
|---|---|
| principal significativo e algum setor passa a correção | o setor carrega informação: desenhar a v4 por setor |
| principal significativo, nenhum setor passa a correção | os setores diferem, mas nenhum se sustenta sozinho: indício, sem mudança de tela |
| principal não significativo | o rótulo setorial não separa os papéis: a v3 continua como está, e os setores menores não são testados |

### 📊 RESULTADO — somar os casos por setor (04/11/2026)

**Rodado depois do registro acima.** Foram **814 das 1.000 simulações**: a execução foi interrompida
por falta de memória no computador e é retomável (`src/output/setor_placebo.csv`). Os valores-p
abaixo ficam longe das fronteiras, e as 186 simulações restantes não os moveriam o bastante para
mudar o veredito. Entraram **11 setores e 56 papéis** depois da peneira: Energia Elétrica (10),
Intermediários Financeiros (8), Petróleo (6), Construção Civil (6), Comércio (4), Siderurgia (4) e
cinco setores com três papéis cada.

**Teste principal: os setores NÃO diferem entre si mais do que o acaso.** Nos seis pares de corte e
horizonte, o desvio-padrão do excesso entre setores fica **abaixo ou perto da média do placebo**,
com valores-p de 0,35 a 0,83. A dispersão que aparece na tabela é a que setores de três a dez
papéis teriam em séries sem memória nenhuma.

**Teste secundário: nenhum dos 66 testes sobrevive à correção** (o menor valor-p corrigido é 0,18).
Os menores valores-p brutos estão todos nos **dois maiores setores**:

| setor | corte / horizonte | excesso | valor-p bruto |
|---|---|---|---|
| Energia Elétrica (10) | 10% / 45 | +8,5 pontos | 0,007 |
| Intermediários Financeiros (8) | 2,5% / 45 | +15,6 | 0,012 |
| Energia Elétrica (10) | 5% / 45 | +10,2 | 0,012 |
| Intermediários Financeiros (8) | 5% / 45 | +12,5 | 0,014 |
| Energia Elétrica (10) | 10% / 20 | +5,8 | 0,016 |
| Intermediários Financeiros (8) | 10% / 45 | +9,7 | 0,016 |

**Veredito pelo critério fixado: principal não significativo.** O rótulo setorial não separa os
papéis; a v3 continua como está, e os setores menores não serão testados. **A previsão do
assistente acertou nos dois testes.**

**O que fica registrado como hipótese, e NÃO como achado.** Elétricas e bancos aparecem no topo, e o
corte de 10% (o decil 0 da v2) aparece entre eles. Duas leituras concorrem:
- **potência estatística:** são os únicos setores com papéis suficientes para um valor-p baixo
  aparecer, e foram os primeiros colocados entre 66 testes;
- **efeito de setores regulados ou defensivos.**

Separar as duas exige dados que **não participaram desta escolha**, ou seja, os pregões que ainda
vão acontecer. Refazer o teste nos mesmos dados com a hipótese "elétricas e bancos" seria
escolher o vencedor e medir o vencedor no mesmo lugar, que é o erro dos achados S e T.

### 🔒 HIPÓTESE TRAVADA E A v4 DA TELA (04/11/2026)

**Hipótese, travada antes de qualquer pregão futuro:** nos 18 papéis abaixo, estar no **decil 0**
(percentil de 10% da distância normalizada, corte do próprio papel) vem seguido de retorno positivo
em **45 pregões** com frequência acima da taxa-base do próprio papel.

- **Energia Elétrica (10):** AXIA3, CMIG4, CPFE3, CPLE3, EGIE3, ENEV3, ENGI11, EQTL3, ISAE4, TAEE11.
- **Intermediários Financeiros (8):** BBAS3, BBDC3, BBDC4, BPAC11, BRSR6, ITSA4, ITUB4, SANB11.

A lista é exatamente a dos papéis medidos no teste por setor, e **não muda**. A confirmação vem
dos pregões a partir de 05/11/2026, que não participaram da escolha. O usuário vai trazer os dados
empíricos do acompanhamento. **Dias de queda geral contam como um caso só**: em 04/11/2026, o
primeiro dia da página, os 18 papéis estavam no decil 0 ao mesmo tempo, e 81 papéis da v3 estavam
na faixa extrema. Isso é um episódio de mercado, não dezoito.

**A v4 da tela** (`setores.html`, pedido do usuário) publica, dia a dia, quem desses 18 está no
decil 0. O desenho da tabela é o da v3, com a frequência e a taxa-base **do próprio papel** nas
janelas de hoje, uma seção por setor e só os destaques acima da própria taxa-base. A v3 continua
em produção; a v4 fica registrada como "em observação". Aqui, `robusta_ml.setores_v4` exporta o
que a tela lê (`config.SETORES_V4`, `SETORES_PERCENTIL = 0.10`, `SETORES_HORIZONTE = 45`); são 135
testes. Lá, `gerar_setores.py` reaproveita as funções da v3; são 104 testes.

### 👀 FASE DE OBSERVAÇÃO (desde 05/11/2026)

A v4 foi publicada no commit `8436132` do repositório de publicação. O usuário testou os commits e
passou a **acompanhar a eficácia e a usabilidade** das previsões das telas; ele vai trazer as
informações novas. Enquanto isso, **nenhuma ideia nova entra** e nada muda no modelo: o que vale
agora é o que acontece nos pregões futuros.

**Como os dados de eficácia serão lidos (fixado antes de chegarem):**
- **A unidade é o episódio de mercado, não o papel.** Dias seguidos no decil 0 formam um episódio
  só. Dias em que muitos papéis entram juntos (como 04/11/2026, com os 18 da v4 e 81 da v3) também
  contam como **um caso**, porque caem e se recuperam juntos.
- **A pergunta da v4 é a da hipótese travada:** em 45 pregões, o retorno foi positivo com mais
  frequência que a taxa-base de cada papel? Para a v3, a mesma pergunta nos cortes de 2,5% e 5%.
- **O primeiro veredito precisa de tempo.** Um episódio só tem resultado 45 pregões depois. O de
  04/11/2026 fecha por volta de 12/01/2027, e poucos episódios não decidem nada. O que chegar antes
  disso é **leitura de usabilidade**, não de eficácia.
- **O acaso continua sendo a régua.** Um resultado bom em poucos episódios é comparado com o que o
  placebo de preços sem memória daria no mesmo número de casos, antes de virar conclusão.

**Usabilidade** (como a tela se lê no uso real: colunas, ordem, o que falta ou sobra) entra como
**nota na versão** em `versoes.py`, do lado de lá, e não como versão nova. Uma versão nova só nasce
se a pergunta mudar.

**Revisão de 24 e 25/11/2026 (pedido do usuário, só no laboratório e em rascunho).** Três testes,
cada um com pré-registro e resultado mais abaixo:
- **Árvore de decisão contra a v3** (70 papéis padronizados): não melhora; a perda vem do próprio
  método, que decora o treino, e o placebo a reproduz.
- **Placebo da v1 exata:** valor-p 0,19 (0,58 descontada a escolha da média de 90). A divisão única
  de 2021 em diante é curta demais.
- **A v1 na forma da v3** (dias, frequência de não perder, decis; BOVA11 e Ibovespa separados): o
  decil 0 não passa a correção; o único decil que passa é o **9 do Ibovespa** (−20,8 pontos, valor-p
  corrigido 0,020), um indício de "ganhar menos", não de queda.
- **Consequência na publicação (25/11/2026):** a página da v1 avisa que mede uma divisão só e não
  passa contra o placebo, e pinta o decil 9 como alerta de "ganhar menos" (commit `b464af9` de lá).
  O modelo da v1 não mudou: mudar a v1 para várias divisões seria hipótese nova, à espera de decisão
  do usuário.

**Pendência de versionamento (05/11/2026), resolvida em 11/11/2026** com o commit do laboratório
que leva este plano. Antes dele, o laboratório ainda não tinha commitado o trabalho de
04/11/2026: `setores_v4.py`, o teste, a configuração da v4, o pré-registro e o resultado do teste
por setor neste plano, e o glossário. Por isso a proveniência da v4 lá registra o commit `db50c2d`
**com alterações não commitadas**. Para a origem ficar limpa, basta reexportar com
`robusta_ml.setores_v4` depois deste commit. A reexportação também atualiza os cortes com os pregões
novos, por isso fica a critério do usuário.

### 📌 PRÉ-REGISTRO — a distância do papel contra o índice (11/11/2026), candidata à v5

**Escrito ANTES de rodar. Nenhum resultado deste teste foi observado.** É só investigação no
laboratório, em roteiro de rascunho: não toca o pacote nem as telas, e por isso não interfere na
fase de observação (concordância do usuário em 11/11/2026).

**A ideia (do usuário).** Todas as versões até agora medem o papel contra **a própria média**. Esta
mede o papel **contra o mercado**: o decil 0 passa a querer dizer "o papel ficou para trás do
índice", e não "o papel caiu". O ganho esperado é o que limita a v3 e a v4. Quedas de mercado põem
dezenas de papéis no extremo no mesmo dia e contam como um caso só; uma queda própria do papel
acontece em datas diferentes para cada um, e isso dá mais casos independentes.

**Papéis.** Um por segmento, com história longa: PETR4, VALE3, LREN3, BBDC4 e SUZB3. Se aparecer
alguma coisa, ou se faltarem casos, o passo seguinte é planejado depois. Cuidados com os dados:
- **O índice é o Ibovespa (`^BVSP`)**, que o BOVA11 replica e que tem história desde 1993; o BOVA11
  começa só em 2008.
- **Cada série começa no primeiro dia com volume de negócio.** O BBDC4 tem volume zero até
  28/05/2009 e o preço cai à metade quando os negócios aparecem: o trecho anterior é dado parado.
- **SUZB3 só tem dados limpos desde 2017** (fusão com a Fibria) e entra com duas divisões.
- **O pregão de 26/10/2026 é real**: o próprio Ibovespa caiu 14% naquele dia.

**As três medidas, com a mesma peneira, as mesmas divisões e a mesma contagem por dia.**
1. **Razão (a principal):** a série "preço do papel ÷ Ibovespa", com a fórmula da v3: a distância
   até a média dividida pelo desvio-padrão móvel de 252 pregões.
2. **Subtração (a forma do usuário):** o escore do papel menos o escore do Ibovespa, cada um com a
   fórmula da v3.
3. **Controle:** o escore do papel contra a própria média, que é a medida da v3. Serve para saber
   se medir contra o índice **acrescenta** alguma coisa.

Para cada medida: as nove janelas (5 a 200) e os dez decis, com os cortes só do treino de cada
divisão.

**Desfecho, como o usuário definiu:** não perder, ou seja, fechamento daqui a h pregões **maior ou
igual** ao de hoje. Excesso = frequência nos dias do decil menos a taxa-base do papel no mesmo
teste. Os horizontes de 20 e 45 pregões são os principais. Como leitura secundária, o mesmo com o
desfecho **relativo**: o papel rendeu pelo menos o mesmo que o índice no período.

**Junção e placebo.** A média entre as nove janelas, depois entre os cinco papéis com peso igual.
São mil simulações, com uma moeda por data valendo **para os cinco papéis e para o Ibovespa ao
mesmo tempo**. Se o índice fosse sorteado separado, o placebo quebraria a ligação entre papel e
mercado e a comparação ficaria fácil demais.

**Testes, fixados agora.**
- **Principais:** o excesso do decil 0 da razão, em 20 e em 45 pregões, contra o placebo (dois
  testes).
- **Secundários, lidos sem conclusão:**
  - o decil 0 da subtração e do controle;
  - a escada entre os decis;
  - janelas curtas (5 a 30) contra longas (130 e 200);
  - o desfecho relativo.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado.**
- **Janelas curtas:** o decil 0 da razão tem excesso positivo, pela reversão de curto prazo de quem
  ficou para trás.
- **Janelas longas:** excesso perto de zero ou negativo, pelo momento de médio prazo de quem ficou
  para trás em 6 a 12 meses.
- **Na média das nove janelas:** excesso positivo, mas menor que o do controle. Com cinco papéis,
  os testes principais **não** passam de 5% contra o placebo.

**Critério de decisão, fixado agora.**

| resultado | conclusão |
|---|---|
| algum teste principal abaixo de 5% | planejar a replicação em mais papéis, com a hipótese travada, antes de qualquer tela |
| principal acima de 5%, mas a escada dos decis ou o corte por janela aparecem | indício a explorar com mais papéis, se o usuário quiser |
| nada se separa do placebo | a distância contra o índice não acrescenta; registrar e não perseguir |

### 📊 RESULTADO — a distância do papel contra o índice (11/11/2026)

**Rodado depois do registro acima, com as 1.000 simulações.** As planilhas para conferência estão em
`src/output/contra_indice_series.xlsx` (a série dia a dia de cada papel, janela de 20 e horizonte de
45, com o corte e o decil de cada linha) e `src/output/contra_indice_resultado.xlsx` (os resultados
com o placebo).

**Correção de dados feita antes de olhar qualquer resultado.** A regra "primeiro dia com negócio"
não pegava o BBDC4, que tem alguns pregões com volume em janeiro de 2008 antes do trecho parado. Ela
virou: **começar depois do último trecho de 20 pregões seguidos sem negócio**. Com isso, BBDC4
começa em 12/07/2010 e LREN3 em 21/12/2010 (o LREN3 também tinha trechos parados); PETR4 e VALE3
começam em 2000, e SUZB3 em 2017.

**Testes principais: nada.** O decil 0 da razão, na média das nove janelas, teve excesso de
**+0,0 ponto em 20 pregões (valor-p 0,54) e +0,2 em 45 (0,54)**. É o que o placebo dá.

| decil 0, desfecho "não perder" | 20 pregões | 45 pregões |
|---|---|---|
| razão (principal) | +0,0 (0,54) | +0,2 (0,54) |
| subtração (a forma do usuário) | −2,1 (0,81) | −3,0 (0,83) |
| controle: o papel contra a própria média (v3) | +1,6 (0,36) | +4,4 (0,18) |

**O controle ficou à frente das duas medidas contra o índice**, sem passar no placebo com cinco
papéis. Tirar o mercado da conta **tirou junto o que havia de sinal**: o que a v3 capta parece vir,
ao menos em parte, das quedas do próprio mercado, e não do papel ficar para trás dele.

**A escada dos decis não aparece.** Na razão, os dez decis ficam entre −2,1 e +2,0 pontos, sem
ordem. Na subtração, o meio é positivo e as duas pontas são negativas.

**A previsão do assistente errou a direção das janelas.** Eu previ reversão nas janelas curtas e
momento nas longas. Veio o contrário, e sem significância: curtas −2,2 e −1,8; longas +1,8 e +3,8
(valores-p de 0,37 a 0,78). Acertei que os principais não passariam de 5%, e que a razão ficaria
abaixo do controle.

**O desfecho relativo** (render pelo menos o mesmo que o índice) também não se separa do placebo:
+3,0 e +3,3 pontos na razão, com valores-p de 0,20 e 0,26.

**Veredito pelo critério fixado: nada se separa do placebo.** A distância contra o índice não
acrescenta; **registrada e não perseguida**, salvo nova decisão do usuário. A candidata à v5 não
nasce daqui.

### 📌 PRÉ-REGISTRO — último teste da distância contra o índice, 97 papéis (11/11/2026)

**Escrito ANTES de rodar.** Pedido do usuário depois do resultado nulo com cinco papéis. **É o
último teste desta frente:** se não passar, ela fecha, sem novas variações nos mesmos dados.

**Por que repetir.** Cinco papéis enxergam pouco: o placebo chegava a +5 e +6 pontos por acaso. E
a vantagem da medida contra o índice, de que as quedas próprias de cada papel acontecem em datas
diferentes, só aparece com muitos papéis.

**Desenho.**
- **Papéis:** os 100 da lista de líquidos, menos os fundos de índice (BOVA11, SMAL11, IBOV11), o que
  dá 97.
- **Dados:** a mesma limpeza do teste anterior, ou seja, começar depois do último trecho de 20
  pregões sem negócio, aparar o começo e aplicar a peneira por divisão.
- **Medida principal:** só a **razão** papel ÷ Ibovespa. A subtração foi pior em tudo e sai.
- **Comparação:** o controle (a medida da v3) entra como leitura secundária.
- **Cortes:** os percentis de **10%, 5% e 2,5%** do próprio papel, só do treino de cada divisão.
- **Horizontes:** 20 e 45 pregões.
- **Medida e junção:** contagem por dia, desfecho "não perder" (maior ou igual), média das nove
  janelas, peso igual por papel.
- **Placebo:** 500 simulações, com uma moeda por data para todos os papéis **e** o Ibovespa.

**Testes principais (seis):** a razão, nos três cortes e nos dois horizontes, desfecho absoluto,
média das nove janelas. A correção de Benjamini e Hochberg vale sobre os seis.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado.**
- **A razão** fica entre −1 e +2 pontos nos três cortes, **sem escada**, e nenhum dos seis testes
  passa a correção.
- **O controle** repete a escada da v3, crescendo do corte de 10% para o de 2,5%, e fica acima da
  razão.

**Critério de decisão, fixado agora.**

| resultado | conclusão |
|---|---|
| algum teste principal passa a correção | indício: a candidata à v5 existe, e o próximo passo é planejar a tela com o usuário |
| nenhum passa a correção, mas há escada positiva na razão | registrar como sinal fraco, sem tela |
| nenhum passa e não há escada | **a frente fecha**: ficar para trás do mercado não indica recuperação |

### 📊 RESULTADO — último teste contra o índice, 95 papéis (11/11/2026) — FRENTE FECHADA

**Rodado depois do registro acima.** Entraram 95 papéis: AUAU3 e RAIZ4 ficaram de fora por história
curta. O computador parou a execução por falta de memória em **371 das 500 simulações**. Os
valores-p ficam longe das fronteiras, e as simulações restantes não mudariam o veredito. A
planilha está em `src/output/contra_indice_97_resultado.xlsx`.

**Os seis testes principais (razão, nove janelas, "não perder"):**

| corte | 20 pregões | 45 pregões |
|---|---|---|
| 10% (decil 0) | +0,3 (placebo +0,6; valor-p 0,59) | +0,3 (placebo +0,9; 0,66) |
| 5% | +0,4 (placebo +0,9; 0,60) | +0,9 (placebo +1,1; 0,57) |
| 2,5% | +0,6 (placebo +1,1; 0,59) | +2,1 (placebo +1,3; 0,40) |

**Nenhum passa a correção** (todos os valores-p corrigidos ficam em 0,66). A razão cresce um pouco
com o corte mais fundo, mas o **placebo cresce junto**, de +0,9 para +1,3 em 45 pregões. Descontado
o placebo, os três cortes ficam entre −0,6 e +0,8 ponto. **Não há escada além da que o acaso
produz.**

**A previsão do assistente acertou, com uma margem:**
- **Nenhum teste passou, e o controle ficou acima da razão.** Acertou.
- **O controle repetiu a escada da v3:** +2,2, +3,2 e +3,7 em 20 pregões; +3,6, +5,4 e +7,4 em 45.
  Acertou.
- **A razão ficaria entre −1 e +2 pontos:** o corte de 2,5% em 45 pregões chegou a +2,1, logo
  acima da faixa prevista, e dentro do que o placebo dá.

**Veredito pelo critério fixado: nenhum passa e não há escada além do acaso — a frente fecha.**
Ficar para trás do mercado não indica recuperação, nem com 95 papéis. A candidata à v5 não
nasce desta ideia.

**Observação secundária, registrada sem conclusão e sem perseguir agora.** No **controle** (a
medida da v3), as **janelas longas** (130 e 200) concentram o excesso: +14,7 pontos no corte de
2,5% em 45 pregões (valor-p bruto 0,024) e +11,5 no de 5% (0,046). Nas janelas curtas, ele fica
perto de zero. É leitura secundária, sem correção e escolhida depois de ver os números. Ela
contradiz a ressalva do achado L, de que a evidência estava nas janelas curtas. Se um dia for
testada, precisa de hipótese travada antes.

### 📌 PRÉ-REGISTRO — a ponta vendida contra o índice: quem disparou à frente devolve? (12/11/2026)

**Escrito ANTES de rodar.** O usuário reabriu a frente contra o Ibovespa em 12/11/2026, com outra
pergunta. Procuramos **indícios**, por enquanto.

**Por que não é o mesmo teste invertido.** "Não ganhar" (fechamento futuro **menor ou igual** ao de
hoje) é o espelho de "não perder". No **mesmo** decil, o excesso só troca de sinal: o decil 0 da
razão daria −0,3 ponto, já medido como nulo. A pergunta nova está na **outra ponta**: o papel
**disparou à frente do índice** (decil 9 da razão) e devolve, ou seja, não ganha nos pregões
seguintes com mais frequência que num dia qualquer. Nunca foi testada contra o índice com muitos
papéis. Com 5 papéis, o decil 9 da razão deu +0,5 e +2,0 pontos em "não ganhar", sem placebo por
decil.

**O que já pesa contra.** Com a medida da v3, o decil 9 não se separou do placebo (achado W). E o
momento de médio prazo diz que quem sobe à frente do mercado tende a continuar subindo.

**Desenho.**
- **Papéis:** os **70 com mais história** entre os 97 da lista sem os fundos de índice. A ordem é
  pelo número de divisões aprovadas na peneira e, no desempate, pelo número de pregões. A mesma
  limpeza de dados do teste anterior.
- **Medida:** só a razão papel ÷ Ibovespa normalizada, isto é, a distância até a média dividida pelo
  desvio-padrão móvel de 252 pregões, nas nove janelas.
- **Cortes da ponta de cima:** os percentis de **90% (decil 9), 95% e 97,5%** do próprio papel, só do
  treino de cada divisão. Entram os dias com escore no corte ou acima.
- **Desfecho principal:** **não ganhar** (fechamento daqui a h pregões menor ou igual ao de hoje),
  em 20 e 45 pregões. Excesso é a frequência nesses dias menos a taxa-base de "não ganhar" do papel.
- **Desfecho secundário:** render menos ou o mesmo que o índice no período.
- **Junção e placebo:** média das nove janelas, peso igual por papel, 500 simulações com uma moeda
  por data para os 70 papéis e o Ibovespa.

**Testes principais (seis):** os três cortes nos dois horizontes, com a correção de Benjamini e
Hochberg. **É indício** se algum passar a correção, ou se os seis forem positivos com uma escada
(excesso crescendo do 90% para o 97,5%) acima da escada do placebo.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** nulo nos testes principais, entre −1 e
+2 pontos sem passar a correção. Talvez algum sinal fraco nas janelas curtas, por reversão de curto
prazo, sem significância.

### 📊 RESULTADO — a ponta vendida contra o índice, 70 papéis (12/11/2026)

**Rodado depois do registro acima.** O computador parou a execução por falta de memória em **317
das 500 simulações**; os valores-p ficam longe das fronteiras. A planilha está em
`src/output/ponta_vendida_resultado.xlsx`, com abas para os principais, todas as leituras, cada
papel, a lista dos 70 e um dicionário.

**Os seis testes principais (razão, ponta de cima, "não ganhar", nove janelas):**

| corte | 20 pregões | 45 pregões |
|---|---|---|
| 90% (decil 9) | +0,1 (placebo +1,0; valor-p 0,78) | +0,8 (placebo +1,3; 0,66) |
| 95% | +1,5 (placebo +1,6; 0,53) | +1,4 (placebo +1,9; 0,62) |
| 97,5% | +2,9 (placebo +2,3; 0,38) | +2,2 (placebo +2,6; 0,58) |

**Nenhum passa a correção** (todos os valores-p corrigidos ficam em 0,78). A escada que aparece nos
números (de +0,1 para +2,9 em 20 pregões) é **a mesma que o placebo produz** (de +1,0 para +2,3):
quanto mais estreito o corte, mais o acaso empurra o número para cima. Descontado o placebo, os seis
ficam entre −0,9 e +0,6 ponto. As janelas curtas também não mostram nada. O desfecho relativo
(render menos que o índice) também não se separa.

**A previsão do assistente acertou:** os seis ficaram entre +0,1 e +2,9 pontos, sem passar a
correção, e sem sinal nas janelas curtas.

**Veredito: sem indício.** Disparar à frente do Ibovespa não indica que o papel vá devolver. Com
este, os dois lados da distância contra o índice foram testados com muitos papéis: ficar para trás
não indica recuperação (95 papéis) e ficar à frente não indica devolução (70 papéis). **A frente
contra o índice fica fechada nas duas pontas.**

**Decisão do usuário (11/11/2026): não investigar.** Os testes propostos (concentração em poucas
crises, papéis fora da lista, separar janelas curtas e longas no acompanhamento) "não são
produtivos". No uso diário, a forma como a v3 lista os papéis já funciona como confirmação: mais
janelas no extremo, mais apontamentos. Não é preciso separar a curta da longa.

**Pedidos de 23/11/2026, só do lado da publicação.** Na triagem (v1), saiu o painel
"Detalhamento por papel" (era ruído): a página ficou só com o índice, e o gerador passou a baixar
apenas o BOVA11. Os **gráficos da v3 foram retirados**, depois de uma tentativa de trocar as caixas por pontos.
Um ponto por dia mostrava "75 dias" onde havia poucos episódios, o que contradiz a forma como a v3
é lida. E o custo era diário: cerca de 6 megabytes e um download da história completa por
destaque. Um gráfico só de episódios foi discutido, usando o primeiro dia de cada um, e não foi
feito. As duas mudanças entraram como notas nas versões. Lá são 92 testes.

**Em vez disso, gráficos na v3.** A tabela da v3 ganhou a coluna "gráficos", antes de "dados".
Cada destaque tem uma página com o retorno em 45 pregões em cada faixa de afastamento: os decis,
com o primeiro aberto em 0–2,5%, 2,5–5% e 5–10%. Há um seletor das nove janelas e a faixa de hoje
aparece destacada. É leitura descritiva, com as faixas da história inteira do papel, e foi
registrada como nota da v3. Lá são 113 testes.

### 📌 PRÉ-REGISTRO — a árvore de decisão sobre os papéis padronizados, contra a v3 (24/11/2026)

**Escrito ANTES de rodar.** Pedido do usuário: cruzar a v3 com a árvore de decisão para procurar
**indícios**, não modelos. Em 2026-08 a árvore (`binning.py`) perdeu para os decis, mas em outras
condições: um papel só, distância bruta e julgamento pelo coeficiente de determinação sobre todos os
dias. Agora são muitos papéis padronizados e empilhados, julgados pelo critério da v3 e contra o
placebo.

**A armadilha que o desenho evita.** A árvore escolhe os cortes e a folha olhando o desfecho do
treino, e qualquer busca assim encontra algo, até em preços sem memória. Por isso o placebo
**refaz as árvores dentro de cada série sorteada**, como o teste de permutação que refazia a busca
inteira (achado Q).

**Desenho.**
- **Papéis:** os **70 com mais história** da lista de líquidos, sem os fundos de índice, com a mesma
  limpeza da ponta vendida (apara da cabeça, apara de trechos parados, peneira por divisão).
- **Medida:** o afastamento normalizado da v3 (distância até a média ÷ desvio-padrão móvel de 252
  pregões), nas nove janelas. **Uma árvore por janela** (decisão do usuário).
- **Alvo:** retorno em **45 pregões** positivo, contado **por dia**.
- **Árvore:** classificação por entropia, profundidade até 3, folha mínima de 2,5% do treino. Em cada
  divisão, uma árvore ajustada no **treino empilhado** dos papéis (cada papel dividido antes de
  empilhar, embargo de 45).
- **Folha do sinal:** a de **maior frequência de retorno positivo no treino** (decisão do usuário).
  Ela pode não ser a mais funda.
- **Comparação, no mesmo teste:** a v3 fixa, com o corte de 2,5% do treino de cada papel.
- **Junção:** excesso por dia sobre a taxa-base do papel no teste, média das nove janelas, peso igual
  por papel.
- **Placebo:** 200 simulações com uma moeda por data para os 70 papéis; em cada uma, as árvores e os
  cortes da v3 são refeitos.

**Testes (três):** a árvore contra o placebo, a v3 contra o placebo e a diferença árvore menos v3
contra o placebo. **A árvore melhora a v3 só se** a diferença for positiva **e** o valor-p dela
contra o placebo ficar abaixo de 5%. Fora disso, o veredito é "não melhora".

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** a folha escolhida será quase sempre uma
cauda funda, mais larga que 2,5% (a folha mínima obriga). A árvore dará um excesso parecido com o da
v3 ou menor, entre +2 e +6 pontos, e o placebo dela será mais alto que o da v3, porque a escolha da
folha olhando o treino também favorece o acaso. A diferença não passará de 5%.

### 📊 RESULTADO — a árvore de decisão contra a v3, 70 papéis (24/11/2026)

**Rodado depois do registro acima**, com as 200 simulações completas. Planilha em
`src/output/arvore_contra_v3_resultado.xlsx` (abas: principais, por janela, folhas, por papel,
papéis, dicionário). Roteiro de rascunho `arvore_v3.py`, fora do pacote.

| leitura (nove janelas, 45 pregões) | excesso | placebo (média / 95%) | valor-p |
|---|---|---|---|
| v3 fixa (2,5%) | **+6,6 pontos** | +1,4 / +7,3 | 0,085 |
| árvore | +0,3 | −5,5 / +2,9 | 0,12 |
| árvore menos v3 | **−6,3** | −6,8 / +4,1 | 0,44 |

**Veredito: a árvore não melhora a v3.** A diferença é negativa, e o critério registrado exigia
que fosse positiva com valor-p abaixo de 5%.

- **A perda é do método, não dos dados.** Em preços sem memória, a árvore também fica 6,8 pontos
  abaixo da v3: ela escolhe a folha olhando o desfecho do treino, e essa escolha não se repete no
  teste. Nos dados reais ela perde quase o mesmo (−6,3, valor-p 0,44).
- **Onde ela escolheu:** na janela de 45, a cauda funda nas cinco divisões (cerca de 2,7% do treino,
  praticamente a v3), e ali ganhou (+7,4 contra +5,4; valor-p da árvore 0,04, sem correção). Nas
  janelas longas (90, 130 e 200), quase sempre o lado de **cima** (+1 a +2 desvios), um efeito de
  tendência dos anos de alta que não se repetiu no teste. Nas curtas (5 e 10), fatias finas perto
  do zero.
- **A v3, de passagem:** +6,6 pontos com valor-p 0,085 na média das nove janelas, coerente com o
  indício do achado W (+7,3 no percentil de 2,5% em 45 pregões, um de seis testes abaixo de 5%).
  Janela a janela, as longas ficam entre 0,035 e 0,040, sem correção.
- **A previsão do assistente** acertou a direção (a árvore não bate a v3; o placebo da árvore se
  comporta diferente do da v3) e errou o tamanho: a árvore deu +0,3, abaixo dos +2 a +6 previstos, e o
  placebo dela ficou **abaixo** do da v3, e não acima.

**Lição, agora com 70 papéis padronizados:** reduzir a entropia em todos os dias puxa a árvore para
onde está a maior parte da informação do treino, que não é a cauda. O corte fixo ganha justamente
por não olhar o desfecho. Confirma o resultado de 2026-08 (`BIN_DIST = False`) em condições mais
favoráveis à árvore.

### 📌 PRÉ-REGISTRO — o placebo da v1 exata (25/11/2026)

**Escrito ANTES de rodar.** Revisão pedida pelo usuário: a v1 (triagem do BOVA11) nunca foi testada
exatamente como está publicada. A triagem de 22/08/2026 só contou sinais positivos (12 de 12
combinações), sem nulo; o ranking de 12/10/2026 deu valor-p 0,0495 ao BOVA11, mas com outro desenho
(frequência por dia, média das nove janelas, cinco divisões, 100 séries). A árvore e a floresta
aleatória ficaram de fora desta rodada: o usuário pediu só o placebo, depois de o assistente
argumentar que uma série só, com poucos episódios, é ainda mais fácil de decorar.

**Desenho (o da página, sem mudar nada).** BOVA11, período `max`; afastamento normalizado da média
de **90**; retorno em **45** pregões; decis com cortes do treino; **uma divisão**: treino até 2020,
teste de 2021 em diante, embargo de 45. Medida da página: **retorno médio** dos dias do decil no
teste menos o retorno médio de um dia qualquer do teste.

**Placebo:** 2.000 séries que mantêm o tamanho do movimento de cada dia e sorteiam a direção (o
rigoroso), com os cortes refeitos em cada uma.

**Testes principais (dois):**
1. **Marginal:** o excesso do **decil 0** contra o placebo, como se janela e horizonte tivessem sido
   fixados antes.
2. **Corrigido pela escolha:** a janela 90 e o horizonte 45 saíram da triagem de 22/08, que olhou 12
   combinações (janelas 26, 50, 90 e 200; horizontes 20, 45 e 90). Em cada série sorteada, toma-se o
   **maior** excesso do decil 0 entre as 12; o valor observado em 90/45 é comparado com essa
   distribuição.

**Leituras secundárias, sem correção:** a zona dos decis 0 a 2; o gradiente (decil 0 menos decil 9);
o mesmo desenho nas cinco divisões da v3; e a frequência de retorno positivo em vez do retorno médio.

**É indício** se o teste corrigido ficar abaixo de 5%. Se só o marginal passar, a v1 fica como está,
com a ressalva de que o número dela é otimista pela escolha da janela.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** o marginal entre 0,02 e 0,10; o corrigido
acima de 0,10. A divisão única de 2021 em diante tem poucos episódios no decil 0, então o placebo
terá cauda larga.

### 📊 RESULTADO — o placebo da v1 exata (25/11/2026)

**Rodado depois do registro acima**, 2.000 séries completas. Planilha em
`src/output/placebo_v1_resultado.xlsx`; roteiro de rascunho `placebo_v1.py`, fora do pacote.

| leitura | observado | placebo (média / 95%) | valor-p |
|---|---|---|---|
| **1. decil 0, média 90, 45 pregões (a página), marginal** | +4,0 pontos | +1,1 / +7,2 | **0,19** |
| **2. o mesmo, corrigido pela escolha entre 12 combinações** | +4,0 | +6,2 / +17,4 | **0,58** |
| zona dos decis 0 a 2 | +2,3 | +0,5 / +3,6 | 0,15 |
| gradiente (decil 0 menos decil 9) | +4,2 | +1,9 / +10,6 | 0,32 |
| frequência de retorno positivo no decil 0 | +19,4 | +5,0 / +34,7 | 0,24 |
| cinco divisões, retorno médio do decil 0 | **+8,3** | +0,4 / +5,1 | **0,011** |
| cinco divisões, frequência no decil 0 | **+24,1** | +0,6 / +20,6 | **0,025** |

**Veredito: a v1 como está publicada não se separa do placebo.** Nem o teste marginal (0,19) nem o
corrigido (0,58) passam de 5%. O decil 0 aparece só em **63 dias** do teste de 2021 em diante (o
placebo tem mediana de 109): o período recente quase não levou o BOVA11 ao fundo dos cortes do
treino, e com tão poucos dias o acaso cobre +4,0 pontos com folga.

**O que as secundárias mostram, sem correção:** o mesmo decil 0, medido nas **cinco divisões** da
v3 (2006 em diante, cortes do treino de cada uma), separa-se do placebo: +8,3 pontos em retorno
médio (0,011) e +24,1 em frequência (0,025). Coerente com o ranking de 12/10/2026 (0,0495). O
fenômeno parece existir na história longa; o que falha é a **divisão única** da v1, curta demais para
mostrá-lo. Entre as 12 combinações, só a média de 200 fica perto de 5% (0,020 em 20 pregões e
0,050 em 45), e a de 90, a da página, não.

**Ressalva:** as leituras das cinco divisões são secundárias e foram vistas junto com 16 outras;
não valem como achado. Mudar a v1 para cinco divisões seria uma hipótese nova, escolhida depois de
ver este resultado, e precisaria de decisão do usuário e de acompanhamento à frente.

**A previsão do assistente** errou o marginal (previ entre 0,02 e 0,10; deu 0,19) e acertou o
corrigido (acima de 0,10).

**⚠️ Correção (25/11/2026, mesmo dia):** as linhas "cinco divisões" acima usaram, na verdade,
**três**. O BOVA11 começa em 2008 e o primeiro escore da média de 90 sai em abril de 2010, então as
divisões 2006–2010 e 2010–2014 ficam sem treino e o roteiro as pula. Os números (+8,3 e +24,1;
0,011 e 0,025) são os das divisões 2014–2018, 2018–2022 e 2022 em diante.

### 📌 PRÉ-REGISTRO — a v1 na forma da v3: divisão por divisão, e os dez decis (25/11/2026)

**Escrito ANTES de rodar.** Pedido do usuário: alinhar a v1 com a v3, contando **dias** e mantendo
os **decis**. Média de 90, horizonte de 45. Duas séries, **sem misturar**: o **BOVA11** (o da página;
só três divisões têm treino) e o **Ibovespa** (`^BVSP`, desde 1993; as cinco divisões).

**Medida (a da v3):** frequência de retorno positivo em 45 pregões nos dias do decil, menos a
frequência de um dia qualquer do mesmo teste. O retorno médio vai junto, como leitura de apoio.
Cortes de decil do treino de cada divisão (acumulado), embargo de 45.

**Placebo:** 2.000 séries com o tamanho do movimento de cada dia mantido e a direção sorteada; cortes
refeitos em cada uma. Valor-p **bilateral** (o dobro da cauda menor), porque nos decis de cima o
excesso esperado é negativo.

**Parte 1 — cada divisão sozinha, decil 0.** Uma leitura por divisão e por série, cada uma contra o
próprio placebo; nada é juntado. Pergunta: o efeito aparece em todas as épocas ou depende de uma?

**Parte 2 — os dez decis, testes das divisões juntos (como a v3).** Uma leitura por decil e por série,
com a correção de Benjamini e Hochberg sobre os dez decis de cada série. **É indício** num decil se o
valor-p corrigido ficar abaixo de 5%.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** na parte 1, o decil 0 positivo na maioria
das divisões, mas nenhuma sozinha abaixo de 5% (poucos dias por divisão). Na parte 2, o decil 0
abaixo de 5% depois da correção no Ibovespa e perto da fronteira no BOVA11; os decis 1 a 9 sem nada
que passe, com o decil 9 levemente negativo.

### 📊 RESULTADO — a v1 na forma da v3 (25/11/2026)

**Rodado depois do registro acima**, 2.000 séries por série. Planilha em
`src/output/v1_forma_v3_resultado.xlsx` (uma aba por parte e por série, mais o dicionário); roteiro
de rascunho `v1_forma_v3.py`.

**Parte 1 — decil 0, cada divisão sozinha (excesso de frequência; valor-p bilateral):**

| divisão | BOVA11 | Ibovespa |
|---|---|---|
| 2006–2010 | sem treino | **−21,5** (0,20) |
| 2010–2014 | sem treino | +22,7 (0,44) |
| 2014–2018 | +31,4 (0,21) | +22,6 (0,42) |
| 2018–2022 | +10,9 (0,87) | +7,3 (0,93) |
| 2022 em diante | **+42,9 (0,019)** | **+34,7 (0,003)** |

Positivo em quatro de cinco épocas, mas só a mais recente passa de 5% sozinha. Em 2006–2010 (a crise
de 2008) o fundo continuou caindo: −21,5 pontos.

**Parte 2 — os dez decis, divisões juntas (excesso de frequência; valor-p bruto → corrigido):**

| decil | BOVA11 (três divisões) | Ibovespa (cinco divisões) |
|---|---|---|
| 0 | +24,1 (0,042 → 0,21) | +9,8 (0,25 → 0,42) |
| 4 | +5,7 (0,43) | +10,4 (0,030 → 0,15) |
| 5 | +14,1 (0,032 → 0,21) | +5,8 (0,23) |
| 9 | −17,5 (0,14 → 0,47) | **−20,8 (0,002 → 0,020)** |
| demais | nenhum abaixo de 5% | nenhum abaixo de 5% |

**Veredito.**
- **O decil 0 da v1 não sobrevive à correção** em nenhuma das duas séries. No Ibovespa, com a
  história longa, ele cai para +9,8 pontos e valor-p 0,25. O número forte do BOVA11 vem
  principalmente de 2022 em diante.
- **O único decil que passa a correção é o 9 do Ibovespa:** quando o índice está muito acima da média
  de 90, os 45 pregões seguintes sobem com frequência 20,8 pontos menor (retorno médio −4,3 pontos,
  valor-p 0,020). No BOVA11 a direção é a mesma (−17,5), sem passar. Isso é **"render menos", e não
  "cair"**: não sustenta sinal de venda (a lição de 22/08 continua). E contraria, para o índice, o que
  o achado W viu nos papéis (decil 9 sem separação). É um único teste numa série; vale como indício,
  não como achado.
- **Mudança na publicação, pedida pelo usuário no mesmo dia:** a página da v1 ganhou um aviso de que
  mede uma divisão só e não passa contra o placebo, e o decil 9 passou a ser pintado na régua como
  alerta de "ganhar menos" (veredito "tende a ganhar menos" quando o BOVA11 estiver nele). Nota de
  25/11/2026 em `versoes.py`; 96 testes lá.
- **A previsão do assistente errou** em quase tudo: esperava nenhuma divisão sozinha abaixo de 5%
  (duas passaram, ambas de 2022 em diante), o decil 0 do Ibovespa passando a correção (0,42) e o
  decil 9 sem nada (foi o único que passou).

### 📌 PRÉ-REGISTRO — o estado do índice dentro da cauda do papel (25/11/2026)

**Escrito ANTES de rodar.** Pergunta do usuário: o alerta da v3 vale mais quando o Ibovespa também
está no fundo? Difere do teste da razão (11/11/2026, nulo), que perguntou se ficar **para trás** do
índice prevê alguma coisa. Aqui as duas distâncias entram **juntas**, cada uma com o próprio peso.

**Por que dentro da cauda, e não em todos os dias.** Uma regressão sobre todos os dias é dominada
pelos dias do meio, onde não há sinal (coeficiente de determinação perto de zero no começo do
projeto). E a pergunta é de interação: o peso do índice **quando o papel já está no fundo**. A
correlação entre os dois afastamentos não impede (mediana 0,55 em dez papéis, fator de inflação da
variância 1,4; nos bancos, até 3,7). Medição prévia: com o papel na faixa de 2,5%, o Ibovespa está
nos 30% mais baixos em 80% a 86% dos dias e nos 30% mais altos em só 1% a 4%; por isso não há grupos
por estado do índice como teste principal.

**Desenho.**
- **Papéis:** os 70 com mais história, a mesma limpeza da ponta vendida e da árvore. **Índice:**
  Ibovespa (`^BVSP`), alinhado às datas de cada papel.
- **Afastamentos:** o normalizado da v3, do papel e do índice, na **mesma janela**; nove janelas;
  horizonte de **45** pregões; cinco divisões (as aprovadas pela peneira para cada papel).
- **Dias da cauda:** papel abaixo do corte de **2,5%** do treino de cada divisão (como a v3) e,
  separadamente, abaixo do corte de **5%** (pedido do usuário: a v3 também tem 5%). Os dias de teste
  das divisões e dos papéis são empilhados, por janela.
- **Modelo:** regressão logística, desfecho "retorno em 45 pregões positivo", com duas variáveis:
  o afastamento do papel e o do índice. Coeficientes sem penalidade.
- **Estatística:** o **coeficiente do índice**, média das nove janelas. Negativo quer dizer: dentro
  da cauda do papel, índice mais fundo, mais frequência de não perder.
- **Placebo:** 200 simulações com uma moeda por data para os 70 papéis e o índice; cortes e
  regressões refeitos em cada uma. Valor-p unilateral (coeficiente igual ou mais negativo).

**Testes principais (dois):** o coeficiente do índice na faixa de 2,5% e na de 5%, com a correção de
Benjamini e Hochberg. **É indício** se algum passar de 5% corrigido.

**Leituras secundárias, sem correção:** o coeficiente do papel; a **soma** dos dois afastamentos com
o corte de 2,5% e de 5% do treino de cada papel (excesso de frequência, como a v3), contra o corte só
do papel; e, dentro da cauda, o excesso com o índice nos 30% mais baixos do treino contra o restante.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** coeficiente do índice negativo nas duas
faixas, mas sem passar a correção (valor-p entre 0,05 e 0,30), porque os dias da cauda se concentram
em poucas crises e o índice varia pouco dentro delas. A soma igual ou um pouco melhor que o corte só
do papel, sem separação do placebo.

### 📊 RESULTADO — o estado do índice dentro da cauda do papel (25/11/2026)

**Rodado depois do registro acima**, 200 simulações completas. Planilha em
`src/output/indice_na_cauda_resultado.xlsx` (abas: principais, por janela, dicionário); roteiro de
rascunho `indice_na_cauda.py`.

**Testes principais — coeficiente do índice, média das nove janelas:**

| faixa | coeficiente | placebo | valor-p | corrigido |
|---|---|---|---|---|
| 2,5% | −0,157 | −0,025 | 0,114 | 0,114 |
| 5% | −0,178 | −0,024 | 0,065 | 0,114 |

**Veredito pelo critério registrado: sem indício.** Nenhum dos dois passa de 5% corrigido.

**Mas a direção é consistente, e as secundárias chegam perto ou passam (sem correção):**
- O coeficiente do índice é negativo em 17 de 18 leituras e cresce com a janela: nas médias de 130 e
  200 o valor-p fica entre 0,015 e 0,045 nas duas faixas; nas curtas (5 a 20), nada.
- O coeficiente do **papel**, já dentro da cauda, fica perto de zero (abaixo do placebo): ir mais
  fundo no próprio papel não acrescenta; quem diferencia é o índice.
- **Dentro da cauda, índice nos 30% mais baixos contra o restante:** +8,2 contra −1,4 pontos na faixa
  de 2,5% (diferença com valor-p 0,030) e +7,2 contra −2,2 na de 5% (0,010). Com o índice fora do
  fundo, a cauda do papel fica **abaixo** da taxa-base.
- **A soma dos dois afastamentos** supera o corte só do papel: +9,3 contra +6,5 pontos (2,5%;
  valor-p da soma 0,075) e +8,3 contra +5,1 (5%; 0,050).

**Leitura.** É o complemento do teste da razão: ficar para trás do índice não prevê nada, e o alerta
da v3 parece valer quando o papel caiu **junto com o mercado**. O placebo tem cauda larga porque os
dias da cauda se concentram em poucas crises; por isso o efeito, mesmo grande, não passa a correção.
São leituras secundárias, vistas junto com outras; para virar regra precisariam de um teste novo com
a hipótese travada (por exemplo, "índice nos 30% mais baixos" como filtro da v3) ou do acompanhamento
à frente.

**A previsão do assistente** acertou o principal (negativo, entre 0,05 e 0,30, sem passar a
correção) e errou a soma: previ "igual ou pouco melhor, sem separação"; ela ficou na fronteira de 5%
na faixa de 5%.

**Decisão do usuário depois do resultado (25/11/2026):** ele propôs aposentar a v1 e a v3 em favor de
uma tela nova baseada neste achado. O assistente discordou: o principal não passou, as secundárias
foram vistas depois, o achado é um pedaço da v3 (não existe sem ela) e não cobre o decil 9 do
Ibovespa, o único que passou a correção na revisão. Nada foi aposentado. Próximo passo, aprovado:
a mesma pergunta segmentada por setor, com a v4, abaixo.

### 📌 PRÉ-REGISTRO — o setor dentro do decil 0 da v4: etapa 0, contagem de episódios (25/11/2026)

**Escrito ANTES de rodar.** Pergunta do usuário: além do índice, o estado do **setor** muda o
decil 0 da v4? A etapa 0 não mede efeito nenhum: só verifica se existe amostra para a pergunta ter
resposta. Ela é barata (sem placebo) e decide se a etapa 1 (regressão com placebo) roda.

**Desenho.**
- **Papéis:** os 18 travados da v4 (`config.SETORES_V4`), a mesma limpeza da ponta vendida.
  **Índice:** Ibovespa (`^BVSP`).
- **Índice do setor:** média de peso igual dos retornos diários dos **outros** papéis do mesmo
  setor (sem o próprio papel, para ele não medir a si mesmo), acumulada em nível.
- **Afastamentos:** o normalizado da v3, do papel, do setor e do índice, na mesma janela; nove
  janelas; horizonte de 45 pregões; cinco divisões aprovadas pela peneira de cada papel.
- **Dias:** os de teste com o papel abaixo do corte de **10%** do treino (o decil 0 da v4).
  "No fundo", para o setor e para o índice: abaixo do corte de **30%** do próprio treino, como no
  teste anterior.
- **Quatro células por setor:** setor no fundo ou não, cruzado com índice no fundo ou não.
- **Episódio de mercado:** as datas em que **algum** papel do setor está na célula, juntadas no
  calendário do Ibovespa; datas separadas por até 45 pregões formam um episódio só (a regra de
  `conta_episodios`). Um dia em que vários papéis caem juntos conta uma vez.

**Portão, travado:** a etapa 1 só roda num setor se a célula **"setor no fundo, índice não"** tiver
**5 episódios ou mais** (mediana das nove janelas). É ela que separa o setor do índice; sem ela, a
regressão não distingue os dois.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** os **bancos não passam** o portão (0 a 3
episódios), porque o setor bancário é quase o próprio Ibovespa. As **elétricas ficam na fronteira**
(3 a 6), puxadas pela crise própria do setor em 2012 e 2013, com o mercado fora do fundo.

### 📊 RESULTADO — etapa 0 do setor na v4 (25/11/2026)

**Rodado depois do registro acima.** Planilha `src/output/setor_etapa0_resultado.xlsx` (abas:
portão, células, por janela, dicionário); roteiro de rascunho `setor_etapa0.py`.

| setor | célula | episódios (mediana) | dias somados papel a papel | episódios com 5+ datas | com 20+ datas |
|---|---|---|---|---|---|
| Elétricas | setor no fundo, índice não | **25** | 425 | 17 | 3 |
| Elétricas | os dois no fundo | 24 | 2.188 | 20 | 13 |
| Bancos | setor no fundo, índice não | **23** | 241 | 10 | 1 |
| Bancos | os dois no fundo | 26 | 2.490 | 21 | 16 |

**Veredito pelo critério registrado: os dois setores passam o portão** (5 ou mais episódios), com
folga. **A previsão do assistente errou**: previ bancos entre 0 e 3 e elétricas entre 3 e 6.

**Diagnóstico posterior ao registro (não muda o veredito):** os episódios da célula que separa o
setor do índice são, na maioria, **curtos** — o setor encosta no corte de 30% por poucos dias. Nos
bancos, só 1 dura 20 datas ou mais (nas elétricas, 3). A célula tem cerca de um décimo dos dias do
decil 0 nos bancos e um sexto nas elétricas. Há casos para a regressão rodar, mas o contraste entre
setor e índice é fraco, sobretudo nos bancos. A etapa 1 aguarda aprovação do usuário.

### 📌 PRÉ-REGISTRO — etapa 1: o peso do setor no decil 0 da v4 (25/11/2026)

**Escrito ANTES de rodar, aprovado pelo usuário ("Pode seguir com a etapa 1").**

**Desenho.** Os mesmos 18 papéis, índice do setor sem o próprio papel, Ibovespa, nove janelas,
horizonte 45, cinco divisões aprovadas, decil 0 do treino de cada divisão (tudo como na etapa 0).
- **Modelo:** em cada setor e janela, os dias de teste do decil 0 de todos os papéis do setor são
  empilhados; regressão logística sem penalidade, desfecho "retorno em 45 pregões positivo", com
  três variáveis: afastamento do papel, do setor e do Ibovespa.
- **Estatística:** o **coeficiente do setor**, média das nove janelas. Negativo quer dizer: setor
  mais fundo, mais frequência de não perder.
- **Placebo:** 200 simulações, uma moeda por data para os 18 papéis e o Ibovespa; o índice do setor
  é refeito com os papéis sorteados; cortes e regressões refeitos. Valor-p unilateral (coeficiente
  igual ou mais negativo).

**Testes principais (dois):** o coeficiente do setor nas elétricas e nos bancos, com a correção de
Benjamini e Hochberg. **É indício** se algum passar de 5% corrigido.

**Leituras secundárias, sem correção:** o coeficiente do Ibovespa e o do papel nos mesmos dias, e a
correlação entre os afastamentos do setor e do índice dentro do decil 0 (para ler a instabilidade).

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** nenhum dos dois passa. Nos bancos, o
coeficiente do setor perto de zero e instável entre janelas (valor-p acima de 0,30), porque setor e
índice quase não se descolam. Nas elétricas, negativo, mas com valor-p entre 0,10 e 0,40. O
coeficiente do Ibovespa negativo nos dois setores, repetindo o teste dos 70 papéis.

### 📊 RESULTADO — etapa 1: o peso do setor no decil 0 da v4 (25/11/2026)

**Rodado depois do registro acima**, 200 simulações. Planilha `src/output/setor_etapa1_resultado.xlsx`
(abas: principais, por janela, dicionário); roteiros de rascunho `setor_etapa1.py` e
`setor_etapa1_le.py`.

**Testes principais — coeficiente do setor, média das nove janelas:**

| setor | coeficiente | placebo | valor-p | corrigido | correlação setor × índice no decil 0 |
|---|---|---|---|---|---|
| Elétricas | −0,301 | −0,112 | 0,119 | 0,239 | 0,70 |
| Bancos | −0,140 | −0,060 | 0,398 | 0,398 | 0,84 |

**Veredito pelo critério registrado: sem indício.**

**Secundárias (sem correção):**
- **Elétricas:** o coeficiente do setor é negativo nas **nove** janelas (−0,18 a −0,44), com valor-p
  entre 0,10 e 0,31 em cada uma. Com o setor na regressão, o Ibovespa não acrescenta nada (+0,086,
  valor-p 0,65; positivo nas janelas curtas).
- **Bancos:** setor e índice **trocam de lugar** de uma janela para outra: nas janelas de 20 a 45 o
  índice leva o peso (valor-p 0,09 a 0,14) e o setor fica positivo; nas outras, o contrário. É o
  retrato da correlação de 0,84: a regressão não sabe a quem dar o peso.
- O placebo tem coeficientes longe de zero (o do papel nas elétricas, +0,32 em média): parte do que
  a regressão mostra é mecânica, e só o placebo separa.

**Leitura.** O teste dos 70 papéis e este apontam a mesma coisa sem chegar a indício: dentro da
cauda do papel, cair **junto com os pares** (o setor ou o mercado) parece pesar mais que a
profundidade do próprio papel. Nas elétricas, quem carrega é o setor; nos bancos, setor e índice
não se separam. Nenhum dos dois testes passa a correção. Para virar regra, só com acompanhamento à
frente.

**A previsão do assistente** acertou os dois principais (bancos acima de 0,30 e instável; elétricas
negativo entre 0,10 e 0,40) e errou o Ibovespa: previ negativo nos dois setores; nas elétricas ele
some quando o setor entra.

**Lista de ideias só com médias móveis (25/11/2026).** Depois deste teste, o assistente listou sete
ideias ainda não testadas: (1) quantos papéis estão na cauda ao mesmo tempo; (2) S&P 500 e dólar
no fundo; (3) volume acima da própria média; (4) velocidade da queda; (5) tempo na faixa; (6) a
saída da faixa como gatilho; (7) o regime da média de 200 com 70 papéis. O usuário pediu que sejam
feitas **uma de cada vez**, com tempo entre elas para digerir, começando pela 1.

**A fila explicada e acrescentada (26/11/2026, a pedido do usuário, para retomar no futuro).** A
ideia 1 virou a v3.1. As que esperam:
- **2. S&P 500 e dólar no fundo:** o alerta da v3 vale mais, ou menos, quando a bolsa americana ou o
  dólar também estão longe da própria média? É a amplitude olhando para fora do Brasil.
- **3. Volume acima da própria média:** o dia de faixa extrema com volume bem acima do normal do
  papel (capitulação) traz mais frequência de não perder que o dia de volume comum?
- **4. Velocidade da queda, e o inverso (acréscimo do usuário):** chegar à faixa extrema depressa,
  em poucos pregões, é diferente de chegar devagar? E, no sentido contrário, **a velocidade da alta
  para fora da zona**: o papel que sai da faixa subindo depressa se comporta diferente do que sai
  devagar?
- **5. Há quanto tempo o papel está na faixa:** o primeiro dia vale o mesmo que o décimo dia seguido?
- **6. A saída da faixa como gatilho:** agir quando o papel volta para cima do corte, em vez de
  quando entra. (A segunda metade da ideia 4 é a velocidade dessa saída; vale desenhar as duas
  juntas ou em sequência.)
- **7. O regime da média de 200, com 70 papéis:** queda dentro de uma alta contra queda dentro de
  uma baixa.
- **8. Long and short contra o BOVA11 (ideia do usuário):** nunca uma posição direcional, sempre
  duas em sentidos opostos — comprado no papel da faixa extrema e vendido no BOVA11 no mesmo valor.
  O desfecho deixa de ser "o papel não perdeu" e passa a ser "a dupla não perdeu", isto é, o retorno
  do papel em 45 pregões maior que o do BOVA11. Cada papel contra o BOVA11. Duas observações do
  assistente para o desenho, a decidir na hora: (a) **não é a frente fechada em 11/11/2026**: lá a
  razão papel ÷ índice era o gatilho; aqui o gatilho continua sendo a faixa extrema da v3 e só o
  desfecho muda; (b) a v3.1 mostrou que o excesso mora na **queda larga**, quando o índice também
  caiu; vender o BOVA11 pode tirar justamente essa parte, então convém medir larga e isolada
  separadas.

### 📌 PRÉ-REGISTRO — a amplitude da queda: quantos papéis estão na cauda ao mesmo tempo (25/11/2026)

**Escrito ANTES de rodar.** Pergunta do usuário: o alerta da v3 vale mais quando muitos papéis estão
na cauda no mesmo dia? E essa contagem é a mesma informação que o decil do índice (a v1)? Se um
reflete o outro, fica o mais limpo e rápido de calcular.

**Desenho.**
- **Papéis:** os mesmos 70 do teste do índice na cauda; calendário do Ibovespa (`^BVSP`).
- **Amplitude:** em cada data de teste de cada divisão, a fração dos papéis abaixo do **próprio**
  corte, calculado no treino daquela divisão (o mesmo corte que a v3 usa), entre os papéis com
  escore naquela data, **sem o próprio papel**. Uma amplitude para o corte de 2,5% e outra para o
  de 5%, cada uma usada com a sua faixa. Nove janelas, horizonte de 45, cinco divisões.
- **Modelo:** nos dias de teste com o papel abaixo do corte (2,5% e, à parte, 5%), empilhados por
  janela, regressão logística sem penalidade, desfecho "retorno em 45 pregões positivo", com duas
  variáveis: o afastamento do papel e a amplitude.
- **Estatística:** o **coeficiente da amplitude**, média das nove janelas. Positivo quer dizer:
  mais papéis na cauda junto, mais frequência de não perder.
- **Placebo:** 200 simulações, uma moeda por data para os 70 papéis e o índice; cortes, amplitude e
  regressões refeitos. Valor-p unilateral (coeficiente igual ou maior).

**Testes principais (dois):** o coeficiente da amplitude na faixa de 2,5% e na de 5%, com a correção
de Benjamini e Hochberg. **É indício** se algum passar de 5% corrigido.

**Leituras secundárias, sem correção:**
- a mesma regressão com o afastamento do Ibovespa como terceira variável: a amplitude acrescenta
  algo além do índice?
- dentro da cauda, o excesso sobre a taxa-base com a amplitude acima e abaixo da sua mediana nos
  dias da cauda daquela janela.

**A amplitude contra os decis do índice (só no observado, sem placebo).** Na janela de 90 (a da
v1), a correlação de postos de Spearman entre a amplitude e o afastamento do Ibovespa e do BOVA11,
e a amplitude média em cada decil do índice (cortes do treino até 2020, como a v1). **Regra de
decisão travada:** se a correlação passar de 0,9 em valor absoluto, uma reflete a outra, e a
escolha é o decil do índice (uma série só, sem 70 papéis).

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** coeficiente da amplitude positivo nas
duas faixas, com valor-p entre 0,03 e 0,20 (talvez um passe sem correção, nenhum com correção).
Com o índice na regressão, a amplitude perde quase tudo. Correlação forte com o índice, entre −0,75
e −0,88, sem chegar a 0,9: parecidas, mas não iguais, porque o Ibovespa pesa poucos papéis grandes.

### 📊 RESULTADO — a amplitude da queda (25/11/2026)

**Rodado depois do registro acima**, 200 simulações. Planilha `src/output/amplitude_resultado.xlsx`
(abas: principais, por janela, correlação, amplitude por decil, dicionário); roteiros de rascunho
`amplitude.py` e `amplitude_le.py`.

**Testes principais — coeficiente da amplitude, média das nove janelas:**

| faixa | coeficiente | placebo | valor-p | corrigido |
|---|---|---|---|---|
| 2,5% | +1,44 | +0,30 | 0,189 | 0,189 |
| 5% | +1,46 | +0,20 | 0,065 | 0,129 |

**Veredito pelo critério registrado: sem indício.**

**Secundárias registradas (sem correção):**
- **Amplitude acima contra abaixo da mediana, dentro da cauda:** +11,7 contra +1,1 pontos na faixa de
  2,5% (diferença +10,6, valor-p **0,010**) e +9,5 contra −0,9 na de 5% (diferença +10,4, valor-p
  **0,010**, o menor possível em 200 simulações exceto um). Com amplitude baixa, a cauda do papel fica
  na taxa-base: o efeito inteiro da v3 mora nos dias de queda larga. A diferença passa de 5% em 11 das
  18 leituras por janela; nas janelas de 5 a 20, fica entre 0,005 e 0,12.
- **Com o Ibovespa na regressão, quem some é o índice**, não a amplitude: coeficiente da amplitude
  +1,68 e +1,59 (valor-p 0,21 e 0,15), do índice perto de zero (valor-p 0,61 e 0,64).

**A amplitude contra o decil do índice (janela 90).** Correlação de Spearman −0,59 (corte de 2,5%) e
−0,66 (5%), igual para Ibovespa e BOVA11. **Pela regra travada (0,9), uma não reflete a outra.** A
relação não é linear: nos decis 2 a 9 do índice a amplitude fica perto de zero (0,3% a 2,5% dos
papéis); só nos decis 0 e 1 ela sobe (16% e 5% em média). **Dentro do decil 0 do Ibovespa ela varia de
4% a 30%** (percentis 10 e 90): o índice no fundo é condição necessária para a queda larga, mas não
suficiente.

**Leitura.** Terceiro teste seguido na mesma direção ("caiu junto com os pares"), e o mais forte: a
divisão pela amplitude separa mais que a divisão pelo índice (0,010 contra 0,030 e 0,010) e, na
disputa direta da regressão, a amplitude fica e o índice sai. O principal não passa porque a regressão
supõe efeito em linha reta, e o efeito parece de limiar (quase nada até a queda ficar larga). Isso
não autoriza trocar o teste principal depois de ver o resultado.

**A previsão do assistente** acertou o principal (positivo, valor-p entre 0,03 e 0,20, sem passar a
correção) e errou duas coisas: previ que a amplitude perderia para o índice (foi o contrário) e uma
correlação entre −0,75 e −0,88 (foi −0,59 a −0,66).

### 📌 PRÉ-REGISTRO — a amplitude com o limiar travado no treino (26/11/2026)

**Escrito ANTES de rodar, a pedido do usuário** ("faça um teste com o limiar travado antes").

**Ressalva que acompanha qualquer resultado:** a hipótese nasceu destes mesmos dados (a leitura
secundária do teste da amplitude, seção acima). Se passar, é indício pelo critério do projeto, mas
**não é evidência independente**; a confirmação independente só vem do acompanhamento à frente.

**Desenho.** Tudo como no teste da amplitude (70 papéis, nove janelas, horizonte 45, cinco
divisões, amplitude sem o próprio papel, cortes do próprio treino), com uma mudança:
- **O limiar sai do treino.** Em cada divisão, janela e faixa, a amplitude é calculada também nos
  dias de treino (com os cortes daquela divisão), e o limiar é a **mediana da amplitude nos dias de
  cauda do treino**, juntando os papéis. Nos dias de cauda do teste, "amplitude alta" é a amplitude
  igual ou acima desse limiar. Nenhum desfecho entra na escolha do limiar.
- **Estatística:** excesso de frequência positiva sobre a taxa-base com amplitude alta **menos** o
  excesso com amplitude baixa (média entre papéis com 5 dias ou mais em cada grupo), média das nove
  janelas.
- **Placebo:** **500** simulações (mais que as 200 de antes, para o valor-p ter resolução abaixo de
  0,01), uma moeda por data para os 70 papéis e o índice; amplitude, limiares e cortes refeitos.
  Valor-p unilateral (diferença igual ou maior).

**Testes principais (dois):** a diferença na faixa de 2,5% e na de 5%, com a correção de Benjamini e
Hochberg. **É indício** se algum passar de 5% corrigido.

**Leituras secundárias, sem correção:** o excesso com amplitude alta e com amplitude baixa
separados; a fração dos dias de cauda do teste classificados como amplitude alta; o valor-p por
janela.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** passa nas duas faixas, com valor-p entre
0,005 e 0,03 e corrigido abaixo de 0,05, porque a leitura de mediana do teste anterior deu 0,010 e o
limiar do treino deve ficar perto dela. O risco é o limiar do treino ser mais alto (os treinos
a partir da divisão de 2010 carregam 2008), deixando poucos dias no grupo alto em algumas janelas.

### 📊 RESULTADO — a amplitude com o limiar travado no treino (26/11/2026) — INDÍCIO

**Rodado depois do registro acima**, 500 simulações. Planilha
`src/output/amplitude_limiar_resultado.xlsx` (abas: principais, por janela, dicionário); roteiros
de rascunho `amplitude_limiar.py` e `amplitude_limiar_le.py`. (O pré-registro cita o índice no
placebo; ele não entra na medida, então não faz diferença.)

**Testes principais — excesso com amplitude alta menos excesso com amplitude baixa, média das nove
janelas:**

| faixa | amplitude alta | amplitude baixa | diferença | placebo | valor-p | corrigido |
|---|---|---|---|---|---|---|
| 2,5% | +12,0 pontos | +1,5 | **+10,6** | −1,5 | 0,014 | **0,014** |
| 5% | +9,9 | −0,0 | **+9,9** | −1,2 | 0,004 | **0,008** |

**Veredito pelo critério registrado: INDÍCIO nas duas faixas.** O limiar do treino dividiu a cauda
quase ao meio (48% e 46% dos dias no grupo alto).

**Secundárias:** o grupo de amplitude alta, sozinho, passa contra o placebo (valor-p 0,016 nas duas
faixas); o de amplitude baixa fica na taxa-base (0,67 e 0,88). Por janela, as médias de 30 a 90
carregam o resultado (valor-p de 0,002 a 0,024); as de 5 e 10 não separam (0,10 a 0,17); as de 130 e
200 ficam na fronteira (0,04 a 0,14).

**A ressalva registrada antes continua valendo:** a hipótese nasceu destes dados (seção "RESULTADO —
a amplitude da queda"), então isto não é evidência independente. O que falta medir: quantos
**episódios de mercado** independentes formam o grupo de amplitude alta — queda larga se concentra
em poucas crises, e o placebo conjunto reproduz parte disso, mas não o número de crises reais.

**A previsão do assistente** acertou: passa nas duas faixas, corrigido abaixo de 0,05. O valor-p da
faixa de 5% (0,004) ficou um pouco abaixo do intervalo previsto (0,005 a 0,03), e o risco previsto
(limiar do treino alto demais) não aconteceu.

**Pedido seguinte do usuário (26/11/2026): contar os episódios e dizer o que são "muitos papéis".**
Contagem **descritiva**, sem hipótese nem valor-p, com os mesmos dados e limiares do teste acima:
o limiar de cada divisão em fração e em número de papéis; os episódios de mercado do grupo de
amplitude alta e do baixo (datas em que algum papel está no grupo, juntadas no calendário do
Ibovespa; separadas por até 45 pregões, um episódio só); e, na janela de 45, a lista dos episódios
com datas, papéis e frequência de não perder, para ver se poucos episódios carregam o resultado.

**Resultado da contagem (26/11/2026).** Planilha `src/output/amplitude_episodios_resultado.xlsx`
(abas: episódios por janela, limiares, lista janela 45, dicionário); roteiro `amplitude_episodios.py`.
- **O que é "muitos papéis":** o limiar do treino fica, na mediana das divisões e janelas, em **11%
  dos outros papéis** na faixa de 2,5% e **18%** na de 5% — cerca de **um em cada nove** e **um em
  cada cinco a seis**. Na divisão atual (2022 em diante), janela 45: **9 papéis** (2,5%) e **12
  papéis** (5%) de 68 também abaixo do próprio corte.
- **Episódios de mercado no grupo de amplitude alta:** de 13 a 29 por janela na faixa de 2,5% e de
  14 a 32 na de 5% (janela 45: 18 e 22); os longos, com 20 datas ou mais, são 3 a 9. O grupo de
  amplitude baixa tem número parecido (janela 45: 20 e 12).
- **Não são duas ou três crises.** Na janela 45, os episódios de amplitude alta com excesso positivo
  são 15 de 18 (2,5%) e 16 de 22 (5%). O maior é a queda da pandemia (fevereiro a abril de 2020, 43%
  dos dias papel na faixa de 2,5%), mas **sem ele o excesso médio por dia papel quase não muda**
  (+14,7 contra +14,8 pontos na faixa de 2,5%; +9,6 contra +11,0 na de 5%; conta ponderada por dia
  papel, não a estatística do teste).
- **O contraexemplo que importa: julho a dezembro de 2008.** Papel caindo junto com o mercado no meio
  da crise **não** funcionou em 45 pregões (excesso −0,6 e −11,9 pontos): a queda continuou. Também
  negativos: agosto de 2021 a janeiro de 2022 e maio de 2022.

**PRODUÇÃO — a v3.1 entrou no ar (26/11/2026).** Desenho combinado com o usuário no rascunho
publicado; commit `53da354` do repositório de publicação. Três tabelas (queda larga em 2,5%, isolada
em 2,5%, larga em 5%; as isoladas em 5% não aparecem), painel com a quantidade de cada uma e a
coluna "frequência ajustada" = frequência do papel + deslocamento do grupo (+5,5, −5,1 e +5,4
pontos; somar, não multiplicar, por decisão do usuário). Papel é "larga" quando mais da metade das
médias em que ele está no extremo é larga; empate é isolada. A tela lê de `estudo/` lá:
`amplitude_limiares.csv` (o limiar de "muitos papéis" do treino da divisão mais recente, como
fração dos outros papéis) e `amplitude_excessos.csv` (excesso por grupo, a mistura e o
deslocamento). **Pendência:** esses dois arquivos saíram de um roteiro de rascunho
(`exporta_amplitude.py`) que lê as planilhas dos testes; não há módulo em `robusta_ml` que os
reexporte. Diferenças conhecidas em relação ao teste: na tela o corte de cada papel é o da história
completa, e o universo é a lista de cerca de 98 papéis, não os 70 do teste. No primeiro pregão
rodado (26/11/2026), 12 papéis na faixa, 3 em destaque, todos em queda isolada. A v1 não mudou.

### 📌 PRÉ-REGISTRO — os papéis colados no setor e no Ibovespa batem a v3? Varredura barata (13/12/2026)

**Escrito ANTES de rodar.** Ideia do usuário: medir a correlação de cada papel com o seu setor e com
o Ibovespa, e testar, entre os papéis de correlação forte, os dias em que eles se afastam da média.
Motivo: no teste "contra o mercado" (11/11/2026, acima) tirar o mercado da conta tirou junto o sinal;
se o sinal da v3 vem das quedas do mercado, os papéis colados nele deveriam carregá-lo. **Versão
barata, por decisão do usuário: procurar indício poupando processamento; aprofundar só se houver.**
Roteiros em `estudos/colados/`.

- **Papéis:** a lista líquida (sem fundos de índice), período `max`, baixada de novo hoje; a mesma
  limpeza de sempre (trecho parado, cabeça anterior à listagem) e a peneira por divisão. Divisões:
  as cinco de `config.SETUP_DIVISOES`, treino acumulado, embargo igual ao horizonte.
- **A régua é a da v3, sem mudança:** nove janelas, cortes de 2,5% e 5% do treino de cada divisão,
  horizontes de 20 e 45 pregões, desfecho "não caiu" (retorno positivo), contado por dia.
- **Setor:** a classificação de hoje (`src/output/setores.csv`). O índice do setor é a média de peso
  igual dos retornos diários dos **outros** papéis do setor (sem o próprio), com dois ou mais
  disponíveis no dia. Setores com menos de três papéis e "Diversos" ficam sem índice de setor.
- **Correlação:** dos retornos diários do papel com os do Ibovespa e com os do índice do setor,
  **só no treino** de cada divisão. "Forte" = o **terço mais correlacionado** entre os papéis daquela
  divisão (decisão do usuário: posição relativa).
- **Excesso de um grupo:** para cada dia de faixa do grupo, "não caiu" menos a taxa-base do próprio
  papel naquela divisão; média por dia, e depois média das nove janelas.
- **Os dois casos (decisão do usuário):**
  - **(a) colado no fundo:** papel do terço forte, no próprio corte da v3, onde quer que esteja a
    referência.
  - **(b) colado que se descolou:** o mesmo, mas só nos dias em que a referência (setor ou
    Ibovespa) **não** está no fundo, isto é, acima do corte de 30% do próprio treino, na mesma janela.
- **Estatística principal:** excesso do grupo filtrado **menos** excesso da v3 com todos os papéis.
  **16 testes** (2 casos × 2 referências × 2 cortes × 2 horizontes), com desconto pelo máximo
  padronizado das 16.
- **Acaso:** 200 séries (sementes 41000 a 41199) que mantêm o tamanho de cada movimento e sorteiam a
  direção, **uma moeda por data para todos os papéis e o Ibovespa**. Com a mesma moeda, a correlação
  entre os papéis se mantém, então o filtro escolhe quase os mesmos papéis nas séries sorteadas.
  Índice do setor, correlações e cortes refeitos em cada série.
- **Secundárias, sem desconto (pedido do usuário):** os mesmos 16, com "forte" definido por número
  fixo, correlação de **0,7** ou mais e de **0,85** ou mais. Descritivas: quantos papéis entram em
  cada grupo por divisão, dias e episódios de mercado (datas juntadas no calendário do Ibovespa).
- **Critério:** passa com valor-p com desconto abaixo de 0,05. **Indício** (para aprofundar): valor-p
  cru abaixo de 0,05 com o mesmo sinal em pelo menos quatro das cinco divisões.
- **Limite já sabido:** os papéis pesados compõem o Ibovespa, então parte da correlação deles com o
  índice é o papel medindo a si mesmo. No setor isso é evitado tirando o próprio papel.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** nenhum dos 16 passa o desconto. **(a)**
fica acima da v3, de +1 a +3 pontos com o Ibovespa e de 0 a +2 com o setor, com valor-p cru entre
0,10 e 0,40. **(b)** fica abaixo da v3 (de −1 a −5 pontos), repetindo o teste "contra o mercado".
Com 0,85 fixo, poucos papéis passam (menos de dez com o Ibovespa) e os números ficam instáveis.

### 📊 RESULTADO — os papéis colados (13/12/2026) — nenhum passa o desconto; INDÍCIO pelo critério, em 45 pregões, caso (a)

**Rodado depois do registro acima.** 95 papéis com divisão aprovada (fora AUAU3 e RAIZ4), Ibovespa
até 11/12/2026, 15 setores com índice, 200 séries sorteadas. Roteiros `estudos/colados/baixa.py`,
`colados.py` e `le.py`. Excesso em pontos sobre a taxa-base do papel; "v3" = todos os papéis.

**Principais (terço mais correlacionado), diferença contra a v3:**

| referência | caso | corte | horizonte | grupo | v3 | diferença | valor-p cru | com desconto | divisões (2006 → 2022) |
|---|---|---|---|---|---|---|---|---|---|
| Ibovespa | a | 2,5% | 20 | +6,0 | +4,0 | +2,0 | 0,114 | 0,507 | +7,3 +1,2 +0,9 +2,0 +0,0 |
| Ibovespa | a | 2,5% | 45 | +10,7 | +7,1 | **+3,7** | **0,030** | 0,214 | +12,3 +2,7 +1,9 +4,8 −0,1 |
| Ibovespa | a | 5% | 20 | +4,8 | +3,8 | +1,0 | 0,229 | 0,701 | +4,3 −0,0 −0,2 +1,3 −0,0 |
| Ibovespa | a | 5% | 45 | +8,6 | +6,0 | +2,6 | 0,065 | 0,279 | +6,7 +2,1 +0,6 +5,1 +0,6 |
| setor | a | 2,5% | 20 | +6,4 | +4,0 | +2,4 | 0,179 | 0,552 | +19,2 +13,8 −4,5 +3,7 −1,3 |
| setor | a | 2,5% | 45 | +11,5 | +7,1 | **+4,4** | **0,050** | 0,328 | +21,5 +12,6 −5,3 +8,2 +0,9 |
| setor | a | 5% | 20 | +5,9 | +3,8 | +2,2 | 0,134 | 0,493 | +14,3 +6,4 −3,0 +3,0 +1,0 |
| setor | a | 5% | 45 | +9,6 | +6,0 | **+3,6** | **0,045** | 0,303 | +13,8 +8,0 −4,2 +8,7 +1,3 |
| Ibovespa | b | 2,5% / 5% | 20 e 45 | −2,0 a −3,2 | | −5,9 a −10,2 | 0,93 a 0,995 | 1,000 | 2006 positiva; 2014 a 2022 negativas |
| setor | b | 2,5% / 5% | 20 e 45 | −3,4 a −17,2 | | −7,1 a −24,3 | 0,95 a 1,000 | 1,000 | 2010 positiva; as outras negativas |

**Veredito pelo critério registrado: nenhum dos 16 passa o desconto (o menor é 0,214). Há
INDÍCIO:** três testes do caso (a) em 45 pregões têm valor-p cru abaixo de 0,05 e o mesmo sinal em
quatro das cinco divisões (Ibovespa 2,5%; setor 2,5% e 5%).

**Leitura dos dados, sem síntese de regra:**
- No caso (a), a divisão mais recente (2022 em diante) fica perto de zero: −0,1 a +1,3 contra o
  Ibovespa e +0,9 a +1,3 contra o setor. O peso vem de 2006 (Ibovespa) e de 2006 e 2010 (setor).
- O caso (b) fica **abaixo da taxa-base** do papel, não só abaixo da v3. O teste era unilateral
  ("bate a v3"), então essa direção é descritiva. Ela repete, por outro caminho, o grupo "queda
  isolada" da amplitude (26/11/2026, acima), e o caso (a) se parece com a "queda larga".
- Secundária, 0,7 fixo: sem indício (valores-p crus de 0,12 a 0,45 no caso a). Secundária, 0,85
  fixo: **nenhum papel** chega a 0,85 com o Ibovespa em divisão nenhuma; com o setor, 1 ou 2 papéis
  só em 2018 e 2022.
- Papéis no terço forte por divisão: Ibovespa 6, 11, 18, 26, 32; setor 3, 6, 10, 17, 24. Episódios de
  mercado na média de 90, caso (a), 45 pregões: 22 a 24 (a v3 inteira tem 14 a 18, porque os dias
  dela se emendam mais).
- Terço forte com o Ibovespa em 2022 (correlação no treino): BBDC4 0,80, ITUB4 0,77, PETR3 0,72,
  BBDC3, PETR4 e BBAS3 0,71, e mais 26 papéis entre 0,59 e 0,69.

**A previsão do assistente:** acertou que nenhum passa o desconto, a direção do caso (b) e o 0,85
quase vazio. Errou o tamanho: o caso (a) com o setor ficou entre +2,2 e +4,4 (previ 0 a +2), os
valores-p crus em 45 pregões ficaram entre 0,030 e 0,065 (previ 0,10 a 0,40), e o caso (b) ficou
entre −6 e −24 (previ −1 a −5).

### 📌 PRÉ-REGISTRO — o colado que se descolou como sinal de venda: aprofundamento do caso (b) (13/12/2026)

**Escrito ANTES de rodar.** Pedido do usuário: o caso (b) é sinal para vender a descoberto, ou ao
menos protege de ficar comprado? O projeto não tem modelo para desmontar posição; se este servir,
vira candidato à v6. **Só a lista dos 95 papéis** (decisão do usuário). ⚠️ **A hipótese nasceu destes
dados** (a direção do caso b apareceu como descrição no resultado acima), então nada aqui confirma:
mede tamanho e desconto. A confirmação só pode vir do acompanhamento a partir de 14/12/2026.

- **Dados, régua, divisões, setor, correlação e "referência fora do fundo":** exatamente os do
  registro anterior (`estudos/colados/dados.pkl`, baixado em 13/12/2026). Roteiro novo
  `estudos/colados/vende.py`.
- **Grupo principal:** caso (b) com o terço **mais** colado. **Escada:** o mesmo caso (b) com o terço
  do meio e o terço **menos** colado.
- **Principal — proteção:** frequência de **"caiu"** (retorno menor ou igual a zero) nos dias do
  grupo menos a taxa de queda do próprio papel na divisão; média por dia, depois média das nove
  janelas. **8 testes** (2 referências × 2 cortes × 2 horizontes), desconto pelo máximo padronizado.
- **Secundárias, sem desconto:**
  - **Escada:** proteção do terço mais colado menos a do menos colado (cresce com a correlação?).
  - **Venda:** retorno médio em h pregões nos dias do grupo, menos o retorno médio do papel na
    divisão (valor-p do lado de baixo); e, descritivos, o retorno médio absoluto e a frequência
    absoluta de "caiu" (venda só faz sentido se ela passar de 50% e o retorno for negativo).
  - Por divisão; episódios de mercado; e a lista dos episódios (papel, datas, retorno) em planilha.
- **Acaso:** 200 séries, sementes 42000 a 42199, uma moeda por data para todos os papéis e o Ibovespa.
- **Critério:** a proteção passa com valor-p com desconto abaixo de 0,05 **e** o mesmo sinal em pelo
  menos quatro das cinco divisões. Para "venda", além disso: retorno médio absoluto negativo e
  "caiu" acima de 50% no mesmo teste.

**PREVISÃO DO ASSISTENTE, registrada antes do resultado:** a proteção passa o desconto com o setor
nos dois cortes em 45 pregões (de +10 a +17 pontos de "caiu"), e com o Ibovespa fica entre +3 e +6,
na fronteira. A escada sobe com a correlação. Como venda, só o setor no corte de 2,5% em 45 pregões
tem "caiu" acima de 50% e retorno médio negativo; o resto protege, mas não paga a venda.

### 📊 RESULTADO — o colado que se descolou (13/12/2026) — 1 de 8 passa, e serve para vender; hipótese nascida dos dados

**Rodado depois do registro acima**, 200 séries. Planilha `src/output/colado_descolado_resultado.xlsx`
(abas principais, episodios, dicionario); roteiros `estudos/colados/vende.py` e `le_vende.py`.
Proteção = "caiu" nos dias do grupo menos a taxa de queda do papel, em pontos (o acaso dá cerca de −2).

| referência | corte | h | proteção | valor-p cru | com desconto | divisões (2006 → 2022) | terços (menos → mais colado) | retorno médio | caiu |
|---|---|---|---|---|---|---|---|---|---|
| Ibovespa | 2,5% | 20 | +2,0 | 0,189 | 0,463 | −12,7 −13,5 +9,1 +7,7 +4,2 | −0,8 +5,2 +2,0 | −1,1% | 51% |
| Ibovespa | 2,5% | 45 | +3,1 | 0,114 | 0,299 | −16,9 −11,4 +21,8 +4,2 +2,7 | −3,7 +3,6 +3,1 | −3,4% | 52% |
| Ibovespa | 5% | 20 | +2,2 | 0,090 | 0,308 | −13,0 −8,0 +7,7 +8,4 +2,7 | −2,3 +2,6 +2,2 | −0,5% | 51% |
| Ibovespa | 5% | 45 | +3,2 | 0,045 | 0,149 | −9,7 −5,4 +17,2 +7,7 +1,5 | −1,5 +2,0 +3,2 | −2,2% | 52% |
| setor | 2,5% | 20 | +10,5 | 0,015 | 0,080 | +10,4 −40,3 +24,5 +31,3 +12,7 | −3,0 +5,1 +10,5 | −7,3% | 60% |
| **setor** | **2,5%** | **45** | **+17,2** | **0,005** | **0,010** | +46,7 −20,7 +34,6 +39,6 +15,4 | −6,5 +5,6 +17,2 | **−15,0%** | **65%** |
| setor | 5% | 20 | +3,4 | 0,134 | 0,378 | +9,6 −31,8 +21,6 +28,0 +3,7 | −0,2 +2,1 +3,4 | −3,5% | 53% |
| setor | 5% | 45 | +8,7 | 0,015 | 0,060 | +33,8 −18,7 +25,3 +38,7 +7,9 | −4,0 +2,3 +8,7 | −7,9% | 57% |

**Veredito pelo critério registrado:** **um** dos oito passa — setor, corte de 2,5%, 45 pregões
(desconto 0,010, quatro de cinco divisões) — e atende também ao critério de venda (retorno médio
−15,0%, "caiu" em 65% dos dias). O setor no corte de 5% em 45 pregões fica na fronteira (0,060).
Contra o Ibovespa, nenhum.

**Secundárias:** a escada sobe do terço menos colado para o mais colado nos quatro testes do setor
(valor-p de 0,005 a 0,224; em 45 pregões, 0,005 e 0,020); com o Ibovespa, fraca (0,07 a 0,25). O
retorno do grupo abaixo do retorno do próprio papel tem valor-p entre 0,005 e 0,020 nos **oito**.
Com o Ibovespa, as divisões de 2006 e 2010 são negativas e as de 2014 em diante, positivas; com o
setor, a de 2010 é a negativa.

**Onde o resultado se apoia (aba episodios, média de 90, setor 2,5% 45 pregões):** 15 episódios
papel a papel. Os que caíram são poucos e longos: GOAU4 em 2015 (dois, 26 e 8 dias, −56% e −36%),
PETR3 e PETR4 em fevereiro e março de 2020 (−32% e −30%), TEND3 em 2022 (42 dias, −39%) e CSNA3 em
2026 (10 dias, −3%). Os que subiram são de 1 a 4 dias (PETR3 2010, SANB11, BBDC3 e BBDC4 2022,
PETR3 e PETR4 2025, USIM5 2025, ENGI11 2022). Como a medida conta dias, os episódios longos pesam mais.

**Furos encontrados ao ler os episódios (registrados antes de qualquer refação):**
- **Classes irmãs no índice do setor:** PETR3 e PETR4, BBDC3 e BBDC4 são a mesma empresa, e cada
  uma entra no índice do setor da outra. Isso infla a correlação "com o setor" e conta o mesmo
  episódio duas vezes. Antes de travar uma regra, o índice do setor de um papel deve excluir as
  classes da mesma empresa (os quatro primeiros caracteres do código).
- **Poucos eventos independentes:** cerca de cinco quedas sustentam o resultado.

**A previsão do assistente:** acertou que, como venda, só o setor no corte de 2,5% em 45 pregões
serviria, e que a escada sobe (no setor). Errou que o setor passaria nos dois cortes em 45 pregões
(o de 5% ficou em 0,060), e o Ibovespa ficou um pouco abaixo da faixa prevista (+2,0 a +3,2, previ
+3 a +6).

### 📌 PRÉ-REGISTRO — o colado que se descolou, sem classes irmãs: medida única com a regra travada (13/12/2026)

**Escrito ANTES de rodar. Aprovado pelo usuário ("Pode seguir").** Corrige o furo das classes irmãs
e mede **uma vez** a regra que passou, travada aqui:

- **Regra (candidata à v6):** papel do **terço mais correlacionado com o seu setor** (retornos
  diários, só no treino), abaixo do corte de **2,5%** da v3 na janela, com o índice do setor
  **acima** do corte de 30% do próprio treino; desfecho em **45 pregões**.
- **Correção:** o índice do setor de um papel exclui o próprio papel **e as classes da mesma
  empresa** (mesmos quatro primeiros caracteres do código); continua exigindo dois ou mais papéis
  de outras empresas no dia. Todo o resto como no registro anterior (dados de 13/12/2026, nove
  janelas, cinco divisões, peso por dia, média das janelas).
- **Acaso:** 200 séries novas, sementes 43000 a 43199. **Um teste só**, sem desconto.
- **Critério:** proteção (caiu menos a taxa de queda do papel) com valor-p abaixo de 0,05 e positiva
  em pelo menos quatro das cinco divisões; **venda**, além disso, retorno médio negativo e "caiu"
  acima de 50%. Os outros sete cortes, horizontes e referências saem na mesma execução, só como
  descrição.
- Continua sendo a mesma amostra em que a hipótese nasceu: passar aqui **não confirma**; autoriza a
  regra a ir para a observação.

**PREVISÃO DO ASSISTENTE:** passa, menor que antes: proteção entre +11 e +17 pontos, valor-p abaixo
de 0,02, retorno médio entre −8% e −15%, "caiu" entre 58% e 65%. PETR3 e PETR4 podem sair do terço
mais colado, porque sem a irmã a correlação delas com o setor cai.

### 📊 RESULTADO — o colado que se descolou, sem classes irmãs (13/12/2026) — ✅ PASSA, e serve para vender; mas com 12 episódios

**Rodado depois do registro acima**, 200 séries. Planilha `src/output/colado_descolado_sem_irmas_resultado.xlsx`
(abas principais, episodios, dicionario); `SEM_IRMAS=1` nos roteiros `vende.py` e `le_vende.py`.

**O teste único (setor, 2,5%, 45 pregões, terço mais colado):** proteção **+25,2 pontos** (acaso
−2,2), valor-p **0,005** (o real ficou acima das 200 séries; é o menor valor possível com 200),
divisões +46,7, −26,2, +34,2, +11,2, +21,8 (quatro de cinco); retorno médio **−16,3%**, "caiu" em
**72%** dos dias. **Passa pelo critério registrado, inclusive o de venda.**

**Descrição (os outros sete):** com o setor, os quatro passam do mesmo jeito (2,5% em 20 pregões:
+21,1, caiu 70%, retorno −7,9%; 5% em 20: +12,9, 61%, −4,3%; 5% em 45: +16,2, 63%, −9,3%), todos com
valor-p 0,005 e a divisão de 2010 negativa. A escada sobe nos quatro (terço menos colado de −0,9 a
−9,2; mais colado de +12,9 a +25,2). Com o Ibovespa, nada muda (+2,0 a +3,2, sem passar).

**Por que subiu em vez de cair:** sem a irmã, PETR3 e PETR4 saíram do terço mais colado ao setor
(levaram embora os episódios de 2010, 2020 e 2025, dois deles de alta) e BBAS3 entrou.

**⚠️ Onde se apoia (aba episodios, média de 90): 12 episódios papel a papel.**

| papel | início → fim | dias | retorno médio | caiu |
|---|---|---|---|---|
| BBAS3 | 16/12/2011 → 19/12/2011 | 2 | +23,0% | 0% |
| SANB11 | 03/11/2014 | 1 | +4,3% | 0% |
| GOAU4 | 18/05/2015 → 23/06/2015 | 26 | −56,3% | 100% |
| GOAU4 | 18/11/2015 → 04/12/2015 | 8 | −35,8% | 100% |
| SANB11 | 06/04/2017 → 13/04/2017 | 4 | +1,6% | 25% |
| TEND3 | 10/02/2022 → 24/05/2022 | 42 | −38,8% | 100% |
| ENGI11 | 24/06/2022 → 20/07/2022 | 9 | +12,7% | 0% |
| BBDC3 e BBDC4 | 09/11/2022 → 16/11/2022 | 5 e 5 | +4,0% e +1,7% | 0% |
| BBAS3 | 29/05/2025 → 06/08/2025 | 26 | −4,4% | 73% |
| USIM5 | 18/07/2025 | 1 | +14,8% | 0% |
| CSNA3 | 06/03/2026 → 07/04/2026 | 10 | −3,0% | 70% |

Contando **por episódio**, e não por dia, caíram 5 de 12 (42%), abaixo da taxa de queda de um dia
qualquer: os episódios **curtos** (1 a 9 dias) subiram, os **longos** (10 dias ou mais) caíram
todos. O resultado por dia é o que o protocolo mede desde o achado W, e o placebo é medido do mesmo
jeito; mas ele depende de três quedas longas (GOAU4 duas vezes em 2015 e TEND3 em 2022).

**A previsão do assistente errou:** previ proteção menor (+11 a +17) e ela subiu para +25,2.

### 📌 PRÉ-REGISTRO — réplica do colado que se descolou em papéis FORA da lista (13/12/2026)

**Escrito ANTES de rodar. Aprovado pelo usuário ("Pode seguir").** Os papéis de fora não
participaram do nascimento da hipótese: é uma réplica limpa nos papéis (não nas datas).

- **Universo de fora:** fonte pública de liquidez (Fundamentus, `resultado.php`, 13/12/2026), média de
  dois meses de R$ 1 milhão por dia ou mais; uma classe por empresa (a mais líquida); sem recibos de
  ações estrangeiras (códigos terminados em 32 a 39); sem empresas da lista. 93 candidatos; **57**
  passam a mesma limpeza e a peneira por divisão (papéis por divisão: 3, 9, 8, 44, 36). Setor da
  mesma fonte, uma página por papel. Roteiro `estudos/colados/baixa_fora.py`, dados em `dados_fora.pkl`.
- **Índice do setor:** média de peso igual dos retornos das **outras empresas** do setor, da lista e
  de fora juntas, sem classes irmãs, com duas ou mais no dia. Setores com três papéis ou mais no
  conjunto; "Diversos" fora.
- **Regra, a mesma travada:** terço mais correlacionado com o setor (só no treino), corte de 2,5% da
  v3, setor acima do corte de 30% do próprio treino, 45 pregões. **O terço é calculado entre os
  papéis de fora**, em cada divisão.
- **O teste único:** proteção ("caiu" menos a taxa de queda do papel) nos papéis de fora, contra 200
  séries (sementes 44000 a 44199; uma moeda por data para os 152 papéis e o Ibovespa).
- **Critério:** valor-p abaixo de 0,05 e positiva em pelo menos metade das divisões com dias (as de
  fora quase só têm 2018 e 2022); venda: além disso, retorno médio negativo e "caiu" acima de 50%.
- **Descrição, sem teste:** os outros cortes e horizontes; os 95 da lista com o índice do setor agora
  incluindo os papéis de fora; os dois juntos; episódios, com a duração, para ler "curto sobe, longo
  cai" com mais casos.

**PREVISÃO DO ASSISTENTE:** **não passa**. A proteção fica positiva mas menor que na lista (+5 a +15
pontos), com valor-p entre 0,05 e 0,30, porque os papéis de fora são menos líquidos e o terço é
escolhido entre poucos papéis antes de 2018. Os episódios longos continuam caindo mais que os curtos.

### 📊 RESULTADO — réplica fora da lista (13/12/2026) — ❌ não passa, mas quase sem casos: INCONCLUSIVA

**Rodado depois do registro acima**, 200 séries (a execução foi interrompida por falta de memória com
140 e retomada em primeiro plano). Planilha `src/output/colado_descolado_fora_resultado.xlsx`;
roteiros `estudos/colados/fora.py` e `le_fora.py`.

**O teste único (fora, 2,5%, 45 pregões):** proteção **+0,4 ponto** (acaso −5,6), valor-p **0,294**;
retorno médio −6,8%, "caiu" 55%. **Não passa.** Mas a amostra é quase vazia: mediana de **32
dias-papel** entre as janelas e, na média de 90, **um episódio só** (HBOR3, 2 dias, em 2018). Os
papéis de fora quase não produzem dias do caso (b) no terço mais colado. O teste não tem poder para
confirmar nem para derrubar.

**Descrição:**

| universo | corte / h | proteção | valor-p | retorno médio | caiu | dias-papel |
|---|---|---|---|---|---|---|
| fora | 2,5% / 20 | +0,2 | 0,308 | −3,5% | 56% | 31 |
| fora | 5% / 20 | +4,6 | 0,100 | −2,1% | 59% | 88 |
| fora | 5% / 45 | +5,7 | 0,085 | −3,1% | 59% | 99 |
| lista | 2,5% / 45 | +17,6 | 0,005 | −4,0% | 63% | 106 |
| lista | 5% / 45 | +11,1 | 0,005 | −1,1% | 57% | 277 |
| juntos | 2,5% / 45 | +15,2 | 0,005 | −4,7% | 62% | 140 |
| juntos | 5% / 45 | +8,9 | 0,005 | −1,2% | 57% | 359 |

- **A lista com o índice do setor ampliado** (agora com os papéis de fora) continua passando na
  proteção, mas o retorno médio da regra caiu de −16,3% para **−4,0%**: o tamanho da venda depende de
  como o setor é medido.
- **Juntar não aumentou os episódios de forma útil:** os de fora somam cerca de 30 dias-papel aos 106
  da lista.
- **Curto sobe, longo cai (média de 90, lista, 2,5%, 45 pregões):** 8 episódios curtos, nenhum caiu;
  4 longos, os 4 caíram. Em 5% e 45: 17 curtos (3 caíram) e 8 longos (4 caíram).

**A previsão do assistente:** acertou que não passa e a faixa do valor-p (0,294). Errou o tamanho
(+0,4, previ +5 a +15) e não previu que a amostra seria quase vazia.

### 🛠️ v3.2 NA TELA — "caiu sozinho, longe do setor" (13/12/2026, local, sem commit)

**Decisão do usuário:** o sinal não vira v6 (página própria); ele é um **reforço da v3**, porque todo
dia da regra já é um dia da faixa extrema, e para aquele papel a leitura se inverte. O rascunho da
v6 (`gerar_colados.py`, `template_colados.html`, `estudo/colados_*` lá; `exporta_v6.py` aqui) ficou
sem uso, à espera de decisão do usuário sobre apagar.

- **Aqui:** `estudos/colados/exporta_v32.py` grava lá `estudo/colados_v32.csv` (24 papéis do terço
  mais colado, as empresas pares de cada um e o corte de 30% do índice delas por média, história
  completa) e `PROVENIENCIA_COLADOS_V32.md`. É arquivo de refação periódica, como os da v4.
- **Lá:** `gerar_extremos.py` refaz o índice das pares com os preços que a v3 já baixa (conferido:
  o escore bate com o do laboratório até a quarta casa decimal), marca a linha com **"caiu sozinho"**
  na cor de alerta e a tira do título, dos cartões e do contador da aba. Glossário com a síntese
  ("caiu sozinho, costuma continuar caindo"; proteção, não venda) e nota de 13/12/2026 em
  `versoes.py`. 141 testes passam (7 novos). No pregão de 11/12/2026, nenhum papel caiu sozinho.
- **Correção do mesmo dia, pedida pelo usuário:** a marca sozinha perdeu a explicação que a v6
  carregava. A marca **"caiu sozinho"** passou a ser um link para a **tela da v6** (`colados.html`),
  subpágina da faixa extrema gravada todo dia por `gerar_extremos.py` (módulo `gerar_colados.py`):
  paleta de alerta (classe `tela-alerta`), quadro dos 72% sintetizado, "caiu sozinho (descolou)"
  explicado no glossário, colunas de histórico por papel retiradas (de 8 a 28 dias: ruído), a
  duração como "caindo sozinho desde" (data e pregões, informação e não regra) e "Quem é
  acompanhado" com **todos** os setores e o motivo de quem fica de fora (o corte do terço é 0,66,
  da lista inteira; elétricas 1 de 10, petróleo e varejo 0). O laboratório passou a exportar também
  `estudo/colados_correlacoes.csv`. 150 testes passam lá.

### 📌 PRÉ-REGISTRO — o colado que caiu sozinho, com os grupos do usuário e a lista pro (13/12/2026)

**Escrito ANTES de rodar. Aprovado pelo usuário ("Pode escrever o pré-registro e rodar").** O usuário
apontou que a classificação setorial da bolsa junta negócios diferentes (RAIL3 com as rodovias, EMBJ3
com a POMO4, VBBR3 com a Petrobras) e criou `src/entrada/tickers_liquidos_pro.xlsx`, a lista daqui
em diante: 134 papéis (a lista antiga sem JBSS3, mais RECV3 e 33 papéis da revisão de liquidez de
R$ 15 milhões por dia ou mais), com **grupo** (classificação do usuário), **controladora** e receita
dolarizada. A lista antiga fica como legado.

- **Dados:** baixados de novo em 13/12/2026 (`estudos/colados/baixa_pro.py`, `dados_pro.pkl`): 124 dos
  131 papéis com grupo passam a limpeza e a peneira por divisão (fora AUAU3, RAIZ4, PASS3, MDNE3,
  VTRU3, PINE4, TFCO4). Os três fundos de índice ficam de fora.
- **Índice do grupo:** média de peso igual dos retornos das **outras empresas do mesmo grupo**, sem o
  próprio papel, sem as classes da mesma empresa e **sem a controladora** (nos dois sentidos); duas
  ou mais no dia; grupo com menos de três empresas fica sem índice.
- **A regra, a mesma travada:** terço mais correlacionado com o grupo (correlação dos retornos
  diários só no treino de cada divisão, terço entre os papéis da divisão), corte de 2,5% da v3, índice
  do grupo acima do corte de 30% do próprio treino, **45 pregões**. Nove janelas, cinco divisões,
  peso por dia, média das janelas.
- **O teste único:** proteção ("caiu" menos a taxa de queda do papel na divisão) contra 200 séries
  sorteadas (sementes 45000 a 45199, uma moeda por data para todos os papéis e o Ibovespa).
- **Critério:** valor-p abaixo de 0,05 e positiva em pelo menos quatro das cinco divisões com dias;
  **venda**, além disso, retorno médio negativo e "caiu" acima de 50%.
- **Descrição, sem teste:** os outros três pares de corte e horizonte; os terços do meio e menos
  colado; por divisão; a lista dos episódios (média de 90) com a duração.
- **Não é réplica:** a hipótese nasceu na lista antiga, que está quase toda aqui dentro, e boa parte
  dos 33 papéis novos estava na réplica "fora da lista". É a mesma pergunta numa amostra maior e com
  grupos melhores.

**PREVISÃO DO ASSISTENTE:** passa, menor que na lista antiga. Proteção entre +10 e +20 pontos (era
+25,2), valor-p abaixo de 0,05, "caiu" entre 60% e 70%, retorno médio entre −5% e −12%, e mais
episódios (de 15 a 25, contra 12). A exclusão da controladora tira força da siderurgia (GOAU4 deixa de
estar no índice da GGBR4), mas os grupos mais coerentes (vestuário, locação) acrescentam casos.

### 📊 RESULTADO — o colado que caiu sozinho, grupos do usuário e lista pro (13/12/2026) — ✅ PASSA, e serve para vender

**Rodado depois do registro acima**, 200 séries, em primeiro plano. Planilha
`src/output/colado_grupos_pro_resultado.xlsx` (principais, episodios, dicionario); roteiros
`estudos/colados/baixa_pro.py`, `correlacoes_pro.py`, `vende_pro.py` e `le_pro.py`.

**O teste único (2,5%, 45 pregões, terço mais colado ao grupo):** proteção **+18,9 pontos** (acaso
−2,6), valor-p **0,005** (o real acima das 200 séries); divisões +18,8, −30,3, +31,8, +13,9, +15,0
(quatro de cinco); retorno médio **−11,3%**, "caiu" em **68%** dos dias; **19 episódios** (eram 12).
**Passa pelo critério registrado, inclusive o de venda.**

| corte / horizonte | proteção | valor-p | terços (menos → mais colado) | retorno médio | caiu | dias-papel |
|---|---|---|---|---|---|---|
| 2,5% / 20 | +15,5 | 0,005 | +0,8 · +6,1 · +15,5 | −5,9% | 66% | 172 |
| **2,5% / 45** | **+18,9** | **0,005** | −0,7 · −2,5 · +18,9 | **−11,3%** | **68%** | 172 |
| 5% / 20 | +8,2 | 0,010 | +0,3 · +3,4 · +8,2 | −3,0% | 59% | 410 |
| 5% / 45 | +11,2 | 0,005 | −0,4 · +1,1 · +11,2 | −5,9% | 61% | 416 |

- O sinal continua só no terço mais colado; os outros dois ficam perto de zero.
- A divisão de 2010 segue negativa em todos (−30 a −39).
- **Curto sobe, longo cai** (média de 90, 2,5%, 45 pregões): 12 episódios curtos, 2 caíram; 7 longos,
  6 caíram. Episódios novos em relação à lista antiga: MOTV3 2018 (22 dias, −10,6%), COGN3 2020
  (1 dia, −48%), MOVI3 2022 (11 dias, −22%), YDUQ3 2022 e 2023, ECOR3 2022 e 2024, MRVE3 2025.

**A previsão do assistente acertou todas as faixas:** proteção +10 a +20 (deu +18,9), valor-p abaixo
de 0,05, "caiu" de 60% a 70% (68%), retorno médio de −5% a −12% (−11,3%), episódios de 15 a 25 (19).

**Continua não sendo confirmação:** é a mesma pergunta numa amostra maior que contém a amostra onde a
hipótese nasceu. A confirmação limpa segue sendo o acompanhamento na tela.

**PRODUÇÃO — a lista pro na v3 (13/12/2026, local, sem commit).** Decisão do usuário: a v3 inteira passa
a medir `src/entrada/tickers_liquidos_pro.xlsx` (`rank_protecao.ARQUIVO_TICKERS`). Medida local: 129
papéis com corte, 97 com medida, em menos de 2 minutos; no pregão de 11/12/2026, 31 papéis na faixa
extrema (eram 22) e 8 destaques. `exporta_v32.py` passou a usar os grupos do usuário e a controladora:
38 papéis acompanhados (corte de 0,63). Textos das telas com os números novos (68%, 49%, 19 casos);
nota de 13/12/2026 em `versoes.py`. Fica pendente: os limiares da amplitude (v3.1) foram medidos com 70
papéis; como são fração dos outros papéis, continuam aplicáveis, mas não foram refeitos.

### 📌 REGISTRO — fase 3, etapa descritiva: as empresas dolarizadas nos preços (13/12/2026)

**Escrito ANTES de rodar. Pedido do usuário ("pode seguir com a fase 3").** Ideia do usuário: separar
as empresas com receita em dólar das de consumo interno, "quase um BOVA11 de dolarizadas contra
domésticas". A classificação é a coluna `receita_dolarizada` da lista pro, revista pelo usuário: 20
"sim", 14 "parcial", 97 "não". **Etapa descritiva, sem placebo e sem valor-p:** não decide nada, só diz
se a classificação aparece nos preços e se vale desenhar um teste. Roteiro `estudos/dolar/`.

- **Dados:** `dados_pro.pkl` (13/12/2026) e a cotação do dólar em reais (`BRL=X`, baixada hoje, desde
  2003). **Retornos semanais** (sexta a sexta), porque o dólar e a bolsa fecham em horários diferentes
  e o retorno diário mistura dias.
- **Por papel:** (1) correlação com o dólar; (2) **sensibilidade ao dólar além do mercado**: o
  coeficiente do dólar numa regressão do retorno do papel no retorno do Ibovespa e no do dólar. Na
  história toda e de 2022 em diante.
- **Por classe:** a mediana de cada medida em "sim", "parcial" e "não"; e os papéis que destoam (um
  "sim" com sensibilidade negativa, um "não" acima da mediana dos "sim").
- **Dois índices de peso igual:** dolarizadas ("sim") e domésticas ("não"). A correlação entre eles, de
  cada um com o dólar e com o Ibovespa, por época; e a sensibilidade da diferença entre os dois ao
  dólar.
- **Colado à classe:** a correlação de cada papel com o índice da própria classe, sem ele, sem classes
  irmãs e sem a controladora. Descritivo, para uma eventual regra como a da v3.2.
- **Saída:** `src/output/dolar_descritivo.xlsx`, com aba de dicionário.

**PREVISÃO DO ASSISTENTE:** a classificação aparece nos preços. Sensibilidade ao dólar além do mercado
com mediana entre +0,3 e +0,5 nos "sim", entre −0,1 e −0,3 nos "não", e os "parcial" no meio; dois a
cinco papéis destoando em cada ponta. Correlação semanal entre os índices de dolarizadas e domésticas
entre 0,5 e 0,7, menor nas épocas de dólar disparando (2008, 2015, 2020).

### 📊 DADOS — fase 3, etapa descritiva (13/12/2026)

**Rodado depois do registro acima.** Planilha `src/output/dolar_descritivo.xlsx` (por_papel,
por_classe, epocas, dicionario); roteiro `estudos/dolar/dolar.py`. Retornos semanais, 2004 a 2026.

| classe | papéis | correlação com o dólar | sensibilidade ao dólar além do mercado | idem, 2022 em diante | colado à classe |
|---|---|---|---|---|---|
| sim | 20 | −0,22 | **+0,06** | +0,09 | 0,36 |
| parcial | 13 | −0,24 | −0,12 | +0,02 | 0,41 |
| não | 91 | −0,34 | **−0,19** | −0,09 | 0,61 |

- **A ordem aparece, o tamanho é pequeno.** Todas as classes têm correlação negativa com o dólar (a
  bolsa inteira cai quando o dólar sobe); descontado o Ibovespa, os "sim" ficam perto de zero e os
  "não" negativos.
- **Dentro dos "sim", dois comportamentos opostos.** Celulose e minério da Vale sobem com o dólar
  (SUZB3 +0,68, KLBN11 +0,44, VALE3 +0,32, BRAP4 +0,28, GGBR4 +0,22, MBRF3 +0,20). As **produtoras de
  petróleo e de grãos** vão ao contrário (RECV3 −0,34, TASA4 −0,31, SLCE3 −0,24, CMIN3 −0,21, PRIO3 e
  BRAV3 −0,17, PETR4 −0,04): quando o petróleo ou o grão sobe, o real tende a se valorizar, e o preço da
  commodity pesa mais que a moeda da receita.
- **Os "não" mais negativos** são locação, educação, turismo e incorporação (MOVI3 −0,71, MILS3 −0,61,
  COGN3 −0,55, ANIM3 −0,54, CVCB3 −0,53, ECOR3 −0,52). Destoam para cima: PCAR3 +0,46, GMAT3 +0,18,
  USIM5, VIVT3, XPBR31 e CPFE3 (de +0,06 a +0,09). ROXO34 ("parcial") dá +0,51: o recibo é cotado em
  dólar.
- **Os dois índices** (dolarizadas e domésticas): correlação semanal de 0,58 na história toda, de
  0,44 (2004–2007) a **0,91 (2008–2009)**. A diferença entre eles sobe com o dólar em todas as épocas
  (+0,21 a +0,50) menos 2008–2009 (−0,13), quando tudo caiu junto.

**A previsão do assistente:** acertou a ordem das classes, a mediana dos "não" (−0,19) e a correlação
entre os índices (0,58). Errou o tamanho dos "sim" (+0,06, previ +0,3 a +0,5), porque não previu que
petróleo e grãos andam contra o dólar, e errou a direção das épocas: em 2008 a correlação entre os
índices **subiu** (0,91), em vez de cair.

### 📌 PRÉ-REGISTRO — fase 3, teste: o dólar disparando muda a leitura da v3? (13/12/2026)

**Escrito ANTES de rodar. Escolha do usuário: o caminho de menor custo, com a classificação como
está** (`receita_dolarizada` da lista pro: 20 "sim", 91 "não" com dados; os 13 "parcial" ficam só na
descrição).

- **Dados:** `dados_pro.pkl` (124 papéis) e o dólar em reais (`estudos/dolar/brl_20261213.pkl`), no
  calendário do Ibovespa, lacunas preenchidas com o dia anterior.
- **A régua da v3, sem mudança:** nove janelas, cortes de 2,5% e 5% do treino de cada divisão,
  horizontes de 20 e 45 pregões, desfecho "não caiu" contado por dia, menos a taxa-base do papel na
  divisão; média das nove janelas.
- **Dólar disparando:** o escore do dólar (a mesma régua: distância à média dividida pelo desvio
  móvel dela) na mesma janela, **acima do corte de 80% do próprio treino** da divisão.
- **Estatísticas (duas por corte e horizonte, 8 no total):** S1 = excesso dos "não" na faixa com o
  dólar disparando **menos** excesso dos "não" na faixa nos outros dias; S2 = o mesmo para os "sim".
  **Valor-p bilateral** (a direção não foi prevista com segurança): fração das séries sorteadas com
  afastamento da média do acaso igual ou maior, em valor absoluto. Desconto pelo máximo padronizado
  absoluto das 8.
- **Acaso:** 200 séries, sementes 46000 a 46199, **uma moeda por data para os papéis, o Ibovespa e o
  dólar** (a relação entre a bolsa e o dólar se mantém; some só a memória de direção).
- **Critério:** passa com valor-p com desconto abaixo de 0,05. **Indício:** valor-p cru abaixo de 0,05
  com o mesmo sinal em pelo menos quatro das cinco divisões.
- **Descrição:** o excesso de cada grupo (sim, parcial, não; dólar disparando ou não), dias e
  episódios.

**PREVISÃO DO ASSISTENTE:** nos domésticos, a faixa com o dólar disparando lê **melhor** que nos
outros dias (S1 entre +3 e +8 pontos), porque a queda vem do mercado inteiro e tende a voltar, como a
queda larga da v3.1. Nas dolarizadas, **pior** (S2 entre −3 e −10): cair com o dólar a favor é
problema da empresa. Nenhum dos 8 passa o desconto; no máximo um indício nos domésticos em 45 pregões.

### 📊 RESULTADO — fase 3, teste do dólar disparando (13/12/2026) — ❌ não passa, sem indício

**Rodado depois do registro acima**, 200 séries (cerca de 13 minutos). Roteiro
`estudos/dolar/dolar_v3.py`. A divisão de 2006 ficou sem medida: o dólar só tem dados desde dezembro
de 2003, e o escore dele não tem treino bastante antes de 2006. Valem as quatro divisões seguintes.

| estatística | corte / h | faixa com dólar disparando | nos outros dias | diferença | valor-p | com desconto | divisões (2010 → 2022) |
|---|---|---|---|---|---|---|---|
| S1 (não) | 2,5% / 20 | +4,7 | +3,1 | +1,7 | 0,821 | 1,000 | +16,1 −6,6 +1,7 +5,8 |
| S1 (não) | 2,5% / 45 | +10,7 | +6,1 | +4,6 | 0,498 | 0,920 | +27,8 −0,2 +10,2 −0,6 |
| S1 (não) | 5% / 20 | +3,8 | +4,3 | −0,5 | 0,900 | 1,000 | +14,8 −5,4 +0,6 +2,2 |
| S1 (não) | 5% / 45 | +9,7 | +5,3 | +4,4 | 0,473 | 0,896 | +21,6 −1,1 +10,0 +2,3 |
| S2 (sim) | 2,5% / 20 | +8,8 | +4,8 | +4,0 | 0,736 | 1,000 | +18,1 −1,3 −13,4 +17,5 |
| S2 (sim) | 2,5% / 45 | +10,9 | +0,0 | +10,9 | 0,259 | 0,647 | +38,9 +3,8 +5,9 +13,3 |
| S2 (sim) | 5% / 20 | +7,4 | +4,9 | +2,6 | 0,731 | 1,000 | +19,5 −8,5 −6,7 +14,6 |
| S2 (sim) | 5% / 45 | +8,6 | +0,5 | +8,1 | 0,264 | 0,672 | +33,4 −3,4 +8,2 +9,8 |

**Veredito pelo critério registrado: nenhum passa (o menor valor-p com desconto é 0,647) e não há
indício (nenhum valor-p cru abaixo de 0,05).** O dólar disparando não muda a leitura da faixa extrema
de forma que se separe do acaso, nem nos domésticos nem nas dolarizadas.

**Descrição, sem teste:** a maior parte dos dias de faixa extrema coincide com o dólar disparando (nos
domésticos, cerca de dois terços dos dias); as diferenças grandes vêm da divisão de 2010 (+15 a +39). Os
"parcial" ficam iguais nos dois estados.

**A previsão do assistente:** acertou que nada passaria e o tamanho nos domésticos em 45 pregões (+4,4
e +4,6, previ +3 a +8). **Errou a direção nas dolarizadas:** previ pior com o dólar a favor, e elas
leram melhor (+8,1 e +10,9 em 45 pregões, sem passar no acaso).

### 🗂️ A FILA REORGANIZADA DEPOIS DA v6 (14/12/2026)

**Combinada com o usuário.** O que funcionou até aqui fala do **contexto da queda** (quantos caíram
junto, se caiu com o grupo ou sozinho, quanto tempo durou); falharam os modelos flexíveis, a razão
contra o índice e o dólar. A fila de 25/11/2026 e as notas do usuário (`minhas_notas/ideias.md`) ficam
reorganizadas assim, uma frente por vez:

- **Bloco A, o formato da queda (primeiro):** (1) a duração na faixa, a velocidade da queda e a
  combinação de médias curtas e longas, num estudo só, "o formato da queda" — a ideia do usuário de
  ler as médias combinadas, e não somadas, cobre os três; (2) **sair da faixa como gatilho** (ideia 6 da
  fila), logo depois.
- **Bloco B, o grupo:** o espelho do "caiu sozinho" (o grupo caiu e o colado não); quem puxa o grupo
  (o mais colado cai e os pares seguem?); comprado no que caiu com o grupo e vendido no que caiu
  sozinho (versão nova da ideia 8 da fila e da ideia 3 das notas).
- **Bloco C, contexto de mercado:** volume na queda (ideia 3 da fila), a média de 200 do Ibovespa
  como regime (ideia 7), o S&P 500 no fundo (o que sobrou da ideia 2).
- **Fora por ora:** Thompson Sampling e UCB (ideia 4 das notas) é ferramenta da fase de observação, um
  radar de qual sinal está acertando, e não teste; regressão logística para o dia seguinte com dezenas
  de colunas (ideia 5 das notas) repete o que os sete modelos de 01/12 já mostraram; agrupar suportes e
  resistências (ideia 2 das notas) sai do universo das médias.

### 📌 PRÉ-REGISTRO — o formato da queda: médias curtas contra longas, duração e velocidade (14/12/2026)

**Escrito ANTES de rodar. Aprovado pelo usuário ("Concordo").** Ideia do usuário: as médias **combinadas**
(uma curta com uma longa) dizem mais que as médias somadas, e casam com a duração e a velocidade da
queda. O 20+200 do estudo das médias duas a duas foi só exemplo: **não** é escolhido por ter vencido lá.
Roteiro `estudos/formato/`.

- **Dados:** `estudos/colados/dados_pro.pkl` (lista pro, 124 papéis, baixada em 13/12/2026; o último
  pregão, 11/12, é o mesmo de hoje).
- **A régua da v3, sem mudança:** nove janelas, cortes de 2,5% e 5% do treino de cada divisão,
  horizontes de 20 e 45 pregões, cinco divisões, "não caiu" por dia menos a taxa-base do papel na
  divisão, média das nove janelas.
- **O formato (principal), por blocos fixados pela lógica:** **curtas** = média dos escores nas janelas
  de 5, 10, 20 e 30; **longas** = média nas de 90, 130 e 200 (as de 45 e 60 ficam fora, no meio).
  Índice de formato D = curtas − longas: D muito negativo é **queda nova** (curtas fundas, longas rasas);
  D perto de zero ou positivo é **queda velha** (as longas tão fundas quanto as curtas).
- **A separação:** em cada papel e divisão, a mediana de D **nos dias de faixa do treino**; nos dias de
  faixa do teste, D abaixo dela é "nova", acima é "velha".
- **Estatística principal:** excesso dos dias "nova" **menos** excesso dos dias "velha". **4 testes** (2
  cortes × 2 horizontes), **valor-p bilateral**, desconto pelo máximo padronizado absoluto dos 4.
- **Secundárias, com valor-p cru e desconto só dentro de cada família:**
  - **duração:** pregões seguidos na faixa, naquela janela, até o dia; mediana do treino; "curta" menos
    "longa" (4 testes);
  - **velocidade:** retorno dos últimos 10 pregões; mediana do treino; "rápida" (queda maior) menos
    "lenta" (4 testes);
  - **os seis pares** de 20, 50, 90 e 200 (D do par = escore da curta − escore da longa), com a mesma
    separação (24 testes, desconto entre os 24).
  - Descrição: a correlação, nos dias de faixa, entre D, a duração e a velocidade (o formato já carrega
    as outras duas?).
- **Acaso:** 200 séries, sementes 47000 a 47199, uma moeda por data para todos os papéis.
- **Critério:** passa com valor-p com desconto abaixo de 0,05. **Indício:** valor-p cru abaixo de 0,05
  com o mesmo sinal em pelo menos quatro das cinco divisões.

**PREVISÃO DO ASSISTENTE:** a queda **nova** lê melhor que a velha, de +3 a +8 pontos em 45 pregões, com
valor-p com desconto entre 0,05 e 0,20 (na fronteira, sem passar). A duração curta lê melhor que a longa
(+2 a +6) e a queda rápida melhor que a lenta (+2 a +6), sem passar. D, duração e velocidade têm
correlação de 0,4 a 0,7 entre si nos dias de faixa: o formato carrega boa parte das outras duas. Os
pares ficam parecidos com os blocos, nenhum passa o desconto entre os 24.

### 📊 RESULTADO — o formato da queda (14/12/2026) — ✅ 1 de 4 passa, na direção CONTRÁRIA à prevista: a queda velha lê melhor

**Rodado depois do registro acima**, 200 séries, em primeiro plano. Planilha
`src/output/formato_da_queda_resultado.xlsx` (resultados, correlacao, dicionario); roteiros
`estudos/formato/formato.py` e `le_formato.py`. Excesso = "não caiu" menos a taxa-base, em pontos.

**Principal — o formato (blocos curtas 5–30 contra longas 90–200):**

| corte / h | queda nova | queda velha | nova − velha | acaso | valor-p | com desconto | divisões (2006 → 2022) |
|---|---|---|---|---|---|---|---|
| 2,5% / 20 | +3,2 | +6,0 | −2,8 | −2,5 | 0,891 | 1,000 | +6,2 +3,3 −6,7 −7,8 +0,6 |
| 2,5% / 45 | +4,2 | +11,9 | −7,7 | −3,3 | 0,060 | 0,169 | +7,7 −6,2 −11,0 −13,6 −3,7 |
| 5% / 20 | +1,9 | +5,6 | −3,7 | −2,2 | 0,423 | 0,726 | +6,2 +0,7 −5,8 −8,7 −1,7 |
| **5% / 45** | **+2,0** | **+10,1** | **−8,1** | −3,1 | **0,015** | **0,030** | +4,5 −9,7 −9,9 −14,0 −4,4 |

**Veredito pelo critério registrado: um dos quatro passa (5%, 45 pregões, desconto 0,030, quatro de
cinco divisões com o mesmo sinal)**, e o de 2,5% em 45 pregões fica perto (cru 0,060). **A direção é a
oposta da prevista:** a **queda velha** (as médias longas tão fundas quanto as curtas) lê melhor que a
queda nova, e o lado novo quase não tem excesso (+2 a +4). O acaso também pende para o mesmo lado
(cerca de −3 pontos, efeito mecânico da separação); o real fica cerca de 5 pontos além dele. A
divisão de 2006 é a única ao contrário.

**Secundárias:**
- **Duração:** a curta lê **pior** que a longa em todos (−2,7 a −4,5; cru de 0,06 a 0,20; desconto de
  0,095 a 0,348), com quatro ou cinco divisões no mesmo sinal. Mesma direção do formato, sem passar.
- **Velocidade:** nada (−1,0 a +1,4; cru de 0,39 a 0,78).
- **Os seis pares:** todos na direção do formato em 45 pregões (−1,4 a −6,6), nenhum passa o desconto
  entre os 24 (o menor é 0,393, par 20–90 no corte de 5%). Os blocos ficaram mais fortes que qualquer
  par.
- **Correlação de postos nos dias de faixa** (8.596 dias): formato e duração 0,58; formato e velocidade
  0,48; duração e velocidade 0,19. O formato carrega parte das duas.

**Leitura dos dados, sem síntese de regra:** dentro da faixa extrema da v3, o excesso mora quase todo
nas quedas antigas; a queda recente e abrupta (as médias curtas muito mais fundas que as longas) fica
perto da taxa-base. Isso **não** contradiz o "caiu sozinho" (lá os episódios longos caíram), porque
são populações diferentes: lá, um papel colado caindo sem o grupo; aqui, todos os papéis da faixa.

**A previsão do assistente errou a direção** (previ a queda nova melhor, +3 a +8) e acertou que a
velocidade não passaria, que os pares não passariam o desconto e a faixa da correlação (0,4 a 0,7:
deu 0,58 e 0,48).

### 📌 PRÉ-REGISTRO — sair da faixa como gatilho (14/12/2026)

**Escrito ANTES de rodar. Pedido do usuário ("pode seguir com sair da faixa").** Ideia 6 da fila: em
vez de entrar quando o papel está na faixa extrema, entrar quando ele **sai** dela. Roteiro
`estudos/formato/saida.py`.

- **Dados e régua:** os mesmos do formato da queda (lista pro, 124 papéis; nove janelas; cortes de
  2,5% e 5% do treino de cada divisão; horizontes de 20 e 45 pregões; cinco divisões; "não caiu" por
  dia menos a taxa-base do papel na divisão; média das nove janelas).
- **Dia de saída:** na janela, o papel estava na faixa no pregão anterior (escore no corte ou abaixo)
  e hoje fechou acima do corte. **Dias da faixa:** os de hoje da v3 (escore no corte ou abaixo).
- **Estatística principal:** excesso dos dias de saída **menos** excesso dos dias da faixa. **4 testes**
  (2 cortes × 2 horizontes), **valor-p bilateral**, desconto pelo máximo padronizado absoluto dos 4.
- **Secundárias, com valor-p cru e desconto dentro de cada família de 4:**
  - o excesso dos dias de saída sozinho (a saída bate o acaso?);
  - a **zona de saída**: os 5 pregões a partir da saída, enquanto o papel não volta à faixa, menos os
    dias da faixa (mais dias que o dia exato);
  - **saída depois de uma estadia longa contra curta:** a duração na faixa até a véspera da saída,
    separada pela mediana dos dias de saída do treino; longa menos curta (casa com o formato da queda).
- **Acaso:** 200 séries, sementes 48000 a 48199, uma moeda por data para todos os papéis.
- **Critério:** passa com valor-p com desconto abaixo de 0,05. **Indício:** valor-p cru abaixo de 0,05
  com o mesmo sinal em pelo menos quatro das cinco divisões.

**PREVISÃO DO ASSISTENTE:** a saída lê parecido com a faixa, de −2 a +4 pontos, sem passar: parte da
alta já aconteceu no dia da saída, e isso compensa o ganho de não pegar a faca caindo. A saída sozinha
fica acima da taxa-base (+4 a +9 em 45 pregões). A saída depois de estadia longa lê melhor que depois
de estadia curta (+3 a +8), na direção do formato da queda, sem passar o desconto.

### 📊 RESULTADO — sair da faixa como gatilho (14/12/2026) — ✅ 2 de 4 passam: esperar a saída lê PIOR

**Rodado depois do registro acima**, 200 séries, em primeiro plano. Roteiro `estudos/formato/saida.py`.
Excesso = "não caiu" menos a taxa-base, em pontos; dias são a mediana das nove janelas.

| corte / h | na faixa | no dia da saída | saída − faixa | valor-p | com desconto | divisões (2006 → 2022) |
|---|---|---|---|---|---|---|
| 2,5% / 20 | +4,2 | +1,4 | −2,8 | 0,085 | 0,134 | −6,4 −2,0 −1,6 −6,8 −0,6 |
| 2,5% / 45 | +7,8 | +4,6 | −3,2 | 0,085 | 0,184 | −3,9 −4,5 −5,4 −4,0 −0,9 |
| **5% / 20** | +3,9 | +0,4 | **−3,5** | **0,015** | **0,035** | −4,5 −3,8 −3,6 −5,7 −2,3 |
| **5% / 45** | +6,5 | +2,5 | **−4,1** | **0,020** | **0,035** | −1,4 −3,6 −5,7 −5,8 −3,1 |

**Veredito pelo critério registrado: dois dos quatro passam (corte de 5%, 20 e 45 pregões, desconto
0,035), os dois com as cinco divisões negativas.** No corte de 2,5% a direção é a mesma, sem passar.
**Esperar o papel sair da faixa lê pior do que entrar com ele dentro dela.** A saída é cerca de 1 em
cada 5 dias de faixa (1.646 contra 7.554 no corte de 2,5%).

**Secundárias:**
- **A saída sozinha** fica perto da taxa-base (+0,4 a +4,6; valor-p cru de 0,17 a 0,94): não bate o acaso.
- **A zona de saída** (5 pregões a partir da saída) repete o dia exato (−3,0 a −4,1; cru 0,025 e 0,030
  no corte de 5%, desconto 0,055; indício pelo critério).
- **Saída depois de estadia longa contra curta:** +0,4 a +4,1, sem passar (o melhor, 2,5% em 45
  pregões, cru 0,075). Na direção do formato da queda.

**Leitura dos dados, sem síntese de regra:** junto com o formato da queda, o excesso da v3 aparece
enquanto o papel está no fundo, sobretudo quando a queda é antiga; quando ele sai, a vantagem já ficou
para trás e o que sobra fica perto de um dia qualquer.

**A previsão do assistente:** errou que nada passaria (previ −2 a +4, sem passar; deu −2,8 a −4,1, com
dois passando). Acertou a saída sozinha acima da taxa-base no corte de 2,5% em 45 pregões (+4,6), errou
no de 5% (+2,5, previ +4 a +9). Acertou a direção da estadia longa e que ela não passaria.

**PRODUÇÃO — v3.3, queda velha ou nova (14/12/2026).** Desenho aprovado pelo usuário num modelo. Na
v3, cada linha ganhou a marca **queda velha** (verde) ou **queda nova** (cinza), que abre o verbete
dela no "Como ler"; a coluna **ajustada (muito tempo na faixa)** (a frequência do papel mais o
deslocamento do lado: cerca de +4 pontos na velha e −4 na nova), ao lado da ajustada pela amplitude,
que passou a se chamar **ajustada (amplitude)** (as duas não se somam); e o **ranking**: queda velha
antes da nova, depois mais médias no extremo, empate pelo código, "caiu sozinho" no fim — de
propósito, **não** pela frequência, que vem de poucos episódios. A página da faixa extrema ficou mais
larga (1.280 pixels) para a tabela caber. O que a tela lê vem de `estudos/formato/exporta_v33.py`:
`estudo/formato_medianas.csv` (a mediana do formato nos dias de faixa de cada papel, por corte) e
`estudo/formato_deslocamentos.csv`. Sem página própria: é uma leitura da v3, como a v3.1.
- **15/12/2026, explicação refeita a pedido do usuário.** A KLBN11 saiu "queda nova" com as nove médias
  no fundo, e o verbete dizia, errado, que na queda nova "as longas ainda não" estão no fundo. A regra
  é **relativa ao próprio papel**: queda nova quer dizer que as curtas estão mais fundas que as longas
  além do normal dele (KLBN11: 0,56 abaixo, contra 0,18 típico). Os verbetes foram reescritos e o
  "Como ler" ganhou o quadro **"o formato de hoje"**, com curtas, longas, diferença de hoje e
  diferença típica de cada destaque (`formato_detalhe`, `_formato_hoje_html`). Numa queda velha, as
  curtas muitas vezes já estão mais rasas que as longas (o papel repicou dentro de uma queda de meses).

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
| **U** | protocolo corrigido (apara da cabeça pré-listagem + qualidade por divisão) | **SUPERA os números de P, Q, R e S.** GGBR4 perde a divisão 2006-2010 e enfraquece (valor-p 0,0120 → **0,0220**); LREN3 vira papel pleno e sua permutação passa a valer; NATU3 e VALE3 intactos. O par de varejo separa: **empresa em dificuldade protege no curto e não no médio** |
| **V** | a taxa-base de papéis diferentes é comparável? | **Não.** Cada papel é medido numa janela de tempo distinta, porque nem toda época sobrevive à peneira. Só 13 dos 61 usam as cinco divisões; **6 usam uma só**, e nesses a validação encadeada não encadeou nada. Correção: as bordas do período medido passam a acompanhar todo número publicado |
| **T** | e num papel de setor sem relação (LREN3)? | **O nível sim, a forma não.** A regularidade "janela mais longa é melhor" era do par GGBR4-VALE3, não do fenômeno. Sobrevive aos três: **horizonte 45, janela ~57**. Dois furos achados: a permutação não vale em série heterogênea, e a peneira de qualidade é global |
| **S** | replica em outro papel (VALE3)? | **O fenômeno sim, o parâmetro não.** Forma da superfície igual e transferência nos dois sentidos; mas a correlação de postos janela a janela é ~0 e a faixa campeã é outra (h=10, janelas 131–143). Permutação corrigida = **0,0020** |

**⚠️ CORREÇÃO DE ENQUADRAMENTO (05/09/2026, do usuário):** **não existem "horizontes que
interessam"**. Eu vinha escrevendo que o gatilho vive em 45 e 90 pregões — isso era imposição minha,
herdada da tela, e não do usuário. O critério é **dado sólido de proteção**, em qualquer horizonte,
com uma única exclusão: **o horizonte de 1 pregão sai**, porque o sinal nasce no fechamento e a
execução só acontece na abertura seguinte — o retorno de um pregão é consumido pela própria entrada.
Por isso o setup **h=3 / janela 32 da NATU3** (79 episódios, 83,5% de proteção, limite inferior de
73,5% contra taxa-base de 49,2%) **interessa e é testável no mundo real**, ainda que o excesso seja
de 0,39%. Não filtrar por horizonte é o padrão daqui para a frente.

**Frase central da linha:** a média móvel aritmética prevê a **direção**, não a **magnitude**.

**Decisão de desenho que decorre do achado S:** nada de busca de setup por papel. Um setup
único para todos os papéis, escolhido por tamanho de amostra e pelo piso econômico — o
ranking dentro da grade é ruído, o nível é sinal.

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

### 🔑 ⚠️ SUPERADO PELO ACHADO U — Achado P — validação encadeada: a proteção atravessa as épocas, o excesso não (30/08/2026)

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

### 🔑 ⚠️ SUPERADO PELO ACHADO U — Achado Q — teste de permutação: o padrão sobrevive à correção pela busca (30/08/2026)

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

### 🔑 ⚠️ SUPERADO PELO ACHADO U — Achado R — a lista de gatilhos: duas faixas sobrevivem ao piso econômico (30/08/2026)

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

### 🔑 ⚠️ SUPERADO PELO ACHADO U — Achado S — VALE3: o fenômeno replica, o parâmetro não (05/09/2026)

Repetição integral do protocolo dos achados O a R num segundo papel, sem nenhuma poda: 198 janelas
× 7 horizontes, validação encadeada de cinco divisões, treino móvel e teste de permutação nos dois
níveis. Artefatos: `setup_por_papel_VALE3.xlsx`, `permutacao_VALE3.xlsx` e três painéis.
Os runners passaram a aceitar o papel pela linha de comando (`-m robusta_ml.setup_por_papel VALE3`).

**Setups eleitos na VALE3** (mesma regra: mais episódios entre os que passam da barra):

| horizonte | janela | episódios | proteção | limite inferior | taxa-base | por época |
|---|---|---|---|---|---|---|
| 1 | 4 | 302 | 57,6% | 51,8% | 49,9% | 46/69 · 34/68 · 34/61 · 31/44 · 29/60 |
| 3 | 3 | 277 | 58,5% | 52,4% | 52,2% | 45/63 · 36/61 · 28/59 · 31/43 · 22/51 |
| 5 | 4 | 205 | 67,3% | 60,4% | 53,2% | 26/37 · 33/48 · 24/40 · 24/32 · 31/48 |
| 10 | 9 | 123 | 70,7% | 61,9% | 54,1% | 19/24 · 22/27 · 12/22 · 13/20 · 21/30 |
| 20 | 8 | 78 | 75,6% | 64,6% | 53,9% | 11/13 · 11/14 · 9/15 · 11/14 · 17/22 |
| 45 | 19 | 34 | 82,4% | 65,5% | 55,1% | 7/8 · 6/7 · 3/4 · 7/7 · 5/9 |
| 90 | 35 | 18 | 83,3% | 58,6% | 53,9% | 2/3 · 3/3 · 2/2 · 5/5 · 3/5 |

Treino móvel: a proteção fica acima da taxa-base em **7 de 7** (na GGBR4 foram 6 de 7).

**Teste de permutação corrigido pela busca — o mais forte que o projeto produziu:**

```
máximo observado: 90,1%
máximo do nulo:   média 60,3% | percentil 95 69,8% | MÁXIMO 76,2%
VALOR-P CORRIGIDO: 0,0020
```

O observado supera o **máximo** das 500 grades sem relação nenhuma. Não é "raro no nulo": está
inteiramente fora dele. (GGBR4: 0,0120, com o nulo chegando a 78,2% contra 73,5% observados.)

### A comparação entre os dois papéis — a pergunta que motivou o estudo

**O que é IGUAL:**

1. **A superfície tem a mesma forma.** O ganho sobre a taxa-base cresce monotonicamente com a
   janela nos dois: ~20 pontos percentuais nas janelas 3-25, 33 (GGBR4) e 42 (VALE3) nas de 151-200.
   Correlação de postos entre as seis faixas: **+0,49 a +1,00 em seis dos sete horizontes**.
2. **A transferência funciona nos dois sentidos.** As 12 candidatas da GGBR4 passam da barra na
   VALE3 (**11 de 12**; a faixa h45/w57-61 dá 88,0% lá contra 89,3% aqui). As 13 candidatas da
   VALE3 passam na GGBR4 (**13 de 13**, 82-83% contra taxa-base de 50,5%).
3. **A VALE3 é mais forte:** 1.329 de 1.386 combinações passam da barra, contra 932 da GGBR4.

**O que é DIFERENTE — e é o achado:**

| | GGBR4 | VALE3 |
|---|---|---|
| faixa campeã | h=45 janelas 56-61 · h=90 janelas 37-42 | **h=10, janelas 131-143** |
| melhor limite inferior | 71,8% (28 episódios) | **85,1%** (35 episódios, 34 acertos) |
| proteção da campeã | 89,3% | **97,1%** |

**Correlação de postos entre as duas grades, janela a janela: −0,55 a +0,19.** Zero ou negativa. Os
picos caem em lugares sem relação (h=3: janela 99 na GGBR4, 171 na VALE3; h=45: 56 contra 6). E o
candidato que vinha sendo destacado, **h=90 janela 37, NÃO é significativo na VALE3** — valor-p
marginal de 0,0575.

**🔴 Como as duas leituras convivem, e a consequência prática.** O efeito é **amplo**: quase toda
janela funciona um pouco. Um setup escolhido na GGBR4 transfere não porque a escolha transfere, mas
porque quase tudo funciona. **O ranking dentro da grade é ruído; o nível é sinal.** É a terceira
confirmação do mesmo padrão — a varredura de 22/08 e o Achado N já diziam isso, agora vale também
*entre* papéis e com a métrica da proteção.

**Portanto: não fazer busca de setup por papel.** Um setup único para todos, escolhido por tamanho
de amostra e pelo piso econômico, é ao mesmo tempo mais simples de construir e mais defensável.

**Ressalvas:**
- Dois papéis não são amostra, e pior: pela triagem de 22/08 o efeito é de **mercado inteiro**, então
  GGBR4 e VALE3 **não são evidências independentes** — são duas vistas da mesma coisa.
- Parte dos 96% de aprovação da VALE3 é mecânica: 5.143 pregões de teste estreitam o intervalo e
  quase tudo passa. O número informativo é o ganho em pontos percentuais, não a contagem.
- Nada disso mede risco: quanto o preço ainda cai antes de recuperar continua sendo o item 4.3 do
  icebox, nunca feito, e é o que separa "protege" de "prêmio por aguentar o tranco".

### 🔑 Achado T — LREN3: o nível replica, a forma não, e o teste de permutação falha (05/09/2026)

Terceiro papel, escolhido pelo usuário justamente por **não** ser irmão dos outros dois: varejo
contra siderurgia e mineração. Mesmo protocolo, mesma grade, mesmas divisões.

**⚠️ A LREN3 é REPROVADA pela peneira de qualidade** — preço parado em 24,2% dos dias, contra um
máximo de 15%. Rodada mesmo assim, a pedido, para manter a comparação idêntica. O defeito tem
endereço: **92,8% dos dias de 2000 a 2005** têm preço igual ao anterior. De 2006 em diante a série é
limpa (0,8% a 9,7%). Como o teste começa em 2006, o período morto entra só no **treino**, onde
define os cortes de decil — e o sintoma aparece: a primeira época do horizonte de 1 pregão sai com
182 episódios contra 85 a 113 nas outras, isto é, o corte ficou frouxo demais.

**Setups eleitos:** proteção acima da taxa-base nos sete horizontes, 66 a 198 aprovados por
horizonte. Destaques: h=1 janela 3 (567 episódios, 63,0% contra taxa-base de 48,5%) e h=45 janela 26
(34 episódios, 88,2% contra 57,1%). Treino móvel preserva tudo.

### A comparação entre os três papéis

| | GGBR4 | VALE3 | LREN3 |
|---|---|---|---|
| setor | siderurgia | mineração | varejo |
| aprovados da barra | 932/1386 (67%) | 1329/1386 (96%) | 951/1386 (69%) |
| ganho sobre a taxa-base cresce com a janela? | **sim** (20→33 pp) | **sim** (22→42 pp) | **não** (~27 pp, sem tendência) |
| faixa campeã (12 melhores) | h=45 w56-61 · h=90 w22,37-42 | **h=10 w131-143** | h=45 w22-44 · h=90 w19-31 |

1. **O NÍVEL replica nos três.** Proteção acima da taxa-base de forma ampla, em todos os horizontes,
   nos três papéis. Esta é a parte robusta.
2. **A FORMA não replica.** GGBR4 e VALE3 têm ganho crescendo monotonicamente com a janela; a LREN3
   é **plana**. Correlação de postos entre as seis faixas, GGBR4 × LREN3: **−0,94 a +0,60**, na
   maioria negativa — contra +0,49 a +1,00 no par GGBR4 × VALE3. Ou seja: a regularidade estrutural
   que os dois primeiros compartilhavam **era do par**, não do fenômeno. O usuário estava certo em
   suspeitar do parentesco entre eles.
3. **A JANELA específica nunca replica.** Correlação de postos janela a janela: −0,11 a +0,35 no par
   GGBR4 × LREN3, −0,55 a +0,19 no par GGBR4 × VALE3. Zero nos dois.

### 🎯 O que sobrevive aos três: horizonte 45, janela ~57

A faixa foi **escolhida na GGBR4** e depois lida nos outros dois sem nenhum reajuste — é a
verificação fora da amostra que faltava:

| papel | proteção | limite inferior | episódios | taxa-base |
|---|---|---|---|---|
| GGBR4 | 89,3% | 71,8% | 28 | 55,8% |
| VALE3 | 88,0% | 68,8% | 25 | 55,1% |
| LREN3 | 90,9% | 70,8% | 22 | 57,1% |

Três setores sem relação, números quase idênticos. Das 12 candidatas da GGBR4, **7 passam na LREN3**
(todas as cinco de h=45; só 2 das sete de h=90) e 11 passam na VALE3. É o melhor argumento existente
para **um setup único para todos os papéis**, e o horizonte de 45 é justamente o que a tela já usa.

### 🔴 O teste de permutação da LREN3 NÃO é utilizável

A rotação circular importa o passado do papel para dentro da janela de teste. Quando o passado
**não se parece** com o presente, a hipótese nula deixa de ser comparável. Na LREN3 o período morto
tem retornos exatamente iguais a zero — que a estatística conta como não-positivos — e isso **rebaixa
o nulo em dez pontos percentuais**:

| papel | fração de retornos positivos na série inteira | só de 2006 em diante | diferença |
|---|---|---|---|
| **LREN3** (h=1) | 38,2% | 48,5% | **+10,3** |
| GGBR4 (h=1) | 44,6% | 44,6% | −0,0 |
| VALE3 (h=1) | 48,7% | 49,9% | +1,2 |

O nulo medido na permutação da LREN3 saiu em 38,4%, exatamente a fração da série inteira. **Todos os
valores-p dela estão inflados** e não devem ser citados. O corrigido pela busca saiu em 0,0020 (nulo
médio de 51,6% contra 81,2% observados) — número que **não vale**, porque aqueles 51,6% carregam o
período morto. A leitura saturada da mesma rodada, aliás, denuncia sozinha: nulo médio de 99,3%,
porque com retornos nulos qualquer combinação minúscula "acerta" tudo. Nos outros dois papéis a diferença é de no
máximo 4,7 pontos, e no GGBR4 é nula — lá o teste é válido.

**Limitação registrada do método:** o teste de permutação por rotação exige que a série seja
razoavelmente homogênea ao longo de toda a história. Verificar isso — comparando a taxa-base da
série inteira com a da janela de teste — passa a ser pré-requisito antes de rodar o teste em
qualquer papel novo.

### 🔴 Furo no desenho: a peneira de qualidade é global e esconde degradação por época

Descoberto ao investigar a LREN3, mas o problema é nosso. A peneira avalia a série **inteira**: a
GGBR4 dá 10,7% de dias parados no total e passa. Mas por época:

| período | LREN3 | GGBR4 | VALE3 |
|---|---|---|---|
| 2000-2005 | 92,8% | 12,3% | 11,2% |
| 2006-2010 | 3,9% | **34,6%** | 2,4% |
| 2010-2014 | 9,7% | 12,9% | 2,8% |
| 2014-2026 | ≤2,2% | ≤2,6% | ≤1,5% |

A primeira divisão da validação encadeada testa **2006-2010**, onde um terço dos dias da GGBR4 tem
preço repetido — e é justamente a época que contribui com os melhores números nos achados P, Q e R
(5 de 5 no h=45/w57). Esses cinco episódios vêm de um período que a peneira reprovaria isolado.

**Correção a fazer:** avaliar qualidade **por divisão** e descartar a divisão reprovada, em vez de
aprovar ou reprovar o papel inteiro. Ainda não implementado.

### 🔑 Achado U — protocolo corrigido e o par de varejo (05/09/2026)

**⚠️ ESTE ACHADO SUPERA OS NÚMEROS DOS ACHADOS P, Q, R e S.** Eles foram medidos com uma divisão
contaminada dentro. As conclusões qualitativas seguem; os números, não. Onde houver divergência,
vale este.

**As duas correções, aprovadas pelo usuário** (`qualidade_dados.py`, quatro testes novos):

1. **`apara_inicio`** — corta a cabeça da série anterior à listagem do papel. Descoberto na LREN3:
   antes de 2005-12 ela tem **volume zero e seis preços distintos em 1.303 pregões**. Não era papel
   ilíquido, era o período em que o papel **não existia** e o provedor preenche com uma constante.
   O critério é o movimento do preço, não o volume — volume zero também ocorre em pregão legítimo
   sem negócio; preço imóvel por meses, não.
2. **`avalia_qualidade_por_divisao`** — a peneira roda dentro de cada janela de teste, e a divisão
   reprovada é descartada em vez do papel inteiro.

**O efeito nos quatro papéis:**

| papel | aparado | divisões | descartada |
|---|---|---|---|
| GGBR4 | — | **4 de 5** | **2006-2010** (35% de dias parados) |
| VALE3 | 4 pregões | 5 de 5 | — |
| LREN3 | **1.472 pregões** (começa em 2005-09) | 5 de 5 | — (era REPROVADA por inteiro) |
| NATU3 | — | 5 de 5 | — |

**O preço da honestidade: a GGBR4 enfraqueceu.** A divisão contaminada carregava peso. No setup
h=45/janela 57: episódios 28 → **23**, proteção 89,3% → **87,0%**, limite inferior 71,8% → **66,4%**,
janelas aprovadas em h=45 de 70 → **37**. E o valor-p corrigido pela busca subiu de 0,0120 para
**0,0220**. Continua passando, com margem menor.

**E a LREN3 virou papel pleno**, com vinte anos recuperados. Mais que isso: **o teste de permutação
dela passou a ser válido**. A heterogeneidade que o invalidava (Achado T) desapareceu com a apara —
a diferença entre a taxa-base da série inteira e a da janela de teste caiu de **+10,3** para **+0,1**
ponto percentual no horizonte de 1 pregão.

**Teste de permutação corrigido pela busca, protocolo novo:**

| papel | máximo observado | máximo do nulo | valor-p |
|---|---|---|---|
| GGBR4 | 72,6% | 79,6% | **0,0220** |
| LREN3 | 81,2% | 79,4% | **0,0020** |
| NATU3 | 77,8% | 75,3% | **0,0020** |
| VALE3 | 90,1% | 76,2% | 0,0020 *(medido antes da apara; a busca refeita depois não mudou nada, e a série perdeu 4 pregões — carregado)* |

**A faixa h=45 / janela 57, escolhida na GGBR4, lida nos quatro:**

| papel | episódios | proteção | limite inferior | taxa-base | passa? |
|---|---|---|---|---|---|
| GGBR4 | 23 | 87,0% | 66,4% | 52,2% | sim |
| VALE3 | 25 | 88,0% | 68,8% | 55,1% | sim |
| LREN3 | 15 | 86,7% | 59,5% | 55,2% | sim |
| **NATU3** | 18 | **72,2%** | **46,5%** | 54,6% | **não** |

### 🎯 O par de varejo: LREN3 (sólida) contra NATU3 (em dificuldade)

Janelas aprovadas, de 198, por horizonte:

| papel | 1 | 3 | 5 | 10 | **20** | **45** | 90 |
|---|---|---|---|---|---|---|---|
| LREN3 | 198 | 127 | 99 | 58 | **81** | **108** | 24 |
| NATU3 | 198 | 197 | 196 | 142 | **4** | **8** | 17 |

Ganho médio sobre a taxa-base: nos horizontes de 1 a 10 pregões a NATU3 empata ou supera a LREN3
(31,9 · 32,5 · 29,7 · 27,0 contra 33,0 · 27,1 · 23,9 · 23,4 pontos percentuais). Nos de 20 e 45 ela
desaba: 19,8 e 23,4 contra 25,1 e 32,1, com **4 e 8** janelas aprovadas contra 81 e 108.

**A empresa em dificuldade protege no curtíssimo prazo e para de proteger no médio.** É o primeiro
resultado desta linha que **separa empresas por qualidade** em vez de tratar todas igual.

*Hipótese, não medida:* o repique de poucos dias é mecânico e independe da empresa; a recuperação em
um a dois meses depende de haver para onde voltar. Empresa em deterioração cai, repica e continua
caindo — o afastamento da média não é anomalia a corrigir, é a tendência. Testar isso exigiria uma
variável de qualidade medida **antes** da janela, como no pré-registro de 22/08.

*Ressalva:* a série da NATU3 começa em 2004 (4.147 pregões contra 5.224 da LREN3) e a última época
quase não tem episódios — 3 contra 116 na primeira, no horizonte de 1 pregão. Parte da fraqueza no
médio prazo pode ser falta de amostra recente.

### ⚠️ Obrigação de resincronização criada por este achado

`qualidade_dados.py` é **copiado** para o repositório da tela. As duas funções novas mudam quem passa
na peneira dos 70 papéis — a LREN3 deixa de ser reprovada, e outros papéis com cabeça pré-listagem
provavelmente também. A cópia de lá precisa ser refeita para a tela herdar a correção.
**Feito em 07/09/2026.**

---

### 🔑 Achado V — a taxa-base de cada papel é medida numa janela de tempo diferente (06/09/2026)

**A pergunta veio do usuário**, olhando a tela: *"estou muito curioso com a taxa-base de 60% em prio
para janela de 20 pregões. Isso não parece ser real"*. Não era.

| PRIO3, horizonte 20 | taxa-base |
|---|---|
| divisão 2010-2014 (preço 23,30 → 0,91) | 35,9% |
| divisão 2018-2022 (1,71 → 20,64) | 60,9% |
| divisão 2022-2026 (20,26 → 60,19) | 60,1% |
| **história inteira** | **53,0%** |
| **o que a planilha reportava** | **60,4%** |

O número estava aritmeticamente certo e mesmo assim enganava: das cinco divisões, **duas** entraram
na medição. A de 2014-2018 foi reprovada pela peneira (a PRIO3 negociou abaixo de R$1) e a de
2010-2014 caiu **depois** da peneira, por não ter história anterior para calibrar os cortes de decil.
Sobraram oito anos que são quase inteiramente uma alta de trinta e cinco vezes.

#### A distinção que faltava: aprovada ≠ usada

Uma divisão pode passar na peneira de qualidade e **ainda assim** não entrar na conta. Era um
descarte silencioso, e a diferença entre `divisoes_oferecidas` e `divisoes_usadas` é agora explícita
na planilha.

#### Diagnóstico nos oito papéis com taxa-base acima de 58% em horizonte 20

| papel | usadas / oferecidas | janela medida | medida | história inteira | diferença |
|---|---|---|---|---|---|
| **PRIO3** | 2 de 5 | 2018-2026 | 60,4% | 53,0% | **+7,5 pp** |
| **DIRR3** | 2 de 5 | 2018-2026 | 60,1% | 54,7% | **+5,4 pp** |
| SBSP3 | 4 de 5 | 2010-2026 | 59,4% | 57,1% | +2,4 pp |
| CSMG3 | 2 de 5 | 2018-2026 | 59,3% | 57,1% | +2,2 pp |
| TAEE11 | 3 de 5 | 2014-2026 | 59,1% | 60,7% | **−1,5 pp** |
| ISAE4 | 3 de 5 | 2014-2026 | 58,8% | 58,6% | +0,2 pp |
| EQTL3 | 3 de 5 | 2014-2026 | 58,7% | 59,8% | **−1,1 pp** |
| WEGE3 | 3 de 5 | 2014-2026 | 58,3% | 57,0% | +1,3 pp |

**A distorção é grave em dois, não em oito.** Na PRIO3 e na DIRR3 o filtro descartou exatamente a
fase de destruição de valor e mediu só a de recuperação. Em TAEE11 e EQTL3 o estreitamento
**deflacionou** a taxa-base, em vez de inflá-la.

#### A causa: o piso de liquidez está em reais nominais

Das dezessete divisões descartadas, **dezesseis** foram por liquidez baixa e apenas uma por falta de
treino. O piso de 5 milhões por dia não corrige inflação nem o crescimento do próprio mercado, e é
aplicado a uma janela que vai de 2006 a 2026. Ele reprova as épocas antigas de empresas que eram
perfeitamente líquidas para o seu tempo — a SABESP em 2008 não era um papel ilíquido; a WEGE3 de
2010 foi reprovada com **exatamente 5,0 contra 5,0**, uma diferença de arredondamento que custou
quatro anos de dados.

E como o filtro corta preferencialmente o passado, ele corta as épocas que continham **as quedas**:
2008 e 2014-2016. O que sobra tende a ser 2018-2026.

#### A cobertura dos 61 papéis, agora legível na planilha

| divisões usadas | papéis |
|---|---|
| 1 | **6** (CEAB3, BPAC11, IRBR3, HAPV3, SUZB3, VBBR3 — todos 2022-2026) |
| 2 | 13 |
| 3 | 12 |
| 4 | 17 |
| 5 | **13** |

**Só 13 dos 61 papéis usam as cinco divisões, e 21 perdem divisões depois da peneira.**

#### ⚠️ O que isso faz com o achado P

Uma divisão significa que a validação encadeada **não encadeou nada** — virou divisão única, que é
exatamente o que ela existia para superar. A frase do achado P, *"a proteção atravessa todas as
cinco épocas"*, vale para a GGBR4 e para os 13 papéis de cinco divisões. Para a BPAC11, com 36
setups aprovados sobre uma única janela de quatro anos, **não há travessia de época nenhuma**.

Isso não invalida os setups desses papéis; invalida a **garantia extra** que o encadeamento dava — e
essa garantia vinha sendo lida como se valesse para todos.

**Régua prática:** `divisoes_usadas` abaixo de 3 pede leitura como divisão única.

#### A favor: o topo do ranking é medido em MAIS tempo, não menos

```
média de divisões usadas:  top 20 = 3,90   |   resto = 3,00
correlação entre posição e divisões usadas = −0,554
```

EGIE3 (4 de 4), VALE3 (5 de 5), TOTS3 (4 de 4), ITSA4, BBAS3, ITUB4 (5 de 5). O topo **não** é
artefato de janela estreita. O ponto de atenção está no meio e no fim da lista.

#### Correção aplicada (opção escolhida pelo usuário)

Tornar o problema **visível**, sem mexer na causa. `sweep_gradiente_encadeado` passou a emitir
`divisoes_usadas`, `divisoes_oferecidas`, `pregoes_medidos`, `inicio_medido` e `fim_medido`, e
`rank_protecao` as carrega até as três abas. A tela de gatilhos exibe o período ao lado de cada linha.

**Não corrigido, deliberadamente:** o piso de liquidez continua em reais nominais. Deflacioná-lo (ou
defini-lo em percentil do mercado da época) muda quais papéis passam na peneira e **reabre toda a
varredura** — fica no backlog.

### Config de agosto (a fonte de verdade é `src/robusta_ml/config.py`; parte destas constantes saiu em 30/11/2026)

`TICKER="GGBR4"`, `MULTI_TICKER=True`, `TICKERS=["GGBR4","VALE3","PETR4","ITUB4"]`, `PERIOD="10y"`,
`WINDOWS=[10,26,50,200]`, `TOLS=[0.0]`, `PERSISTS=[1]`, `HORIZONS=[20,45,90]`, `SLOPE_LAG=5`,
`MIN_EVENTS=5`, `TEST_FRAC=0.2`, `VIF_THRESHOLD=10.0`, `CORR_THRESHOLD=0.8`,
`STANDARDIZE_DUMMIES=True`, `BIN_DIST=False`, `DIST_BINS_MAX_LEAF=3`, `DIST_BIN_MIN_LEAF=0.05`.

### Como rodar (a partir da raiz do projeto)

```powershell
uv run pytest                                              # 116 testes, offline
```

O `run_mma_ml` saiu na faxina de 30/11/2026; as duas linhas abaixo descrevem o que ele gravava.

Com `MULTI_TICKER=True` (atual) → escreve `src/output/mma_ml_report_pooled_4tickers.xlsx`.
Com `MULTI_TICKER=False` → single-ticker: `mma_ml_report.xlsx` + dump de features + surrogate trees.

### Backlog aberto (próximas fases)

**A próxima fase é de OBSERVAÇÃO, não de código.** Com as três telas no ar (07/09/2026), o passo
seguinte é o usuário acompanhar os alertas no mundo real e trazer resultados observados. Um gatilho
disparado hoje só se resolve daqui a 3, 5, 10, 20, 45 ou 90 pregões, conforme o horizonte — a
verificação fora da amostra **em tempo real** é a única evidência que o estudo ainda não tem, e ela
não se compra com mais varredura. Nada abaixo é urgente até lá.

- **Piso de liquidez em reais nominais (achado V).** 5 milhões por dia aplicados de 2006 a 2026, sem
  corrigir inflação nem o crescimento do mercado. Reprova as épocas antigas de papéis que eram
  líquidos para o seu tempo, e corta preferencialmente os períodos que continham as quedas.
  Deflacioná-lo, ou defini-lo em percentil do mercado da época, **reabre toda a varredura**.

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
| testes de lá | 17, offline (hoje 67 — ver a seção de 07/09/2026) |

⚠️ **Esta seção descreve a v1.** Em 07/09/2026 o site ganhou mais duas páginas, e a triagem descrita
aqui passou a ser uma das três. Os parâmetros acima continuam sendo os dela, inalterados.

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

---

## 🚀 PRODUÇÃO — a segunda tela e a página de método (07/09/2026)

> **Registro histórico.** A tela de gatilhos descrita aqui (v2) foi descontinuada em 04/11/2026 —
> ver o segundo retorno de uso no STATUS.

A linha da proteção (achados N a U) saiu do laboratório. O site de lá passou de **uma para três
páginas**, no mesmo repositório e no mesmo fluxo de publicação:

| página | pergunta | fonte |
|---|---|---|
| `index.html` — **triagem** (v1) | onde cada papel está hoje na escala de afastamento | 70 downloads, janela 90 / horizonte 45 |
| `alertas.html` — **gatilhos** (v2) | quem fechou hoje numa faixa que o estudo mediu como protetiva | `estudo/setups.csv` + 61 downloads |
| `metodo.html` — **método** | como cada versão funciona e como voltar a uma anterior | `versoes.py`, sem rede |

### As decisões de desenho, e a conclusão que cada uma encodifica

- **As duas telas convivem; a triagem continua sendo a entrada.** A tela de gatilhos fica **vazia na
  maioria dos pregões** — é o comportamento correto, os episódios são raros por definição. Um site
  cuja página inicial costuma estar vazia comunica mal. A triagem sempre tem os setenta papéis.
- **Um contador na barra de abas** (`3 papéis`) resolve o custo dessa escolha: da triagem dá para
  ver que há gatilhos hoje sem abrir a outra página. E ele **some** no dia vazio, em vez de exibir
  zero — um "0" permanente ensina o olho a ignorar o lugar onde o número aparece.
- **A coluna de ganho foi removida da tabela** a pedido do usuário: exibi-la enviesa a decisão,
  porque sugere que o objetivo é ganhar. O objetivo declarado é **proteger**. A taxa-base fica,
  porque é a régua que distingue proteção real de deriva do papel.
- **A colocação sai com o denominador** (`#31/61`): "#31" sozinho não se lê — 31 de 61 é meio de
  tabela, 31 de 32 é o fim dela.
- **Cada linha exibe o período medido** e quantas épocas o sustentam. É a correção do achado V
  levada à interface: sem ela, 60,4% medidos em oito anos e 53,0% medidos em vinte aparecem lado a
  lado como se fossem o mesmo tipo de número.
- **O horizonte organiza a página em seções**, e não vira coluna de uma tabela única: é o horizonte
  que define quanto tempo a afirmação cobre, e "positivo em 3 pregões" não é a mesma promessa que
  "positivo em 45".

### A página de método — por que ela existe

Pedido do usuário: *"precisamos de uma página que conta o passo a passo de como funciona cada
versão. Isso preserva a história da pesquisa e pode facilitar rollbacks no futuro"*.

O conteúdo vive em `versoes.py`, e cada versão registra quatro coisas: **a pergunta** que responde
(é ela que decide se uma versão foi superada ou é outra coisa — a v1 não foi aposentada, ela
responde uma pergunta panorâmica que a v2 não responde), **os parâmetros exatos**, **o passo a
passo** e, para as que não estão em produção, **a receita de retorno**.

**Regra registrada:** uma versão nova nasce quando um achado muda a *pergunta*, não quando um número
muda de valor. Recalibrações entram como nota na versão vigente. Sem esse critério, cada nova
varredura viraria uma versão e o registro perde a serventia em poucos meses.

### 🔧 Reforma: fragmentação do DataFrame e barras de andamento (07/09/2026)

**O aviso que o usuário viu:** `PerformanceWarning: DataFrame is highly fragmented`, disparado a
cada papel da varredura. Não era cosmético — a causa era real e o custo, medido.

**A causa.** Três funções acrescentavam colunas uma a uma dentro de um laço
(`df[coluna] = valor`). Cada atribuição insere um bloco novo na estrutura interna do pandas, e o
custo cresce com o quadrado do número de colunas. Com 198 janelas e quatro colunas por janela eram
quase oitocentas inserções por papel.

| função | onde | o que fazia |
|---|---|---|
| `features_mma.build_features` | `features_mma.py` | uma inserção por coluna, por janela, por tolerância |
| `extremos.add_dist_zscore` | `extremos.py:69` | uma inserção por janela |
| `target.add_forward_returns` | `target.py:32` | uma inserção por horizonte |

**A correção.** As colunas passam a ser acumuladas num dicionário e o DataFrame é montado com **uma
única concatenação**. As três funções agora **devolvem** um DataFrame novo em vez de escrever no
recebido — todos os chamadores já usavam o valor de retorno, então nada mais mudou.

**O ganho colateral, e o maior deles:** a média móvel de cada janela passou a ser calculada **uma
vez**. `_add_continuous_columns` e `_add_trigger_columns` chamavam `rolling(w).mean()` cada um por
sua conta, então 198 janelas viravam 396 médias móveis por papel. Agora `build_features` calcula uma
e passa às duas.

```
198 janelas x 5.000 pregões:  antes 1,58s  →  depois 0,97s   (1,6x)
```

Dois testes de regressão fixam o comportamento: um trata `PerformanceWarning` como erro sobre 57
janelas, outro conta as chamadas a `rolling` e exige exatamente uma por janela.

**Defeito encontrado de passagem.** `anexa_cortes` juntava a coluna `corte` por `merge`. Rodando
`--cortes` **duas vezes** sobre a mesma planilha, o pandas renomeava para `corte_x` e `corte_y`, e a
aplicação — que procura `corte` — falharia com um `KeyError` que não explica nada. Corrigido
descartando as colunas antigas antes do `merge`, com teste.

**Barras de andamento (`tqdm`), a pedido do usuário.** Entraram em `rank_protecao` (as duas
varreduras) e em `gerar_alertas.py`, no padrão que `gerar_tela.py` já usava: `file=sys.stdout` para
não se intercalar com os prints no log do GitHub Actions, e `barra.write` no lugar de `print` para
as linhas não embaralharem a barra. O contador ao lado mostra o placar em tempo real —
`gatilhos 3 | falhas 0` —, e **só quem dispara ganha linha**: sessenta linhas de "sem disparo"
enterrariam as três que interessam. Quem ficou sem medida em todas as janelas também aparece,
porque ausência de medida não é ausência de gatilho.

### 🐛 O defeito que só o olho pegou — a barra de abas sem estilo (07/09/2026)

Depois de tudo verde — 65 testes, três páginas geradas, conferência do fluxo de publicação passando
— o usuário abriu a página inicial e a barra de navegação estava **crua**: três links sublinhados
grudados uns nos outros, sem espaçamento, sem descritor, sem o contador.

**A causa:** o `template.html` linkava só o `estilo.css`. As regras da barra estavam no outro
arquivo, e a página inicial nunca o carregou.

**Por que o nome do arquivo é parte da causa:** ele se chamava `estilo_alertas.css`. O nome
descrevia como "da tela de alertas" um arquivo que define a navegação das **três** páginas, e foi
por isso que o `template.html` passou sem o link. Renomeado para **`estilo_componentes.css`**, com o
aviso no cabeçalho do próprio arquivo.

**Por que o teste não pegou — a lição que interessa:** o teste que eu havia escrito verificava
apenas *"todo estilo linkado está na lista que a cópia leva"*. O `index.html` linkava um arquivo, e
esse arquivo era copiado; passava. **Faltava a direção inversa.** Acrescentados dois testes: todo
estilo declarado precisa estar linkado em **todo** template, e as classes que `barra_de_abas` emite
(`.abas`, `.aba`, `.selo`) precisam ter regra em algum estilo linkado.

Uma verificação que confirma um lado de uma relação bidirecional **não é uma verificação da
relação**. Foi o segundo caso do mesmo tipo nesta fase — o primeiro foi a divisão aprovada que
mesmo assim não era usada (achado V).

### ⚠️ Segunda obrigação de resincronização — `estudo/setups.csv`

> **Encerrada em 04/11/2026**, com a v2. O arquivo não existe mais lá.

Agora são **dois** artefatos copiados, não um:

| artefato | gerado por | quando refazer |
|---|---|---|
| `nucleo/*.py` | cópia manual | ao mudar `data`, `target`, `features_mma`, `qualidade_dados` ou as funções de faixa |
| `estudo/setups.csv` | `robusta_ml.exporta_setups` | sempre que `rank_protecao.xlsx` for regerado |

`exporta_setups` (módulo novo, 7 testes) carimba em `estudo/PROVENIENCIA.md` a data, o commit deste
repositório e **se havia alterações não commitadas** — um identificador de commit acompanhado de
alterações locais não identifica o código que rodou.

**Por que o arquivo existe:** a aplicação baixa só o necessário para o escore de hoje, uns dois anos.
Estimar o corte do decil com essa amostra foi tentado em 06/09/2026 e produziu um defeito grave — na
GGBR4 com janela 200, o corte ia de **−2,010** para **+0,465**. Um corte positivo faria o "decil mais
afastado para baixo" incluir dias com o preço *acima* da média. A divisão de trabalho ficou:
**o laboratório baixa tudo e mede; a aplicação só lê e economiza.**

### O que também mudou de lá

- `qualidade_dados.py` **resincronizado**: ganhou `apara_inicio` e `avalia_qualidade_por_divisao`,
  do achado U. Sem elas `gerar_alertas.py` não roda.
- O bloco `<style>` de 237 linhas saiu de `template.html` para `estilo.css`. Com três páginas,
  mantê-lo embutido significaria três cópias divergindo na primeira mudança de cor.
- `publicacao.py` (novo) carrega o que as três páginas dividem: a barra de abas, a cópia dos estilos
  e o estado do dia. Três geradores montando a própria barra divergiriam na primeira mudança de
  rótulo, e o visitante veria dois sites conforme a página em que entrasse.
- O fluxo de publicação ganhou dois passos, **em ordem obrigatória**: `gerar_alertas.py` roda antes
  porque grava `saida/estado.json`, de onde as outras duas tiram o contador.
- Testes de lá: **17 → 67**.
- A pasta `distribuicao/` daqui, rascunho da v2 entre 06 e 07/09/2026, deve ser **apagada** — mantê-la
  criaria uma terceira cópia do `nucleo/`.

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

**Design de referência** e **crítica que guia tudo:** `2026-08-10-mma-ml-design` e `ADVERSARIAL_REVIEW`, retirados em 30/11/2026 (commit `131dd76`). **mma legado (referência):** `scripts legados/src/robusta/indicators/mma.py`.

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
