# Leitura humana neste projeto — o ROBUSTA

Versão deste projeto do arquivo genérico `escrita_para_leitura_humana.md` (no repositório base `modelo_novos_projetos` desde 26/11/2026), que traz os
princípios (sem abreviações, achados com rótulo e endereço, o ritmo humano). Leia aquele primeiro.
Aqui fica só o que é do ROBUSTA: como as regras se aplicam, o mapa de achados e o estado do ritmo.

Criado em 25/11/2026, a pedido do usuário.

## 1. Abreviações neste projeto

- **O glossário do projeto está em `planning/REGRAS_DE_ESCRITA.md`.** Termo novo que não estiver lá:
  escreva por extenso e acrescente a linha no mesmo momento.
- **O termo em inglês se mantém** (decisão do usuário, 25/11/2026). Quando o conceito tiver nome
  consagrado em inglês, a primeira aparição leva o termo em inglês e a tradução entre parênteses —
  "Out-of-Sample (fora da amostra)" — e daí em diante pode seguir em português.
- Identificadores de código não mudam (`mma_dist_w50`, `ret_45d`, `SETORES_V4`); o texto que os
  explica, sim.

## 2. Mapa de achados

Como citar: **código + rótulo + endereço**, por exemplo *"achado W (a proteção por episódio é, em
boa parte, efeito da forma de contar; `planning/PLAN.md`, seção "Achado W")"*. Os endereços abaixo
são títulos de seção do `planning/PLAN.md` (busque pelo trecho entre aspas); as planilhas ficam em
`src/output/`.

**Atenção a dois limites dos endereços:**
- `src/output/` não vai para o repositório e o usuário o esvazia de tempos em tempos. Se a planilha
  sumiu, o número continua registrado na seção do `PLAN.md`.
- Os roteiros de rascunho dos testes de 24 e 25/11/2026 ficaram na pasta temporária da sessão, fora
  do repositório. O desenho de cada um está no pré-registro correspondente do `PLAN.md`.

### As versões da tela

| código | rótulo | endereço |
|---|---|---|
| v1 | triagem do índice: decil do BOVA11, janela 90, horizonte 45, divisão única (treino até 2020) | `PLAN.md`, "PRODUÇÃO — tela diária CharretIA"; lá: `gerar_tela.py` |
| v2 | gatilhos de proteção (achados N a U); **descontinuada em 04/11/2026** | `PLAN.md`, "PRODUÇÃO — a segunda tela"; lá: `versoes.py` |
| v3 | faixa extrema: dias abaixo do percentil de 2,5% e 5%, frequência de não perder, por dia | `PLAN.md`, "Passo 3 feito (12/10/2026)"; aqui: `faixa_extrema.py` |
| v4 | bancos e elétricas no decil 0, horizonte 45; hipótese em observação | `PLAN.md`, "HIPÓTESE TRAVADA E A v4 DA TELA" |
| v3.1 | a v3 separada em queda larga e isolada, com frequência ajustada; no ar desde 26/11/2026 | `PLAN.md`, "PRODUÇÃO — a v3.1 entrou no ar"; lá: `gerar_extremos.py` |

### Os achados com letra

| código | rótulo | endereço (`PLAN.md`) |
|---|---|---|
| L | nas caudas da distância à média há gradiente fora da amostra (GGBR4); **enfraquecido**: não generalizou | "Achado L — afastamento extremo" e "Achado L ENFRAQUECIDO" |
| N | o melhor setup por papel não é identificável: a janela vencedora pula ao acaso | "Achado N — o setup por papel NÃO é identificável" |
| O | trocando o alvo para proteção contra perda, medida por episódio, aparece sinal | "Achado O — trocando o alvo" |
| P | a proteção atravessa as cinco épocas, o excesso de retorno não; **números superados pelo U** | "Achado P — validação encadeada" |
| P.2 | treino móvel: os cortes antigos não sustentam o resultado | "Achado P.2 — treino móvel" |
| Q | teste de permutação corrigido pela busca, valor-p 0,012; **números superados pelo U** | "Achado Q — teste de permutação" |
| R | duas faixas de janelas sobrevivem ao piso de 1% de excesso; **superado pelo U** | "Achado R — a lista de gatilhos" |
| S | VALE3: o fenômeno replica, o parâmetro não; **superado pelo U** | "Achado S — VALE3" |
| T | LREN3: o nível replica, a forma não, a permutação falha | "Achado T — LREN3" |
| U | protocolo corrigido (aparar o início da série, peneira por divisão); supera os números de P, Q, R e S | "Achado U — protocolo corrigido" |
| V | a taxa-base de cada papel é medida em janelas de tempo diferentes | "Achado V — a taxa-base" |
| **W** | **a proteção por episódio é, em boa parte, mecânica; meça por dia e compare com o placebo. Leia antes de usar qualquer número de proteção** | "Achado W — a proteção por episódio é, em grande parte, mecânica" |

### Os testes depois do achado W (sem letra; cada um tem pré-registro e resultado)

| teste | rótulo | veredito | endereço (`PLAN.md`) e planilha |
|---|---|---|---|
| setores (04/11) | os setores não diferem; os menores valores-p em bancos e elétricas, origem da v4 | sem sobrevivente | "RESULTADO — somar os casos por setor" |
| razão contra o índice (11/11) | ficar para trás do Ibovespa não prevê nada | frente fechada | "RESULTADO — último teste contra o índice, 95 papéis" |
| ponta vendida (12/11) | quem disparou à frente do índice não devolve | nulo | "RESULTADO — a ponta vendida contra o índice" |
| árvore de decisão (24/11) | a árvore não melhora a v3; decora o treino | não melhora | "RESULTADO — a árvore de decisão contra a v3"; `arvore_contra_v3_resultado.xlsx` |
| sete modelos (01/12) | sete modelos com as flags de 2,5%; seis acima da v3, mas o acaso também | não melhora | "RESULTADO — sete modelos sobre as flags de 2,5%"; `sete_modelos_resultado.xlsx` |
| placebo da v1 (25/11) | a v1 exata não passa contra o placebo (valor-p 0,19) | não passa | "RESULTADO — o placebo da v1 exata"; `placebo_v1_resultado.xlsx` |
| v1 na forma da v3 (25/11) | só o decil 9 do Ibovespa passa a correção: "ganhar menos" | decil 9 passa | "RESULTADO — a v1 na forma da v3"; `v1_forma_v3_resultado.xlsx` |
| índice na cauda (25/11) | dentro da cauda do papel, o índice no fundo separa (secundária) | sem indício | "RESULTADO — o estado do índice dentro da cauda do papel"; `indice_na_cauda_resultado.xlsx` |
| setor, etapa 0 (25/11) | há episódios para separar setor de índice, mas curtos | portão passa | "RESULTADO — etapa 0 do setor na v4"; `setor_etapa0_resultado.xlsx` |
| setor, etapa 1 (25/11) | elétricas: o setor carrega; bancos: setor e índice não se separam | sem indício | "RESULTADO — etapa 1: o peso do setor"; `setor_etapa1_resultado.xlsx` |
| amplitude (25/11) | com muitos papéis na cauda junto, +10 pontos (secundária, valor-p 0,010); ganha do índice | sem indício pelo principal | "RESULTADO — a amplitude da queda"; `amplitude_resultado.xlsx` |
| **amplitude com limiar do treino (26/11)** | **na cauda da v3, dias com amplitude acima da mediana do treino: +10,6 pontos sobre os de amplitude baixa (2,5%), +9,9 (5%); a amplitude baixa fica na taxa-base** | **INDÍCIO** (corrigido 0,014 e 0,008), mas a hipótese nasceu dos mesmos dados | "RESULTADO — a amplitude com o limiar travado no treino"; `amplitude_limiar_resultado.xlsx` |
| episódios da amplitude (26/11) | "muitos" = cerca de 1 em 9 papéis (2,5%) ou 1 em 5 a 6 (5%); 18 e 22 episódios na janela 45; sem 2020 o excesso se mantém; 2008 é o contraexemplo | descritivo, sem valor-p | mesma seção, parágrafo "Resultado da contagem"; `amplitude_episodios_resultado.xlsx` |
| papéis colados (13/12) | o terço mais correlacionado com o setor ou o Ibovespa, no fundo: +3,6 a +4,4 pontos sobre a v3 em 45 pregões; o colado que se descolou fica abaixo da taxa-base | nenhum passa o desconto; **indício** pelo critério (3 de 16), com 2022 em diante perto de zero | "RESULTADO — os papéis colados"; roteiros em `estudos/colados/` |
| colado que se descolou (13/12) | papel do terço mais colado ao setor, no fundo, com o setor fora do fundo: "caiu" +17,2 pontos, retorno médio −15% em 45 pregões (corte de 2,5%) | 1 de 8 passa o desconto (0,010) e o critério de venda; **hipótese nascida dos dados**, cerca de cinco quedas, classes irmãs no índice do setor | "RESULTADO — o colado que se descolou"; `colado_descolado_resultado.xlsx` |
| **colado que se descolou, sem irmãs (13/12)** | **regra travada (setor, 2,5%, 45 pregões): caiu em 72% dos dias, retorno médio −16,3%, +25,2 pontos sobre a taxa de queda** | **PASSA (valor-p 0,005) e serve para vender**, mas são 12 episódios: os curtos subiram, os longos (GOAU4 2015, TEND3 2022) caíram | "RESULTADO — o colado que se descolou, sem classes irmãs"; `colado_descolado_sem_irmas_resultado.xlsx` |
| **colado que caiu sozinho, grupos do usuário (13/12)** | **lista pro (124 papéis), grupos do usuário, sem controladora: caiu em 68% dos dias, retorno médio −11,3% em 45 pregões, +18,9 pontos, 19 episódios** | **PASSA (valor-p 0,005) e serve para vender**; amostra maior, não réplica; 2010 negativa | "RESULTADO — o colado que caiu sozinho, grupos do usuário e lista pro"; `colado_grupos_pro_resultado.xlsx` |
| **formato da queda (14/12)** | **na faixa extrema da v3, a queda velha (médias longas tão fundas quanto as curtas) lê melhor que a nova: +10,1 contra +2,0 pontos em 45 pregões (5%); a duração aponta igual; a velocidade, nada** | **1 de 4 passa (desconto 0,030), direção contrária à prevista**; indício no mesmo teste | "RESULTADO — o formato da queda"; `formato_da_queda_resultado.xlsx` |
| **sair da faixa (14/12)** | **esperar o papel sair da faixa lê 3 a 4 pontos pior que entrar com ele dentro; a saída sozinha fica perto da taxa-base** | **2 de 4 passam (corte de 5%, desconto 0,035), as cinco divisões no mesmo sinal** | "RESULTADO — sair da faixa como gatilho" |
| dolarizadas nos preços (13/12) | descontado o Ibovespa, os "sim" ficam perto de zero diante do dólar (+0,06) e os "não" negativos (−0,19); celulose e Vale sobem com o dólar, petróleo e grãos vão contra | descritivo, sem valor-p | "DADOS — fase 3, etapa descritiva"; `dolar_descritivo.xlsx` |
| dólar disparando na v3 (13/12) | com o dólar no topo do próprio treino, a faixa extrema dos domésticos e das dolarizadas não lê diferente dos outros dias além do acaso | não passa, sem indício (desconto ≥ 0,647) | "RESULTADO — fase 3, teste do dólar disparando" |
| réplica fora da lista (13/12) | 57 papéis de fora: +0,4 ponto, valor-p 0,294, com 32 dias-papel e um episódio; na lista, com o setor ampliado, o retorno da regra cai de −16% para −4% | **inconclusiva** (sem casos); a venda depende de como o setor é medido | "RESULTADO — réplica fora da lista"; `colado_descolado_fora_resultado.xlsx` |

Quando um teste novo terminar, a linha entra nesta tabela **no mesmo momento** em que o resultado
entra no `PLAN.md`.

## 3. O ritmo neste projeto

**O que já está assentado** (o usuário já usa sem esforço):
- a v3 e a v4 em uso diário, na fase de observação desde 05/11/2026 (`PLAN.md`, "FASE DE
  OBSERVAÇÃO");
- o placebo como régua de tudo (achado W);
- o pré-registro com previsão antes de rodar.

**O que é recente e ainda está decantando** (recapitule antes de usar):
- a linha "caiu junto com os pares": índice na cauda, setor e amplitude, os três de 25/11/2026,
  todos na mesma direção e nenhum com indício pelo teste principal;
- o decil 9 do Ibovespa como alerta de "ganhar menos", publicado na v1 em 25/11/2026;
- **13/12/2026:** o papel colado ao grupo que **caiu sozinho** (v3.2 e tela da v6, no ar), a lista pro
  do usuário com grupos por negócio, e a fase do dólar fechada sem sinal. Ao retomar, recapitule com
  o "Terceiro retorno, 13/12/2026" do `PLAN.md`.

**Frente aberta e fila** (o usuário pediu uma por vez, com tempo entre elas, em 25/11/2026):

| ideia | situação |
|---|---|
| 1. quantos papéis estão na cauda ao mesmo tempo (amplitude) | **feita em 25/11/2026; limiar travado em 26/11/2026, indício**; próximos passos à espera do usuário |
| 2. S&P 500 e dólar no fundo | **o dólar foi feito em 13/12/2026** (pelo lado da receita dolarizada e do dólar disparando): sem sinal; o S&P 500 segue em espera |
| 3. volume acima da própria média | em espera |
| 4. velocidade da queda, e o inverso: velocidade da alta para fora da zona (acréscimo de 26/11/2026) | em espera |
| 5. há quanto tempo o papel está na faixa | em espera; **ganhou motivo em 13/12/2026**: no "caiu sozinho", os episódios curtos subiram e os longos caíram (descrição, na tela da v6) |
| 6. a saída da faixa como gatilho | em espera |
| 7. o regime da média de 200, com 70 papéis | em espera |
| 8. long and short: comprado no papel da faixa extrema, vendido no BOVA11 no mesmo valor; desfecho "a dupla não perdeu" (ideia do usuário, 26/11/2026) | em espera |

A lista completa, com a explicação de cada ideia, está no `PLAN.md`, parágrafos "Lista de ideias só
com médias móveis" e "A fila explicada e acrescentada". **Não comece a próxima sem o usuário pedir.**
