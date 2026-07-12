# Conclusões iniciais — Fases 3–4 (registrado em 2026-07-12)

> Fonte dos números: `src/output/summary_ALL.xlsx` (painel B3: **70 tickers × 1.290 modelos =
> 90.300 linhas**; `period="10y"` até 2026-07; 43.576 linhas logit válidas após as guardas
> `status=ok` e `n_eventos ≥ 5`). Metodologia: Fases 3–4 do `PLAN.md` — 10 indicadores plug-in,
> onset bullish (sem onset fantasma de warm-up), persist/confirm, duas famílias (logit + OLS),
> associação 2×2 com teste exato de Fisher.

## 1. A tese central (conclusão do usuário, 2026-07-12)

**Não há um indicador técnico óbvio que antecipe o movimento dos preços.** Se houvesse, todo o
mercado financeiro naturalmente o conheceria — e a própria exploração do sinal o destruiria
(diferente de dados macroeconômicos, cuja assimetria de interpretação é de outra natureza).
O painel confirma essa expectativa: a taxa de "significâncias" observada é próxima da taxa de
falsos positivos do puro acaso, e o que sobrevive aos filtros rigorosos são **regimes localizados**
(histórias de tickers específicos) ou **estruturas rasas** (consistências pequenas, espalhadas) —
não um gatilho universal. Estamos no começo das investigações; mais fases e um produto virão.

## 2. A régua estatística calibrada no próprio painel

Com 43.576 testes, o corte convencional p<0,05 é quase inútil sozinho:

| limiar | observados | esperados por acaso | razão | leitura |
|---|---|---|---|---|
| p < 0,05 | 2.604 | ~2.179 | 1,20 | triagem — ~84% é ruído |
| p < 0,01 | 781 | ~436 | 1,79 | candidato interessante — ~metade evapora |
| p < 0,001 | 177 | ~44 | 4,06 | candidato sério |
| FDR (BH) q=5% | **17** | — | — | p ≤ 1,35×10⁻⁵ — a lista honesta de "descobertas" |

Regras de leitura permanentes: p pequeno ≠ efeito grande (ler sempre com `lift` e `n_eventos`);
p grande ≠ efeito falso (504 linhas com lift forte e amostra insuficiente); melhor métrica que
qualquer p isolado = **replicação entre tickers** e, como juiz final, **walk-forward**.

## 3. As 17 descobertas (FDR 5%) — que na verdade são ~6 histórias de regime

| Ticker | Sinal (cluster) | h | lift | destaque |
|---|---|---|---|---|
| LREN3 (6 linhas) | mme/mma **w200**, tol 1,5–3% | 20/90 | 0,16–0,36 | contrário — downtrend estrutural: toda recuperação acima da MA200 falhou na década |
| VALE3 (4) | mma **w200** | 45/90 | 0,31–0,50 | contrário — rompimentos da MA200 devolveram |
| UGPA3 (4) | mma/mme **w26**, vwap w20 | 90 | 1,31–1,38 | bullish — **n_eventos 118–149** (o mais robusto do lado comprador) |
| MGLU3 (1) | mma w200 tol1,5% | 45 | 0,25 | contrário |
| BRAV3 (1) | mme w50 tol3% | 90 | 0,26 | contrário |
| CEAB3 (1) | mma w200 tol1,5% | 45 | 1,77 | bullish (frágil, 1 linha) |

Leitura: os clusters intra-ticker são configs vizinhas (compartilham eventos — **não** são
evidências independentes). 12 contrários / 5 bullish; h90 domina (12/17); todas na família de
médias móveis (+1 vwap). São retratos do **regime da década** de cada ticker — exatamente o tipo
de achado que o walk-forward pode furar.

## 4. Achados por replicação (a outra lente)

- **Estrutura por horizonte, painel inteiro**: share de lift>1 = 53% (h20) → 49% (h45) → **40% (h90)**.
  Sinais de força funcionam levemente no curto e **invertem no trimestre**.
- **Reversão trimestral dos breakouts**: `donchian` h90 com lift<1 em 75–78% dos tickers
  (15–17 tickers individualmente significativos; OLS: coef mediano −3 a −5%, negativo em 83%);
  `exaustao_atr confirm 3–4` h90 e `mme tol3% persist alto` h90 na mesma direção.
- **`rsi` (sair do sobrevendido) + persist, h90**: lift>1 em ~70% dos tickers (mediana ~1,13),
  OLS +4–5 p.p. em 72–75% — comprar fraqueza confirmada é o espelho bullish da mesma reversão.
- **Dos achados do ^BVSP (Fase 3)**: `alto_volume` h90 contrário replicou em direção (68% dos
  tickers, nas duas famílias); gradiente do persist replicou fraco (58% dos tickers); `mma w26
  tol3%` **morreu** no painel (share 49–51% = moeda) — lição de comparações múltiplas.

### As duas lentes se complementam (e discordam)

| Lente | Acha | Risco |
|---|---|---|
| FDR (as 17) | evidência extrema concentrada em 1 ticker | ser só o regime da década daquele ticker |
| Replicação | estrutura rasa espalhada em 70 tickers | fator mercado comum inflando a contagem |

Nenhum item de uma lista aparece na outra.

## 5. Auditoria por indicador — candidato a descarte

Razão entre significâncias observadas e esperadas por acaso (logit, guardas aplicadas):

| indicador | utilizáveis | n_ev mediano | razão p<0,05 | razão p<0,01 | melhor p | FDR |
|---|---|---|---|---|---|---|
| **macd** | 98,6% | 76 | **0,25** | **0,29** | 8,7e-04 | 0 |
| vwap | 98,6% | 63 | 0,89 | 1,09 | 1,5e-06 | 1 |
| bollinger | 86,3% | 22 | 0,93 | 0,99 | 9,2e-04 | 0 |
| obv | 98,6% | 65 | 0,96 | 0,77 | 1,0e-04 | 0 |
| alto_volume | 98,3% | 35 | 0,97 | 0,99 | 1,7e-04 | 0 |
| exaustao_atr | 98,2% | 37 | 1,13 | 1,50 | 8,0e-05 | 0 |
| mma | 98,4% | 51 | 1,20 | 1,94 | 8,4e-08 | 9 |
| mme | 98,5% | 53 | 1,40 | 2,33 | 2,3e-09 | 7 |
| rsi | 97,7% | 18 | 1,60 | 2,44 | 5,9e-05 | 0 |
| donchian | 63,0% | 28 | **2,05** | **3,78** | 6,4e-05 | 0 |

**`macd` é o descarte claro pelo setup atual (fisher_p + n_eventos):** produz significâncias a
**1/4 da taxa do puro acaso** (13 observadas vs ~52 esperadas), em TODOS os horizontes (razões
0,46 / 0,00 / 0,29 — zero linhas significativas em h45 no painel inteiro), com melhor p de apenas
8,7e-04, lift mediano 1,012 e nenhuma descoberta FDR — mesmo com eventos abundantes (n_ev mediano
76, o maior do roster; não é falta de amostra, é ausência de associação). A razão abaixo de 1
reflete lift ≈ 1 em toda parte + o conservadorismo do Fisher exato.

**Ressalva registrada**: `macd persist=4 h20` foi um dos melhores combos da lente de
*replicação* (lift>1 em 70% dos tickers; OLS coef>0 em 77%) — consistência rasa que o Fisher
por-ticker nunca enxerga. Se futuras análises migrarem o critério para replicação, reavaliar.
Ganho do descarte: ~2,3% dos combos (5/215) + limpeza de leitura.

Secundários (nível do acaso, mas sem estar ABAIXO dele; manter em observação): `obv`,
`bollinger`, `alto_volume`, `vwap` — o vwap tem 1 descoberta FDR (UGPA3) que o segura por ora.

## 6. Próximos passos

1. **Walk-forward / out-of-sample** (juiz das duas lentes) — priorizar: reversão trimestral dos
   breakouts (donchian/exaustao/mme-tol3% h90), rsi+persist h90, macd persist4 h20 (teste de
   despedida antes do descarte).
2. Decidir o descarte do `macd` do roster (`config.INDICATORS`) — decisão pendente do usuário.
3. Ressalva permanente do painel: tickers compartilham o fator mercado; h90 em 10y ≈ 27
   trimestres não-sobrepostos — a amostra temporal efetiva é pequena.
