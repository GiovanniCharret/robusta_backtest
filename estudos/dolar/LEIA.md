# Roteiros da fase 3: as empresas dolarizadas (13/12/2026)

Registros, dados e vereditos em `planning/PLAN.md`, seções "REGISTRO — fase 3, etapa descritiva" até
"RESULTADO — fase 3, teste do dólar disparando". Rode da raiz do repositório, depois de `estudos/colados/baixa_pro.py`:

    $env:PYTHONPATH="src;estudos/colados;estudos/dolar"; uv run python estudos/dolar/<roteiro>.py ...

| etapa | roteiro | saída |
|---|---|---|
| descritiva: a receita dolarizada nos preços (baixa o dólar, `BRL=X`) | `dolar.py` | `src/output/dolar_descritivo.xlsx` |
| teste: o dólar disparando muda a leitura da v3? | `dolar_v3.py tempo` / `roda [blocos]` | `saida_v3.pkl` (fora do git) |

Veredito: sem sinal. Reabrir só com a classificação refinada (quem ganha com o dólar e quem ganha com a commodity).
