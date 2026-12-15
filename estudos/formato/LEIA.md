# Roteiros do bloco A: o formato da queda e a saída da faixa (14/12/2026)

Registros, dados e vereditos em `planning/PLAN.md`, seções "PRÉ-REGISTRO — o formato da queda" até "PRODUÇÃO — v3.3".
Rode da raiz, depois de `estudos/colados/baixa_pro.py`:

    $env:PYTHONPATH="src;estudos/colados;estudos/formato"; uv run python estudos/formato/<roteiro>.py ...

| etapa | roteiros | saída |
|---|---|---|
| o formato da queda (blocos, duração, velocidade, seis pares) | `formato.py tempo` / `roda [blocos]`, `le_formato.py` | `src/output/formato_da_queda_resultado.xlsx` |
| sair da faixa como gatilho | `saida.py tempo` / `roda [blocos]` | `saida_saida.pkl` (fora do git) |
| exportação para a v3.3 da tela | `exporta_v33.py` (precisa de `saida.pkl` e `saida_saida.pkl`) | `estudo/formato_*.csv` lá |
