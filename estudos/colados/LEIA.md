# Roteiros do estudo "papéis colados ao setor" (13/12/2026)

Registros, dados e vereditos em `planning/PLAN.md`, das seções "PRÉ-REGISTRO — os papéis colados no setor e no Ibovespa"
até "v3.2 NA TELA". Rode da raiz do repositório:

    $env:PYTHONPATH="src;estudos/colados"; uv run python estudos/colados/<roteiro>.py ...

Os dados (`*.pkl`) e as séries sorteadas (`blocos*/`) ficam fora do git. Baixe de novo antes de rodar.

| etapa | roteiros |
|---|---|
| dados da lista (95 papéis e Ibovespa) | `baixa.py` |
| varredura barata: casos (a) e (b), Ibovespa e setor | `colados.py`, `le.py` |
| o colado que se descolou como venda (com e sem classes irmãs: `SEM_IRMAS=1`) | `vende.py`, `le_vende.py` |
| réplica nos papéis fora da lista | `baixa_fora.py`, `fora.py`, `le_fora.py` |
| exportação para a v3.2 e a v6 da tela (`estudo/colados_v32.csv`, `colados_correlacoes.csv`) | `exporta_v32.py` |
| lista pro e grupos do usuário: dados, correlação com o grupo (grava a coluna na planilha), o teste e a leitura | `baixa_pro.py`, `correlacoes_pro.py`, `vende_pro.py`, `le_pro.py` |

Desde 13/12/2026, `exporta_v32.py` lê `dados_pro.pkl` (rode `baixa_pro.py` antes) e usa os grupos do usuário e a
controladora; o que ele grava no repositório de publicação é o que a v3.2 e a tela da v6 leem.
