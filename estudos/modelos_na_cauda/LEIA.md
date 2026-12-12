# Roteiros dos estudos de modelos na cauda (01 e 02/12/2026)

Recuperados do histórico da conversa em 12/12/2026, porque a pasta temporária onde rodaram foi apagada. Os registros,
os dados e os vereditos estão em `planning/DIARIO_MODELOS_NA_CAUDA.md`; as páginas, em `planning/html/`.
Rode da raiz do repositório, com `src` e esta pasta no caminho:

    $env:PYTHONPATH="src;estudos/modelos_na_cauda"; uv run python estudos/modelos_na_cauda/<roteiro>.py ...

Os dados (`*.pkl`) e as séries sorteadas (`*_blocos/`) são gravados aqui e ficam fora do git. Baixe de novo antes de
rodar: os resultados mudam um pouco com os pregões novos.

| estudo | roteiros | página |
|---|---|---|
| grade do KNN, uma média por vez, papéis até 2021 | `baixa_cem.py`, `grade.py`, `grade_run.py`, `le_grade.py`, `monta_grade.py`, `grade_tpl.html` | `knn_grade_uma_media.html` |
| piloto de tempo dos sete modelos | `piloto_modelos.py` | — |
| KNN no decil 0 da v4 | `v4_run.py`, `faz_v4.py`, `le_v4.py` (a montagem da página não foi recuperada) | `knn_decil0_v4.html` |
| cinco modelos no Ibovespa contra os decis 0, 1 e 2 | `ibov.py`, `le_ibov.py`, `chk_log.py`, `monta_ibov.py`, `ibov_tpl.html` | `modelos_ibovespa_decis.html` |
| KNN do Ibovespa com seis k | `ibov_k.py`, `le_k.py`, `monta_k.py` | `knn_ibovespa_por_k.html` |
| KNN de k = 5 só com a média de 90 (rejeitado) | `knn90.py`, `le_knn90.py` | — |
| KNN do Ibovespa com as médias duas a duas | `pares.py`, `le_pares.py`, `monta_pares.py` | `knn_ibovespa_pares.html` |

`knn_tpl.html` carrega os estilos comuns às páginas.
