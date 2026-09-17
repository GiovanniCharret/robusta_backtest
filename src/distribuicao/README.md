# Tela de triagem diária

Gera um site estático com as listas de compra e venda do dia. O cálculo é o do projeto irmão
`robusta_market_analysis`, portado para cá em 17 de setembro de 2026 — a decisão e o que ficou
diferente estão em `planning/2026-09-17-alinhamento-distribuicao.md`.

Cada papel recebe um `distortion_ranking`, que soma:

```
(avaliação fundamentalista − 40) × −1  +  decil de Z_to_MMA50 × 4  +  decil de Z_to_MMA10 × 1
```

Valor **alto** significa preço esticado com fundamento fraco, e o papel vai para a lista de venda.
Valor **baixo** significa preço descontado com fundamento forte, e vai para a de compra. O nome da
coluna renomeada na saída (`Major->Long`) é herança do sistema antigo e **não** indica direção.

`Z_to_MMA{n}` é a distância até a média dividida pelo desvio-padrão móvel de 252 pregões dela
mesma: quantos desvios típicos, para aquele papel, a distância de hoje representa.

## Arquivos

| arquivo | papel |
|---|---|
| `gerar_tela.py` | a casca: roda o pipeline e monta a pasta publicada. Não calcula nada |
| `nucleo/` | o cálculo, portado do projeto irmão (ver abaixo) |
| `site/` | a página versionada: `index.html`, `ticker.html`, `assets/`, `carteira.json` |
| `tickers.csv` | os 70 papéis rastreados — única fonte do universo |
| `all_ticker_financial_indicators.xlsx` | cache dos fundamentos; a execução automática só lê |
| `saida/` | o que vai ao ar, montado do zero a cada execução (fora do controle de versão) |

### O núcleo

| módulo | papel |
|---|---|
| `config.py` | versão, janelas (9, 10, 26, 50, 150, 200), padronização (252), limiares da peneira, caminhos |
| `data.py` | **única fronteira de rede e disco**: Yahoo Finance, Fundamentus, lista e cache |
| `technical.py` | variação, médias, distâncias (`%_to_MMA{n}` e `Z_to_MMA{n}`), volatilidade, volume persistente, níveis de suporte e resistência, peneira de qualidade |
| `fundamental.py` | leitura e limpeza do Fundamentus, indicadores recalculados por preço, decis, nota final |
| `pipeline.py` | junta técnica e fundamentalista, calcula os decis entre papéis e o ranking |
| `persistence.py` | escreve `latest.json` e `latest.xlsx` com escrita atômica e guarda de execução degenerada |
| `qualidade_dados.py` | a peneira: histórico, liquidez, preço parado, volatilidade impossível |

## Como rodar

```powershell
cd src\distribuicao
python gerar_tela.py                      # o que a execução automática roda
python gerar_tela.py --refresh-fundamentos   # + raspa o Fundamentus e regrava o cache
```

**Esta pasta roda sozinha**, sem `PYTHONPATH` e sem o laboratório (`src/robusta_ml/`) no caminho de
importação. As dependências estão em `requirements.txt`.

**O artefato publicado é a pasta `saida/` inteira**, não só o `index.html`: a página busca
`./data/latest.json` por caminho relativo e fica vazia se a subpasta não subir junto.

## Três regras que parecem detalhe e não são

1. **A execução automática nunca raspa o Fundamentus.** O site bloqueia faixas de rede de
   datacenter; foi assim que a publicação do projeto irmão congelou em junho de 2026. Ela lê o
   cache versionado, e falha cedo se o cache não servir. A raspagem é manual, por
   `--refresh-fundamentos`, e o cache atualizado deve ser commitado.
2. **Preços ajustados por dividendos e desdobramentos** (`auto_adjust=True`), ao contrário do
   projeto irmão. Como nesse modo a fonte não envia a coluna de fechamento ajustado, `data.py` a
   repõe como cópia do fechamento — os níveis de suporte e resistência são calculados nela.
3. **Papel reprovado na peneira de qualidade não entra.** Histórico curto demais para
   `Z_to_MMA200` (que exige 451 pregões), liquidez baixa, preço parado ou volatilidade impossível
   tiram o papel da análise, porque série ruim fabrica exatamente o padrão que a distância mede.

## Verificação manual antes de publicar

1. `uv run pytest tests/test_gerar_tela.py tests/test_nucleo_*.py` — tudo verde.
2. `cd src\distribuicao; python gerar_tela.py` e conferir no log quantos papéis foram aprovados e
   quais foram recusados, com o motivo.
3. Servir a pasta e abrir no navegador, porque nenhum teste enxerga a página renderizada:
   ```powershell
   python -m http.server 8765 --directory src\distribuicao\saida
   ```
   Conferir: as duas listas preenchidas, a distância em percentual ao lado da padronizada, o botão
   de download funcionando, e `ticker.html?ticker=PETR4` mostrando régua e nota fundamentalista.

## Limitação herdada

A coluna de setor sai vazia (`posição setorial` aparece como travessão na página do papel). É um
comportamento do projeto de origem: o agrupamento por setor descarta a coluna que agrupa. O
subsetor está correto e é o que a página usa.
