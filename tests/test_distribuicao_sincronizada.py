"""
Guarda contra deriva entre o laboratório (`robusta_ml/`) e a cópia de produção
(`distribuicao/nucleo/`).

Por que este arquivo existe: duplicar código resolve o problema de empacotamento e cria outro —
alguém corrige um erro no laboratório, a tela diária continua publicando o comportamento antigo, e
nada avisa. Estes testes transformam essa deriva silenciosa em falha barulhenta.

Quando um deles quebrar, o conserto é **recopiar**, nunca editar a cópia à mão.
"""

import ast                                                  # analisar as importações de produção
import inspect                                              # comparar o código-fonte das funções
from pathlib import Path                                    # ler os arquivos dos dois lados
import pandas as pd                                         # conferir a lista de papéis
import pytest                                               # parametrização

from robusta_ml import config as config_lab
from robusta_ml import extremos
from distribuicao.nucleo import config as config_prod
from distribuicao.nucleo import faixas

# Módulos que são cópia LITERAL — comparação byte a byte.
MODULOS_COPIADOS = ["data.py", "target.py", "features_mma.py", "qualidade_dados.py"]

# Funções extraídas de `extremos.py` — comparação do código-fonte de cada uma.
FUNCOES_EXTRAIDAS = ["add_dist_zscore", "quantis_do_treino", "atribui_faixa",
                     "conta_episodios", "divide_por_calendario"]

# Constantes que a tela lê. O `config` de produção é enxuto de propósito, então não dá para comparar
# arquivo com arquivo — compara-se valor a valor.
CONSTANTES = ["TICKER_SUFFIX", "EXTREMOS_PERIOD", "DIST_JANELA", "DIST_HORIZONTE", "DIST_INDICE",
              "DIST_TOP_N", "EXTREMOS_VOL_LAG", "EXTREMOS_N_FAIXAS", "EXTREMOS_INICIO_TESTE",
              "SLOPE_LAG"]

LAB = Path("src/robusta_ml")
PROD = Path("src/distribuicao/nucleo")


@pytest.mark.parametrize("modulo", MODULOS_COPIADOS)
def test_modulo_copiado_e_identico(modulo):
    # Byte a byte: qualquer edição de um lado só derruba este teste.
    assert (PROD / modulo).read_text(encoding="utf-8") == (LAB / modulo).read_text(encoding="utf-8"), \
        f"{modulo} divergiu — recopie de robusta_ml/ em vez de editar a cópia"


@pytest.mark.parametrize("nome", FUNCOES_EXTRAIDAS)
def test_funcao_extraida_e_identica(nome):
    # O arquivo inteiro difere (produção só leva cinco das funções), então a comparação é por função.
    assert inspect.getsource(getattr(faixas, nome)) == inspect.getsource(getattr(extremos, nome)), \
        f"{nome} divergiu de robusta_ml/extremos.py"


@pytest.mark.parametrize("nome", CONSTANTES)
def test_constante_bate_com_o_laboratorio(nome):
    # O valor tem de ser o mesmo; o comentário ao redor dele não precisa ser.
    assert getattr(config_prod, nome) == getattr(config_lab, nome), \
        f"{nome} divergiu — a tela publicaria com parâmetro diferente do estudado"


def test_lista_de_papeis_bate_com_a_do_laboratorio():
    # A tela lê o csv de dentro da pasta; ele tem de refletir o xlsx que originou o estudo.
    prod = pd.read_csv("src/distribuicao/tickers.csv")["tickers"].dropna().tolist()
    lab = pd.read_excel("scripts legados/src/entrada/tickers_liquidos.xlsx"
                        )["tickers"].dropna().tolist()
    assert prod == lab


def test_producao_nao_importa_o_laboratorio():
    # A razão de existir da cópia. A verificação é sobre IMPORTAÇÕES, analisadas sintaticamente —
    # procurar o texto "robusta_ml" acusaria as docstrings que registram a proveniência, que são
    # justamente o que queremos manter escrito.
    for arquivo in Path("src/distribuicao").rglob("*.py"):
        for no in ast.walk(ast.parse(arquivo.read_text(encoding="utf-8"))):
            # `import robusta_ml` e afins.
            if isinstance(no, ast.Import):
                nomes = [a.name for a in no.names]
            # `from robusta_ml.x import y` — módulo é None em importações relativas.
            elif isinstance(no, ast.ImportFrom):
                nomes = [no.module or ""]
            else:
                continue
            for n in nomes:
                assert not n.startswith("robusta_ml"), \
                    f"{arquivo} ainda importa o laboratório ({n})"
