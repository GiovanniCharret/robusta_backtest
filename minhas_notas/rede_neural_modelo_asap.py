"""
================================================================================
REDE NEURAL DO ZERO — PREVENDO "FELICIDADE" A PARTIR DE SONO E EXERCÍCIO
================================================================================
 
Objetivo didático: mostrar EXATAMENTE o que acontece dentro de uma rede
neural simples (1 camada escondida), sem usar bibliotecas de alto nível
(sklearn, tensorflow, pytorch). Só numpy, pra você ver as contas.
 
Arquitetura escolhida (a mais simples que ainda é "rede neural" de verdade):
 
    entrada (2 neurônios)  ->  camada escondida (3 neurônios)  ->  saída (1 neurônio)
    [horas_sono, horas_exercicio]      ativação sigmoide           feliz (0 ou 1)
 
Cada seção do código tem comentários explicando o "porquê", não só o "como".
Pensado pra rodar em partes no terminal/REPL e você poder debugar cada etapa.
================================================================================
"""
 
import numpy as np
 
# Fixamos a semente aleatória (seed) só pra que, toda vez que você rodar esse
# script, os pesos iniciais aleatórios sejam os MESMOS. Isso facilita debug,
# porque o resultado fica reprodutível (senão cada execução dá um número
# diferente e fica difícil comparar).
np.random.seed(42)
 
 
# ------------------------------------------------------------------------------
# ETAPA 1: DADOS DE TREINO (o "histórico" que a rede vai usar pra aprender)
# ------------------------------------------------------------------------------
# Cada linha é uma pessoa/dia: [horas_de_sono, horas_de_exercicio]
# Isso é totalmente inventado pra fins didáticos — dados sintéticos.
X = np.array([
    [8.0, 1.0],   # dormiu bem, se exercitou -> feliz
    [7.5, 0.5],   # dormiu bem, exercício leve -> feliz
    [4.0, 0.0],   # dormiu pouco, não se exercitou -> infeliz
    [9.0, 2.0],   # dormiu muito, exercício alto -> feliz
    [3.0, 1.0],   # dormiu muito pouco, mesmo com exercício -> infeliz
    [6.0, 0.0],   # sono ok, mas zero exercício -> infeliz (limite)
    [8.5, 1.5],   # bom sono, bom exercício -> feliz
    [2.0, 0.0],   # sono péssimo, sem exercício -> infeliz
    [7.0, 1.0],   # sono ok, exercício ok -> feliz
    [5.0, 0.0],   # sono mediano, sem exercício -> infeliz
])
 
# y = rótulo verdadeiro (o "gabarito"). 1 = feliz, 0 = não feliz.
# Formato (N, 1) — coluna, não vetor linha — porque a matemática de matrizes
# que usamos abaixo (multiplicação matricial) exige essa forma.
y = np.array([
    [1],
    [1],
    [0],
    [1],
    [0],
    [0],
    [1],
    [0],
    [1],
    [0],
])
 
print("Shape de X (entradas):", X.shape)   # (10 exemplos, 2 features)
print("Shape de y (rótulos):", y.shape)    # (10 exemplos, 1 saída)
 
 
# ------------------------------------------------------------------------------
# ETAPA 1.5: NORMALIZAÇÃO (passo prático MUITO importante)
# ------------------------------------------------------------------------------
# Redes neurais aprendem melhor quando as entradas estão em escalas parecidas.
# Aqui as duas colunas já são "horas" (0-9 e 0-2), mas mesmo assim é boa
# prática normalizar. Vamos escalar cada coluna para o intervalo [0, 1]
# dividindo pelo valor máximo observado em cada coluna.
X_max = X.max(axis=0)      # valor máximo de cada coluna: [9.0, 2.0]
X_norm = X / X_max         # cada coluna agora fica entre 0 e 1
 
print("\nValores máximos por coluna (usados pra normalizar):", X_max)
print("X normalizado (primeiras 3 linhas):\n", X_norm[:3])
 
 
# ------------------------------------------------------------------------------
# ETAPA 2: FUNÇÕES DE ATIVAÇÃO
# ------------------------------------------------------------------------------
# A função sigmoide "espreme" qualquer número real para o intervalo (0, 1).
# É isso que permite interpretar a saída como "probabilidade de ser feliz".
#
# Fórmula:  sigmoid(x) = 1 / (1 + e^(-x))
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))
 
# Durante o treino (backpropagation) precisamos da DERIVADA da sigmoide,
# porque o gradient descent usa derivadas pra saber "pra que lado" ajustar
# os pesos. A derivada da sigmoide tem uma propriedade conveniente:
#   sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
# Por isso a função abaixo recebe "s" já como sigmoid(x), não o x cru.
def sigmoid_derivada(s):
    return s * (1.0 - s)
 
 
# ------------------------------------------------------------------------------
# ETAPA 3: INICIALIZAÇÃO DOS PESOS E VIESES (BIAS)
# ------------------------------------------------------------------------------
# A rede tem duas "camadas de pesos":
#   - pesos_entrada_oculta: conectam as 2 entradas aos 3 neurônios da camada
#     escondida -> matriz de shape (2, 3)
#   - pesos_oculta_saida: conectam os 3 neurônios ocultos ao neurônio de
#     saída -> matriz de shape (3, 1)
#
# Começamos com valores ALEATÓRIOS PEQUENOS (entre -1 e 1). Se começássemos
# com tudo zero, todos os neurônios aprenderiam a mesma coisa (problema
# conhecido como "quebra de simetria" / symmetry breaking).
n_entradas = 2   # horas_sono, horas_exercicio
n_ocultos  = 3   # tamanho da camada escondida (escolha livre; 3 é suficiente aqui)
n_saida    = 1   # feliz (0 ou 1)
 
pesos_entrada_oculta = np.random.uniform(-1, 1, size=(n_entradas, n_ocultos))
bias_oculta          = np.random.uniform(-1, 1, size=(1, n_ocultos))
 
pesos_oculta_saida   = np.random.uniform(-1, 1, size=(n_ocultos, n_saida))
bias_saida           = np.random.uniform(-1, 1, size=(1, n_saida))
 
print("\nPesos iniciais (entrada -> oculta):\n", pesos_entrada_oculta)
print("Pesos iniciais (oculta -> saída):\n", pesos_oculta_saida)
 
 
# ------------------------------------------------------------------------------
# ETAPA 4: HIPERPARÂMETROS DO TREINO
# ------------------------------------------------------------------------------
# taxa_aprendizado (learning rate): controla o TAMANHO do passo que damos
# ao ajustar os pesos a cada iteração. Muito alto -> a rede "pula" demais e
# não converge. Muito baixo -> aprende devagar demais.
taxa_aprendizado = 0.5
 
# epocas: quantas vezes a rede vê o dataset inteiro e se ajusta.
epocas = 5000
 
 
# ------------------------------------------------------------------------------
# ETAPA 5: LOOP DE TREINO (FORWARD PASS + BACKPROPAGATION + ATUALIZAÇÃO)
# ------------------------------------------------------------------------------
for epoca in range(epocas):
 
    # ---------- FORWARD PASS (propagação pra frente) ----------
    # 1) Soma ponderada entrada -> oculta:  z_oculta = X . W1 + b1
    z_oculta = np.dot(X_norm, pesos_entrada_oculta) + bias_oculta
    # 2) Aplica a ativação -> saída de cada neurônio oculto
    a_oculta = sigmoid(z_oculta)
 
    # 3) Soma ponderada oculta -> saída:  z_saida = a_oculta . W2 + b2
    z_saida = np.dot(a_oculta, pesos_oculta_saida) + bias_saida
    # 4) Ativação final -> essa é a PREVISÃO da rede (probabilidade 0-1)
    previsao = sigmoid(z_saida)
 
    # ---------- CÁLCULO DO ERRO ----------
    # Erro simples = valor real - valor previsto.
    # (Existem funções de perda mais robustas, tipo entropia cruzada, mas
    # erro linear já é suficiente pra fins didáticos e funciona bem aqui.)
    erro = y - previsao
 
    # A cada 500 épocas, imprimimos o erro médio absoluto pra acompanhar
    # o aprendizado (bom hábito de debug: você VÊ a rede melhorando).
    if epoca % 500 == 0:
        erro_medio = np.mean(np.abs(erro))
        print(f"Época {epoca:5d} | Erro médio absoluto: {erro_medio:.4f}")
 
    # ---------- BACKPROPAGATION (propagação do erro pra trás) ----------
    # A ideia: descobrir o quanto CADA peso contribuiu para o erro, usando
    # a regra da cadeia (chain rule) do cálculo diferencial.
 
    # Gradiente na camada de saída:
    # "quanto a previsão precisa mudar" * "quão sensível a sigmoide é aqui"
    delta_saida = erro * sigmoid_derivada(previsao)
 
    # Propagamos esse erro de volta pra camada oculta, multiplicando pelos
    # pesos que ligam oculta -> saída (transpostos, por causa da álgebra
    # de matrizes: precisamos "desfazer" a multiplicação original).
    erro_oculta = np.dot(delta_saida, pesos_oculta_saida.T)
    delta_oculta = erro_oculta * sigmoid_derivada(a_oculta)
 
    # ---------- ATUALIZAÇÃO DOS PESOS (gradient descent) ----------
    # Ajustamos cada peso na direção que REDUZ o erro, com passo
    # proporcional à taxa de aprendizado.
    pesos_oculta_saida   += np.dot(a_oculta.T, delta_saida) * taxa_aprendizado
    bias_saida           += np.sum(delta_saida, axis=0, keepdims=True) * taxa_aprendizado
 
    pesos_entrada_oculta += np.dot(X_norm.T, delta_oculta) * taxa_aprendizado
    bias_oculta          += np.sum(delta_oculta, axis=0, keepdims=True) * taxa_aprendizado
 
print("\nTreino concluído!\n")
 
 
# ------------------------------------------------------------------------------
# ETAPA 6: FUNÇÃO DE PREVISÃO (pra usar a rede já treinada em dados novos)
# ------------------------------------------------------------------------------
def prever_felicidade(horas_sono, horas_exercicio):
    """
    Recebe horas de sono e horas de exercício de UMA pessoa/dia e
    retorna a probabilidade prevista de ela estar feliz (0 a 1),
    além do rótulo final (0 ou 1) usando corte em 0.5.
    """
    # IMPORTANTE: precisamos normalizar a entrada nova com o MESMO X_max
    # usado no treino, senão a escala fica diferente do que a rede aprendeu.
    entrada = np.array([[horas_sono, horas_exercicio]]) / X_max
 
    oculta = sigmoid(np.dot(entrada, pesos_entrada_oculta) + bias_oculta)
    saida = sigmoid(np.dot(oculta, pesos_oculta_saida) + bias_saida)
 
    probabilidade = saida[0][0]
    rotulo = 1 if probabilidade >= 0.5 else 0
    return probabilidade, rotulo
 
 
# ------------------------------------------------------------------------------
# ETAPA 7: TESTE COM ALGUNS EXEMPLOS NOVOS (fora do treino)
# ------------------------------------------------------------------------------
casos_teste = [
    (8.0, 1.0),   # deveria prever feliz
    (3.5, 0.0),   # deveria prever infeliz
    (6.5, 0.8),   # caso "no meio", mais interessante de observar
]
 
print("---- TESTANDO A REDE TREINADA ----")
for sono, exercicio in casos_teste:
    prob, rotulo = prever_felicidade(sono, exercicio)
    status = "FELIZ" if rotulo == 1 else "NÃO FELIZ"
    print(f"Sono={sono}h, Exercício={exercicio}h -> "
          f"probabilidade={prob:.3f} -> previsão: {status}")