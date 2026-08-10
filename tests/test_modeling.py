# warnings para provar que os avisos crus do statsmodels não vazam.
import warnings
# pandas/numpy para plantar uma relação conhecida entre dummy e alvo.
import pandas as pd
import numpy as np
# Categoria do aviso de separação perfeita (checamos que não escapa).
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
# As funções sob teste (fits + associação 2×2).
from robusta.modeling import fit_logit, fit_ols, contingency_metrics


# Teste: relação positiva plantada → coef positivo, family logit, status ok.
def test_fit_logit_recovers_positive_relationship():
    """
    Por quê: se a dummy realmente prevê o alvo binário, o coeficiente logístico
    deve ser positivo — prova de que o fit lê o sinal.

    Lógica: Entrada (alvo ≈ dummy) → Fase 1 fit → Fase 2 asserts → Saída.
    """
    # Entrada: 200 linhas; dummy alterna; alvo = dummy na maioria das vezes.
    n = 200
    x = np.tile([0, 1], n // 2)
    y = x.copy()
    # Introduz discordância determinística. Passo ÍMPAR (7) é essencial: cai em índices
    # de ambas as paridades, então alguns dias com x=1 recebem y=0. Um passo par (ex.: 10)
    # só invertia dias x=0, deixando TODO x=1 com y=1 → separação quase-perfeita, que não
    # converge (viraria status "nao_convergiu", não o "ok" que este teste exige).
    y[::7] = 1 - y[::7]
    df = pd.DataFrame({"y_20d": y, "mma_w20_t0.0_break": x})
    # Fase 1: ajusta a logística.
    res = fit_logit(df, y_col="y_20d", x_cols=["mma_w20_t0.0_break"])
    # Fase 2: convergiu, family correta, coeficiente positivo, contagens corretas.
    assert res["status"] == "ok" and res["family"] == "logit"
    assert res["coef"] > 0
    assert res["n"] == n and res["n_eventos"] == n // 2
    # Saída: r2 é um número (não NaN).
    assert res["r2"] == res["r2"]


# Teste: sem eventos → status sem_eventos, sem tentar ajustar.
def test_fit_logit_no_events_returns_status():
    """
    Por quê: a dummy de rompimento pode não ter nenhum 1 numa fatia; o fit deve
    degradar com elegância, não quebrar o sweep.

    Lógica: Entrada (dummy toda 0) → Fase 1 fit → Fase 2 status → Saída.
    """
    # Entrada: alvo variado, dummy constante em 0.
    df = pd.DataFrame({"y_20d": [0, 1, 0, 1, 1, 0], "x": [0, 0, 0, 0, 0, 0]})
    # Fase 1: tenta ajustar.
    res = fit_logit(df, y_col="y_20d", x_cols=["x"], min_events=5)
    # Fase 2: marcado como sem_eventos, métricas NaN.
    assert res["status"] == "sem_eventos"
    assert np.isnan(res["r2"])
    # Saída: contagem de eventos é zero.
    assert res["n_eventos"] == 0


# Teste: OLS sobre alvo contínuo → R² clássico e accuracy NaN.
def test_fit_ols_returns_classic_r2_and_nan_accuracy():
    """
    Por quê: a família OLS roda sobre o retorno contínuo (ret_{h}d) e entrega o R²
    clássico dos materiais de regressão; accuracy não se aplica.

    Lógica: Entrada (ret com efeito plantado da dummy) → Fase 1 fit_ols → Fase 2 asserts → Saída.
    """
    # Entrada: dummy alterna; retorno maior quando dummy=1 (efeito positivo) + ruído determinístico.
    n = 200
    x = np.tile([0, 1], n // 2)
    ret = 0.01 * x + 0.001 * np.sin(np.arange(n))
    df = pd.DataFrame({"ret_20d": ret, "mma_w20_t0.0_break": x})
    # Fase 1: ajusta o OLS sobre o retorno contínuo.
    res = fit_ols(df, y_col="ret_20d", x_cols=["mma_w20_t0.0_break"])
    # Fase 2: family correta, coef positivo, R² no intervalo [0,1], accuracy NaN.
    assert res["status"] == "ok" and res["family"] == "ols"
    assert res["coef"] > 0
    assert 0.0 <= res["r2"] <= 1.0
    assert np.isnan(res["accuracy"])


# Lacuna TESTES.md #20 (ALTA): separação perfeita no logit → separacao/erro, sem derrubar.
def test_fit_logit_perfect_separation():
    """
    Por quê: o design (§8) exige capturar PerfectSeparationError e NUNCA propagar
    exceção (o sweep não pode cair por um modelo ruim). Aceita 'separacao' ou
    'erro' (varia por versão do statsmodels), mas sempre com métricas NaN.

    Lógica: Entrada (y == x perfeitamente) → Fase 1 fit → Fase 2 status de borda → Saída.
    """
    # Entrada: 40 linhas, dummy prevê o alvo 100% (separação perfeita).
    x = [0] * 20 + [1] * 20
    df = pd.DataFrame({"y_20d": x, "x": x})
    # Fase 1: tenta ajustar (não pode lançar exceção para fora).
    res = fit_logit(df, y_col="y_20d", x_cols=["x"], min_events=5)
    # Fase 2: status de borda esperado e r2 NaN.
    assert res["status"] in {"separacao", "erro"}
    assert np.isnan(res["r2"])


# Separação perfeita: status preciso 'separacao' (não o balde genérico 'erro') e SEM vazar o aviso cru.
def test_fit_logit_perfect_separation_flagged_and_silenced():
    """
    Por quê: quando a dummy prevê o alvo 100% (separação perfeita), o statsmodels 0.14.x
    NÃO lança mais PerfectSeparationError — ele dispara ~18 PerfectSeparationWarning e a
    logística falha adiante, caindo no balde genérico 'erro'. Isso é impreciso (mistura
    separação com qualquer falha numérica) e polui o terminal. O tratamento: transformar o
    aviso em sinal controlado → status 'separacao' (preciso) e nenhum aviso cru escapando.

    Lógica: Entrada (y == x, separação perfeita) → Fase 1 fit capturando avisos → Fase 2 status/silêncio → Saída.
    """
    # Entrada: 40 linhas, dummy prevê o alvo 100%.
    x = [0] * 20 + [1] * 20
    df = pd.DataFrame({"y_20d": x, "x": x})
    # Fase 1: ajusta gravando quaisquer avisos emitidos.
    with warnings.catch_warnings(record=True) as caught:
        # Registra todos os avisos (não filtra), para provar que nenhum vaza.
        warnings.simplefilter("always")
        res = fit_logit(df, y_col="y_20d", x_cols=["x"], min_events=5)
    # Fase 2: status PRECISO de separação (não o genérico 'erro'), com r2 NaN.
    assert res["status"] == "separacao"
    assert np.isnan(res["r2"])
    # Saída: nenhum PerfectSeparationWarning cru escapou de fit_logit.
    assert not any(issubclass(w.category, PerfectSeparationWarning) for w in caught)


# Não-convergência (separação quase-perfeita): MLE não converge → nao_convergiu, sem confiar no ajuste.
def test_fit_logit_non_convergence_flagged():
    """
    Por quê: quando TODOS os eventos (x=1) caem no mesmo lado do alvo mas os não-eventos
    variam, o statsmodels NÃO lança PerfectSeparationError — o coeficiente diverge e o
    otimizador estoura o maxiter (ConvergenceWarning), retornando um resultado com
    coef/p-valor sem sentido. Esse caminho não pode sair como 'ok' (seria confiar num
    número inválido); deve ser marcado 'nao_convergiu' com métricas NaN, filtrável no ranking.

    Lógica: Entrada (8 eventos, todos y=1; não-eventos meio-a-meio) → Fase 1 fit → Fase 2 status → Saída.
    """
    # Entrada: 100 não-eventos (50 subiram, 50 não) + 8 eventos TODOS com alta → separação quase-perfeita.
    x = [0] * 100 + [1] * 8
    y = [0] * 50 + [1] * 50 + [1] * 8
    df = pd.DataFrame({"y_20d": y, "x": x})
    # Fase 1: tenta ajustar (não pode lançar exceção nem sair como 'ok').
    res = fit_logit(df, y_col="y_20d", x_cols=["x"], min_events=5)
    # Fase 2: marcado como nao_convergiu (não 'ok'), com r2 NaN.
    assert res["status"] == "nao_convergiu"
    assert np.isnan(res["r2"])
    # Saída: contagem de eventos preservada (o descarte é do ajuste, não dos dados).
    assert res["n_eventos"] == 8


# Lacuna TESTES.md #23 (MÉDIA): min_events na fronteira (`<` vs `<=`).
def test_fit_logit_min_events_boundary():
    """
    Por quê: a regra é `n_eventos < min_events`; travar os dois lados da fronteira
    evita um off-by-one que descartaria (ou aceitaria) modelos errados.

    Lógica: Entrada (exatamente 5 eventos) → Fase 1 dois min_events → Fase 2 compara → Saída.
    """
    # Entrada: 40 linhas, 5 eventos exatos; alvo varia e não é separável nos eventos.
    x = [1] * 5 + [0] * 35
    y = [1, 0] * 20
    df = pd.DataFrame({"y_20d": y, "x": x})
    # Fase 1: com min_events=5 (5<5 falso) NÃO bloqueia por falta de eventos.
    assert fit_logit(df, "y_20d", ["x"], min_events=5)["status"] != "sem_eventos"
    # Fase 2/Saída: com min_events=6 (5<6) bloqueia como sem_eventos.
    assert fit_logit(df, "y_20d", ["x"], min_events=6)["status"] == "sem_eventos"


# Lacuna TESTES.md #25 (MÉDIA): schema idêntico entre logit e ols (o sweep empilha as linhas).
def test_logit_and_ols_share_schema():
    """
    Por quê: o sweep empilha linhas de logit e ols num único DataFrame; as chaves
    dos dois dicionários precisam ser idênticas.

    Lógica: Entrada (df com y e ret) → Fase 1 os dois fits → Fase 2 comparar chaves → Saída.
    """
    # Entrada: dummy alterna; y binário e ret contínuo derivados dela.
    n = 40
    x = np.tile([0, 1], n // 2)
    df = pd.DataFrame({"y_20d": x, "ret_20d": 0.01 * x, "x": x})
    # Fase 1: roda as duas famílias (caminho de borda/feliz não importa para o schema).
    klogit = set(fit_logit(df, "y_20d", ["x"]).keys())
    kols = set(fit_ols(df, "ret_20d", ["x"]).keys())
    # Fase 2/Saída: mesmas chaves nos dois dicionários.
    assert klogit == kols


# Associação 2×2: odds ratio e lift batem com a tabela de contingência conhecida.
def test_contingency_metrics_matches_known_table():
    """
    Por quê: a tabela 2×2 (rompimento × alta) dá odds ratio e lift interpretáveis,
    à prova de falha. Plantamos uma tabela conhecida e conferimos os valores exatos.

    Lógica: Entrada (2×2 plantada) → Fase 1 contingency_metrics → Fase 2 OR/lift/Fisher → Saída.
    """
    # Entrada: x=1 em 50 dias (40 subiram, 10 não); x=0 em 50 dias (20 subiram, 30 não).
    x = [1] * 50 + [0] * 50
    y = [1] * 40 + [0] * 10 + [1] * 20 + [0] * 30
    df = pd.DataFrame({"y_10d": y, "xb": x})
    # Fase 1: calcula as métricas 2×2.
    res = contingency_metrics(df, "y_10d", ["xb"])
    # Fase 2: odds ratio = (40*30)/(10*20) = 6.0.
    assert round(res["odds_ratio"], 3) == 6.0
    # Fase 2: lift = P(alta|romp)/P(alta) = (40/50)/(60/100) = 1.333.
    assert round(res["lift"], 3) == 1.333
    # Saída: Fisher exato significativo.
    assert res["fisher_p"] < 0.05


# Associação 2×2: sem eventos → tudo NaN (à prova de falha, sem quebrar).
def test_contingency_metrics_no_events_nan():
    """
    Por quê: como o fit, a associação deve degradar com elegância quando não há
    rompimentos suficientes — nunca lançar exceção.

    Lógica: Entrada (dummy toda 0) → Fase 1 contingency_metrics → Fase 2 NaN → Saída.
    """
    # Entrada: alvo varia, dummy constante em 0.
    df = pd.DataFrame({"y_10d": [0, 1, 0, 1, 1, 0], "xb": [0, 0, 0, 0, 0, 0]})
    # Fase 1: tenta calcular com min_events padrão.
    res = contingency_metrics(df, "y_10d", ["xb"], min_events=5)
    # Fase 2/Saída: as três métricas são NaN.
    assert np.isnan(res["odds_ratio"]) and np.isnan(res["lift"]) and np.isnan(res["fisher_p"])
