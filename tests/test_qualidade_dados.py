import numpy as np, pandas as pd
from robusta_ml.qualidade_dados import avalia_qualidade


def _precos(n=2000, preco=20.0, volume=1_000_000, repetidos=0.0, semente=1):
    # Série sintética com controle sobre a fração de dias com preço repetido (parado).
    rng = np.random.default_rng(semente)
    r = rng.normal(0.0004, 0.02, size=n)
    # zera a variação de uma fração dos dias → preço "parado", o artefato que queremos detectar.
    if repetidos > 0:
        r[rng.random(n) < repetidos] = 0.0
    close = preco * np.exp(np.cumsum(r))
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close, "Low": close,
                         "Close": close, "Volume": float(volume)}, index=idx)


def test_papel_bom_e_aprovado():
    q = avalia_qualidade(_precos())
    assert q["aprovado"] is True
    assert q["motivos"] == []
    # as medidas que sustentam a decisão vêm junto, para auditoria.
    for c in ("pregoes", "volume_financeiro_mediano", "fracao_preco_parado", "volatilidade_anual"):
        assert c in q


def test_reprova_preco_parado_demais():
    # O caso SUZB3/TEND3: papel que repete o preço fabrica reversão à média artificial.
    q = avalia_qualidade(_precos(repetidos=0.45))
    assert q["aprovado"] is False
    assert any("parado" in m for m in q["motivos"])


def test_reprova_liquidez_baixa():
    # Volume financeiro diário mediano abaixo do mínimo (preço x quantidade).
    q = avalia_qualidade(_precos(preco=2.0, volume=1000))
    assert q["aprovado"] is False
    assert any("liquidez" in m for m in q["motivos"])


def test_reprova_volatilidade_impossivel():
    # O caso CMIG4/CPFE3: volatilidade anual absurda denuncia desdobramento não ajustado.
    p = _precos()
    # injeta um único retorno gigante, como faria um desdobramento não tratado.
    p.iloc[500, p.columns.get_loc("Close")] = p["Close"].iloc[499] * 10
    q = avalia_qualidade(p)
    assert q["aprovado"] is False
    assert any("volatilidade" in m for m in q["motivos"])


def test_reprova_historico_curto():
    q = avalia_qualidade(_precos(n=200))
    assert q["aprovado"] is False
    assert any("histórico" in m for m in q["motivos"])


def test_treino_util_desconta_aquecimento_e_janela_de_teste():
    # O número que importa não é "quantos pregões o papel tem", e sim quantos SOBRAM para treinar
    # depois de descontar o aquecimento (média móvel + desvio móvel) e o período reservado ao teste.
    from robusta_ml.qualidade_dados import treino_util
    idx = pd.bdate_range("2015-01-01", periods=2000)
    # 2000 pregões, teste a partir de 2021 → o que vem antes menos o aquecimento (200 + 252 − 1).
    antes = int((idx < pd.Timestamp("2021-01-01")).sum())
    assert treino_util(idx, janela_max=200, vol_lag=252, data_inicio_teste="2021-01-01") == antes - 451
    # aquecimento maior que o histórico anterior ao corte → zero, nunca negativo.
    assert treino_util(idx, janela_max=2000, vol_lag=2000, data_inicio_teste="2021-01-01") == 0


def _termina_hoje(p, fim="2026-08-21"):
    # Reindexa a série para TERMINAR na data dada — é assim que os papéis reais chegam: o histórico
    # curto começa tarde, não termina cedo. Sem isso o teste mede a coisa errada.
    p = p.copy()
    p.index = pd.bdate_range(end=pd.Timestamp(fim), periods=len(p))
    return p


def test_reprova_treino_util_insuficiente():
    # O caso HAPV3: 2.069 pregões parecem bastar, mas o papel só começou em 2018. Com teste a
    # partir de 2021 sobram ~679 antes do corte, e o aquecimento (200 + 252 − 1) come 451 deles.
    # Restam ~228 pregões para cortar dez decis — 23 observações por decil, sem significado.
    p = _termina_hoje(_precos(n=2069))
    q = avalia_qualidade(p, janela_max=200, vol_lag=252,
                         data_inicio_teste="2021-01-01", min_treino_util=750)
    assert q["aprovado"] is False
    assert any("treino" in m for m in q["motivos"])
    # a medida entra no relatório, para a decisão ser auditável.
    assert q["treino_util"] < 750


def test_papel_longo_passa_no_treino_util():
    # Histórico de 26 anos terminando hoje: sobra treino de sobra mesmo com o aquecimento mais caro.
    p = _termina_hoje(_precos(n=6687))
    q = avalia_qualidade(p, janela_max=200, vol_lag=252,
                         data_inicio_teste="2021-01-01", min_treino_util=750)
    assert q["aprovado"] is True
    assert q["treino_util"] >= 750


def test_acumula_varios_motivos():
    # Um papel pode falhar por mais de uma razão, e todas devem ser reportadas.
    q = avalia_qualidade(_precos(n=150, preco=1.0, volume=100, repetidos=0.5))
    assert q["aprovado"] is False
    assert len(q["motivos"]) >= 3
