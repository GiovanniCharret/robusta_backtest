from pathlib import Path
import numpy as np
import pandas as pd
from robusta_ml import config
from robusta_ml.data import load_prices
from robusta_ml.target import add_forward_returns
from robusta_ml.features_mma import build_features
from robusta_ml.collinearity import drop_near_constant, prune_by_vif
from robusta_ml.ml_model import temporal_split, standardize, fit_ols, evaluate, directional_report
from robusta_ml.binning import transform_dist_bins, bin_labels
from robusta_ml.viz import surrogate_tree, render_tree


def run_pipeline(prices, windows, tols, persists, horizons, slope_lag,
                 min_events, test_frac, vif_threshold, standardize_dummies,
                 bin_dist=False, dist_bins_max_leaf=3, dist_bin_min_leaf=0.05):
    """
    Orquestrar o pipeline de ML completo (features → colinearidade → OLS → avaliação) por horizonte.

    Por que existe: esta função é o ponto de integração final do projeto — junta todos os módulos
    já testados isoladamente (features_mma, target, collinearity, ml_model) numa única execução
    pura (sem I/O), o que a torna testável offline com preços sintéticos. É a peça que falta para
    transformar os módulos soltos num pipeline real, e é chamada tanto pelos testes quanto por
    `main()` (que adiciona o I/O de rede e o relatório em disco).

    Entrada: prices (DataFrame OHLCV), windows/tols/persists (grades de parâmetros da mma),
    horizons (lista de horizontes em dias), slope_lag (janela do slope contínuo), min_events
    (mínimo de eventos para reter uma dummy), test_frac (fração reservada para teste),
    vif_threshold (limite de VIF para poda de colinearidade), standardize_dummies (padronizar
    ou não as colunas dummy antes do OLS).

    Fase 1: construir as features de mma (contínuas + gatilhos) sobre uma cópia de `prices`,
            usando `build_features`, que devolve o df enriquecido e a lista `feats` com os
            nomes das colunas de feature (exclui colunas de valor e OHLCV).
    Fase 2: adicionar os retornos futuros (`ret_{h}d`) para todos os horizontes pedidos, via
            `add_forward_returns` — cada horizonte gera sua própria coluna-alvo.
    Fase 3: para cada horizonte h, isoladamente:
        3.1: selecionar apenas as colunas de feature + a coluna-alvo `ret_{h}d`, descartar
             linhas com qualquer NaN (`dropna`) — isso remove o warm-up das médias móveis
             (janela ainda não preenchida) e a cauda sem retorno futuro conhecido (últimos h dias)
             — e converter tudo para float64 (as dummies de gatilho vêm como Int8 "nullable" de
             `build_features`; misturadas com colunas float64 dariam dtype "object" no OLS).
        3.2: reindexar (reset_index) para que os índices posicionais usados no split temporal
             sejam contíguos e comecem em 0.
        3.3: dividir treino/teste respeitando o embargo = h (o próprio horizonte, para não
             vazar informação futura do treino para o teste), via `temporal_split`.
        3.4: separar X (features) e y (retorno-alvo) e fatiar treino/teste pelos índices.
        3.5: podar colinearidade SOMENTE no treino (evita vazamento de informação do teste
             na decisão de quais colunas manter): primeiro `drop_near_constant` (remove
             colunas sem variância e dummies com poucos eventos), depois `prune_by_vif`
             (remove iterativamente a coluna com maior VIF até todas ficarem abaixo do limite).
        3.6: aplicar exatamente o mesmo conjunto de colunas remanescentes (`kept`) ao teste,
             garantindo que treino e teste tenham o mesmo espaço de features.
        3.7: identificar quais das colunas mantidas são dummies (nome contém "state",
             "signal" ou "persist") para decidir se `standardize` deve ou não padronizá-las.
        3.8: padronizar treino e teste usando estatísticas do treino (`standardize`), ajustar
             o modelo OLS (`fit_ols`) e calcular as métricas treino/teste (`evaluate`).
        3.9: montar a tabela de coeficientes (`coefs`): feature, coeficiente e p-valor,
             ordenada por magnitude do coeficiente (maior efeito absoluto primeiro).
    Fase 4: agregar o relatório de cada horizonte (métricas + colunas dropadas + coefs) num
            dicionário indexado por h.

    Saída: dict[int, dict] — uma entrada por horizonte, cada uma com r2_train, r2_test,
    n_train, n_test, dropped_near_constant (lista de nomes), dropped_vif (lista de nomes)
    e coefs (DataFrame feature|coef|p_value).
    """
    # Fase 1: construir features de mma sobre uma cópia de prices (não altera o df original do chamador).
    df, feats = build_features(prices.copy(), windows, tols, persists, slope_lag)

    # Fase 2: adicionar as colunas de retorno futuro (ret_{h}d) para todos os horizontes.
    df = add_forward_returns(df, horizons)

    # Dicionário de saída: um relatório por horizonte.
    reports = {}

    # Fase 3: processar cada horizonte de forma independente (features + colinearidade + modelo).
    for h in horizons:
        # Colunas relevantes para este horizonte: todas as features + o alvo deste h.
        cols = feats + [f"ret_{h}d"]
        # Fase 3.1-3.2: descartar linhas com NaN (warm-up e cauda sem alvo), reindexar e
        # converter tudo para float64 — as colunas de gatilho (state/signal/persist) vêm de
        # build_features como Int8 "nullable"; misturadas com colunas float64 (dist/slope),
        # o resultado ficaria em dtype "object" e quebraria o OLS do statsmodels mais adiante.
        d = df[cols].dropna().reset_index(drop=True).astype(float)
        # Total de amostras válidas após o dropna.
        n = len(d)
        # Fase 3.3: dividir treino/teste com embargo igual ao horizonte (evita look-ahead).
        train_idx, test_idx = temporal_split(n, embargo=h, test_frac=test_frac)
        # Fase 3.4: separar alvo (y) e preditores (X) do DataFrame já limpo.
        y = d[f"ret_{h}d"]
        X = d[feats]
        # Bordas dos bins por coluna de dist (vazio se binning desligado; preenchido abaixo).
        dist_edges = {}
        # Fase 3.4b: binning supervisionado da mma_dist (opcional). Os cortes são achados SÓ no
        # treino (alvo = direção sobe/desce) e aplicados a treino+teste, substituindo a dist
        # contínua por dummies de faixa — sem vazamento (mesma disciplina do standardize).
        if bin_dist:
            # Direção binária do treino (retorno >= 0 = sobe) para guiar os cortes.
            y_dir_train = (y.iloc[train_idx].values >= 0).astype(int)
            # Substitui as colunas mma_dist_* por seus bins one-hot; guarda as bordas achadas.
            X, _feats_binned, dist_edges = transform_dist_bins(X, train_idx, y_dir_train, feats,
                                                               dist_bins_max_leaf, dist_bin_min_leaf)
        # Fatia de X restrita ao treino (usada para decidir quais colunas manter).
        X_train_full = X.iloc[train_idx]

        # Fase 3.5: poda de colinearidade SÓ no treino (evita vazamento na seleção de features).
        # Passo 1: remover colunas constantes/dummies raras.
        X_train_nc, dropped_nc = drop_near_constant(X_train_full, min_events)
        # Passo 2: remover iterativamente colunas com VIF acima do limite.
        X_train_vif, dropped_vif, _vif = prune_by_vif(X_train_nc, vif_threshold)
        # Lista final de colunas mantidas após as duas podas.
        kept = list(X_train_vif.columns)

        # Fase 3.7: identificar quais colunas mantidas são dummies (state/signal/persist/bin no nome).
        dummy_cols = [c for c in kept if "state" in c or "signal" in c or "persist" in c or "_bin" in c]

        # Fase 3.6 e 3.8: padronizar treino (colunas podadas) e teste (mesmas colunas) usando
        # estatísticas do treino; treino e teste ficam com o mesmo espaço de features.
        Xtr_std, Xte_std = standardize(
            X_train_vif, X.iloc[test_idx][kept], dummy_cols, standardize_dummies)

        # Fase 3.8: ajustar o modelo OLS no treino padronizado.
        res = fit_ols(Xtr_std, y.iloc[train_idx])
        # Fase 3.8: calcular métricas de treino e teste (R², tamanhos das amostras).
        metrics = evaluate(res, Xtr_std, y.iloc[train_idx], Xte_std, y.iloc[test_idx])

        # Fase 3.9: montar tabela de coeficientes ordenada pela magnitude do efeito.
        coefs = pd.DataFrame({"feature": res.params.index,
                              "coef": res.params.values,
                              "p_value": res.pvalues.values}).sort_values(
            "coef", key=lambda s: s.abs(), ascending=False)

        # Relatório direcional (sobe/desce) fora da amostra — complementa o R² de teste.
        direction = directional_report(res, Xte_std, y.iloc[test_idx])

        # Fase 4: agregar o relatório deste horizonte no dicionário de saída.
        reports[h] = {**metrics, "dropped_near_constant": dropped_nc,
                      "dropped_vif": [c for c, _ in dropped_vif], "coefs": coefs,
                      "direction": direction, "dist_edges": dist_edges}

    # Saída: dicionário com um relatório completo por horizonte.
    return reports


def run_pipeline_multi(prices_list, windows, tols, persists, horizons, slope_lag,
                       min_events, test_frac, vif_threshold, standardize_dummies,
                       bin_dist=False, dist_bins_max_leaf=3, dist_bin_min_leaf=0.05):
    """
    Versão POOLED de run_pipeline: ajusta UM modelo sobre as linhas de vários tickers empilhadas.

    Por que existe: "aumentar a base" empilhando tickers testa se mais dados melhoram a
    generalização. dist/slope são razões (scale-free) e state/signal/persist são 0/1, então
    empilhar entre papéis é coerente (mesma escala). Mantém a MESMA disciplina anti-vazamento do
    run_pipeline, mas o split é feito POR ticker (treino = passado de cada um, teste = recente de
    cada um) e só então empilhado — nenhum futuro de nenhum ticker entra no treino.

    Entrada: prices_list (lista de DataFrames OHLCV, um por ticker) + os mesmos parâmetros do
    run_pipeline. Saída: dict[int, dict] por horizonte (mesmo schema do run_pipeline).
    Fase 1: por ticker, construir features + retornos futuros (feats é idêntico entre tickers).
    Fase 2: por horizonte, split POR ticker (embargo=h) e empilhar treino/teste separadamente.
    Fase 3: (opcional) binning da dist com cortes no treino POOLED; poda de colinearidade e
            padronização no treino pooled; ajustar OLS; avaliar (R² + direcional).
    """
    # Fase 1: features + retornos por ticker (feats é o mesmo para todos, mesma grade).
    per_ticker = []
    feats = None
    for prices in prices_list:
        df, feats = build_features(prices.copy(), windows, tols, persists, slope_lag)
        df = add_forward_returns(df, horizons)
        per_ticker.append(df)

    # Dicionário de saída: um relatório por horizonte.
    reports = {}
    # Fase 2: processar cada horizonte, empilhando os tickers.
    for h in horizons:
        # Acumuladores das fatias de treino/teste de cada ticker.
        Xtr_parts, ytr_parts, Xte_parts, yte_parts = [], [], [], []
        for df in per_ticker:
            # Limpar NaN (warm-up + cauda) e reindexar, como no pipeline de 1 ticker.
            d = df[feats + [f"ret_{h}d"]].dropna().reset_index(drop=True).astype(float)
            # Split temporal DESTE ticker (embargo = h) — antes de empilhar.
            tr, te = temporal_split(len(d), embargo=h, test_frac=test_frac)
            # Guardar as fatias de treino/teste deste ticker.
            Xtr_parts.append(d[feats].iloc[tr]); ytr_parts.append(d[f"ret_{h}d"].iloc[tr])
            Xte_parts.append(d[feats].iloc[te]); yte_parts.append(d[f"ret_{h}d"].iloc[te])
        # Empilhar (pool) o passado de todos os tickers, e o recente de todos.
        X_train = pd.concat(Xtr_parts, ignore_index=True)
        y_train = pd.concat(ytr_parts, ignore_index=True)
        X_test = pd.concat(Xte_parts, ignore_index=True)
        y_test = pd.concat(yte_parts, ignore_index=True)

        # Fase 3: binning opcional (cortes no treino POOLED, aplicados a treino+teste).
        dist_edges = {}
        if bin_dist:
            n_tr = len(X_train)
            X_all = pd.concat([X_train, X_test], ignore_index=True)
            y_dir = (y_train.values >= 0).astype(int)
            X_all, _fb, dist_edges = transform_dist_bins(X_all, np.arange(n_tr), y_dir, feats,
                                                         dist_bins_max_leaf, dist_bin_min_leaf)
            X_train = X_all.iloc[:n_tr].reset_index(drop=True)
            X_test = X_all.iloc[n_tr:].reset_index(drop=True)

        # Poda de colinearidade SÓ no treino pooled.
        X_train_nc, dropped_nc = drop_near_constant(X_train, min_events)
        X_train_vif, dropped_vif, _vif = prune_by_vif(X_train_nc, vif_threshold)
        kept = list(X_train_vif.columns)
        # Dummies (state/signal/persist/bin) para o standardize.
        dummy_cols = [c for c in kept if "state" in c or "signal" in c or "persist" in c or "_bin" in c]
        # Padronizar com estatísticas do treino pooled; ajustar OLS; avaliar.
        Xtr_std, Xte_std = standardize(X_train_vif, X_test[kept], dummy_cols, standardize_dummies)
        res = fit_ols(Xtr_std, y_train)
        metrics = evaluate(res, Xtr_std, y_train, Xte_std, y_test)
        direction = directional_report(res, Xte_std, y_test)
        # Tabela de coeficientes ordenada por magnitude do efeito.
        coefs = pd.DataFrame({"feature": res.params.index, "coef": res.params.values,
                              "p_value": res.pvalues.values}).sort_values(
            "coef", key=lambda s: s.abs(), ascending=False)
        # Agregar o relatório deste horizonte.
        reports[h] = {**metrics, "dropped_near_constant": dropped_nc,
                      "dropped_vif": [c for c, _ in dropped_vif], "coefs": coefs,
                      "direction": direction, "dist_edges": dist_edges}
    # Saída: dicionário por horizonte (schema idêntico ao run_pipeline).
    return reports


# Legenda das colunas da aba `resumo` (uma linha por coluna). Vira a aba `dicionário` do relatório,
# seguindo a convenção do projeto (documentar toda coluna de saída). Ordem = ordem das colunas do resumo.
RESUMO_DICIONARIO = [
    ("horizonte", "Horizonte de previsão em dias. Alvo = ret_{h}d = Close[t+h]/Close[t]−1 "
                  "(20d≈1 mês, 45d≈2 meses, 90d≈3–4 meses de pregão)."),
    ("r2_train", "R² DENTRO da amostra (treino). Fração da variância do retorno explicada no próprio "
                 "treino; sobe naturalmente com mais features — não é mérito de generalização."),
    ("r2_test", "R² FORA da amostra (teste, out-of-sample), não-clampado. Métrica HONESTA de "
                "generalização: 0 = empata com prever a média; NEGATIVO = pior que a média; "
                ">0 = há sinal real. É o número que importa."),
    ("acuracia_direcional", "Fração de acertos de direção (sobe/desce) no teste. CUIDADO: inflada "
                            "pela taxa-base (papéis que só subiram no período) — leia o "
                            "classification_report (precisão/recall por classe) impresso no console."),
    ("n_train", "Nº de amostras (dias) no treino após remover NaN (warm-up das médias + cauda sem "
                "retorno futuro) e aplicar o embargo=h. No modo pooled, somado entre os tickers."),
    ("n_test", "Nº de amostras (dias) no teste (janela recente, os últimos ~20%). No modo pooled, "
               "somado entre os tickers."),
    ("n_features", "Nº de features que de fato entraram no OLS, após as podas de colinearidade "
                   "(exclui a constante/intercepto)."),
    ("dropadas_nc", "Nº de colunas removidas por 'near-constant' (sem variância, ou dummy com menos "
                    "de MIN_EVENTS eventos). Poda feita SÓ no treino, antes do VIF."),
    ("dropadas_vif", "Nº de colunas removidas por multicolinearidade (VIF > VIF_THRESHOLD), removendo "
                     "iterativamente a de maior VIF. Poda feita SÓ no treino."),
]


def _write_report(rep, out, report_name, header="") -> None:
    """
    Imprime R² + relatório direcional por horizonte e grava as abas coefs_{h}d + resumo + dicionário.

    Por que existe: a mesma saída serve tanto ao modo 1-ticker quanto ao pooled; centralizar
    evita duplicar o bloco de impressão/escrita nos dois caminhos de `main`. A aba `dicionário`
    documenta cada coluna do `resumo` (legenda), seguindo a convenção do projeto.
    """
    # Cabeçalho opcional (ex.: quais tickers foram pooled).
    if header:
        print(header)
    # Acumulador das linhas de resumo.
    resumo = []
    # Abrir o .xlsx e, por horizonte, imprimir e gravar.
    with pd.ExcelWriter(out / report_name, engine="openpyxl") as writer:
        for h, r in rep.items():
            # Linha de R² e tamanhos no console.
            print(f"[h={h}d] R² treino={r['r2_train']:.4f}  teste={r['r2_test']:.4f}  "
                  f"n_train={r['n_train']} n_test={r['n_test']}  "
                  f"dropadas(nc={len(r['dropped_near_constant'])}, vif={len(r['dropped_vif'])})")
            # Relatório de classificação direcional (sobe/desce) fora da amostra.
            d = r["direction"]
            print(f"        classification_report direcional (teste) — acurácia={d['accuracy']:.3f}")
            for cls in ("desce", "sobe"):
                c = d[cls]
                print(f"          {cls:<5s} precisão={c['precision']:.3f} "
                      f"recall={c['recall']:.3f} f1={c['f1-score']:.3f} (n={int(c['support'])})")
            # Aba de coeficientes deste horizonte.
            r["coefs"].to_excel(writer, sheet_name=f"coefs_{h}d", index=False)
            # Linha de resumo deste horizonte.
            resumo.append({"horizonte": f"{h}d", "r2_train": r["r2_train"], "r2_test": r["r2_test"],
                           "acuracia_direcional": d["accuracy"], "n_train": r["n_train"],
                           "n_test": r["n_test"], "n_features": len(r["coefs"]) - 1,
                           "dropadas_nc": len(r["dropped_near_constant"]),
                           "dropadas_vif": len(r["dropped_vif"])})
        # Aba 'resumo' (persiste R² e acurácia).
        pd.DataFrame(resumo).to_excel(writer, sheet_name="resumo", index=False)
        # Aba 'dicionário': legenda de cada coluna do 'resumo' (convenção do projeto).
        pd.DataFrame(RESUMO_DICIONARIO, columns=["coluna", "descrição"]).to_excel(
            writer, sheet_name="dicionário", index=False)
    # Confirmar onde salvou.
    print(f"Relatório salvo em {out}/{report_name}")


def main() -> None:
    """
    Ponto de entrada de I/O: baixa preços reais, roda o pipeline e grava o relatório em disco.

    Por que existe: `run_pipeline` é pura e não toca rede nem disco (por isso é testável
    offline); esta função separa a orquestração de I/O (download via yfinance, impressão no
    console, escrita do .xlsx) para que o comportamento de rede fique isolado — igual ao
    padrão já usado em `data.load_prices` no restante do projeto.

    Fase 1: baixar os preços do ticker configurado (config.TICKER + config.TICKER_SUFFIX)
            para o período configurado (config.PERIOD), via `load_prices`.
    Fase 2: garantir que o diretório de saída (config.OUTPUT_DIR) existe.
    Fase 3: construir o df enriquecido (features de mma + retornos futuros) e gravá-lo em
            disco ANTES da modelagem (`mma_features_{ticker}.xlsx`), para inspeção manual das
            colunas geradas — é o df exatamente como o pipeline o vê antes de virar input.
    Fase 4: rodar `run_pipeline` com todos os parâmetros vindos de `config` (nenhum valor
            fica hardcoded aqui — config.py é a fonte única de verdade dos parâmetros).
    Fase 5: por horizonte, imprimir no console o R² e o classification_report DIRECIONAL
            (sobe/desce), gravar a aba de coeficientes (`coefs_{h}d`) e uma aba `resumo`.
    Fase 6: renderizar uma árvore de decisão substituta por horizonte (`tree_{ticker}_{h}d.png`).
    Saída: nenhum valor de retorno; efeitos colaterais são a impressão no console e os arquivos
    `mma_features_{ticker}.xlsx`, `mma_ml_report.xlsx` e `tree_{ticker}_{h}d.png/.dot` em OUTPUT_DIR.
    """
    # Fase 1: garantir que o diretório de saída existe (cria se necessário).
    out = Path(config.OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)

    # Modo PAINEL POOLED: baixa vários tickers, empilha (split por ticker) e ajusta um modelo só.
    if config.MULTI_TICKER:
        # Baixar os preços de cada ticker do painel (único ponto de rede).
        prices_list = [load_prices(f"{t}{config.TICKER_SUFFIX}", config.PERIOD) for t in config.TICKERS]
        # Dump do df base (pré-modelo) POR ticker — mesma construção que run_pipeline_multi usa
        # internamente (features de mma + retornos futuros), gravado antes da modelagem para
        # inspeção manual dia a dia. Sem este bloco, o modo pooled não exportava a base de treino.
        for t, prices in zip(config.TICKERS, prices_list):
            # Construir features EXATAMENTE como o pipeline pooled as vê (mesma grade de config).
            analysis, _feats = build_features(prices.copy(), config.WINDOWS, config.TOLS,
                                              config.PERSISTS, config.SLOPE_LAG)
            # Acrescentar os alvos de retorno futuro (colunas ret_{h}d).
            analysis = add_forward_returns(analysis, config.HORIZONS)
            # Caminho por ticker (um arquivo por papel, para não sobrescrever entre eles).
            feat_path = out / f"mma_features_{t}.xlsx"
            # Gravar com o índice de datas (revisão dia a dia, como o legado permitia).
            analysis.to_excel(feat_path)
            # Confirmar no console onde o df de inspeção foi salvo.
            print(f"df de features (pré-modelo) de {t} salvo em {feat_path}")
        # Rodar o pipeline pooled com os parâmetros de config.
        rep = run_pipeline_multi(prices_list, config.WINDOWS, config.TOLS, config.PERSISTS,
                                 config.HORIZONS, config.SLOPE_LAG, config.MIN_EVENTS,
                                 config.TEST_FRAC, config.VIF_THRESHOLD, config.STANDARDIZE_DUMMIES,
                                 config.BIN_DIST, config.DIST_BINS_MAX_LEAF, config.DIST_BIN_MIN_LEAF)
        # Relatório nomeado pelo modo (não sobrescreve os de 1 ticker).
        report_name = f"mma_ml_report_pooled_{len(config.TICKERS)}tickers.xlsx"
        # Imprimir e gravar (helper compartilhado), com cabeçalho dos tickers pooled.
        _write_report(rep, out, report_name, header=f"PAINEL POOLED: {', '.join(config.TICKERS)}")
        # Fim do modo pooled.
        return

    # Fase 2: baixar preços do ticker único (só chega aqui no modo 1 ticker).
    prices = load_prices(f"{config.TICKER}{config.TICKER_SUFFIX}", config.PERIOD)

    # Fase 3: construir o df enriquecido (features + retornos) EXATAMENTE como o pipeline o vê,
    # e gravá-lo antes da modelagem para inspeção manual (mesma construção de run_pipeline).
    analysis, feats = build_features(prices.copy(), config.WINDOWS, config.TOLS,
                                     config.PERSISTS, config.SLOPE_LAG)
    # Acrescentar os alvos de retorno futuro (as colunas ret_{h}d) ao df de inspeção.
    analysis = add_forward_returns(analysis, config.HORIZONS)
    # Caminho do df de features, nomeado por ticker para não confundir execuções.
    feat_path = out / f"mma_features_{config.TICKER}.xlsx"
    # Gravar o df com o índice de datas (para revisão dia a dia, como o legado permitia).
    analysis.to_excel(feat_path)
    # Confirmar no console onde o df de inspeção foi salvo.
    print(f"df de features (pré-modelo) salvo em {feat_path}")

    # Fase 4: rodar o pipeline puro com todos os parâmetros vindos de config.py (inclui binning).
    rep = run_pipeline(prices, config.WINDOWS, config.TOLS, config.PERSISTS,
                       config.HORIZONS, config.SLOPE_LAG, config.MIN_EVENTS,
                       config.TEST_FRAC, config.VIF_THRESHOLD, config.STANDARDIZE_DUMMIES,
                       config.BIN_DIST, config.DIST_BINS_MAX_LEAF, config.DIST_BIN_MIN_LEAF)

    # Nome do relatório reflete o modo (binado vs contínuo) para não sobrescrever a comparação.
    report_name = f"mma_ml_report{'_binned_dist' if config.BIN_DIST else ''}.xlsx"
    # Fase 5: imprimir R² + direcional e gravar coefs_{h}d + resumo (helper compartilhado).
    _write_report(rep, out, report_name)

    # Fase 6: renderizar uma árvore de decisão substituta (surrogate) por horizonte, para
    # complementar visualmente o OLS. Fitada só no TREINO (mesmo embargo do pipeline), sobre
    # todas as features (a árvore lida bem com colinearidade, então não podamos aqui).
    for h in config.HORIZONS:
        # Selecionar features + alvo deste horizonte e limpar NaN (warm-up + cauda), como no pipeline.
        d = analysis[feats + [f"ret_{h}d"]].dropna().reset_index(drop=True).astype(float)
        # Reproduzir o split temporal (só o índice de treino é usado para fitar a árvore).
        tr_idx, _te = temporal_split(len(d), embargo=h, test_frac=config.TEST_FRAC)
        # Fitar a árvore rasa no treino (features → retorno).
        tree = surrogate_tree(d[feats].iloc[tr_idx], d[f"ret_{h}d"].iloc[tr_idx], max_depth=3)
        # Renderizar para PNG (+ .dot); nomeada por ticker e horizonte.
        png = render_tree(tree, feats, out / f"tree_{config.TICKER}_{h}d")
        # Confirmar no console onde a árvore foi salva.
        print(f"árvore substituta (h={h}d) salva em {png}")

    # Fase 7: se o binning está ligado, gravar um arquivo de INSPEÇÃO com o RÓTULO de faixa por
    # dia (coluna única `_bin`, a versão legível do one-hot) e imprimir as bordas (cortes) achadas.
    if config.BIN_DIST:
        # Um arquivo com uma aba por horizonte (os cortes diferem por horizonte).
        with pd.ExcelWriter(out / f"mma_dist_bins_{config.TICKER}.xlsx", engine="openpyxl") as w:
            for h in config.HORIZONS:
                # Bordas achadas para este horizonte (dict coluna → lista de cortes).
                edges = rep[h].get("dist_edges", {})
                # Imprimir os cortes no console (onde a árvore fatiou cada dist).
                print(f"cortes h={h}d: " + " | ".join(
                    f"{c}={[round(e, 4) for e in ed]}" for c, ed in edges.items()))
                # Montar o df de inspeção: valor + rótulo de faixa de cada dist, dia a dia.
                sheet = pd.DataFrame(index=analysis.index)
                for c, ed in edges.items():
                    # Valor contínuo original da distância.
                    sheet[c] = analysis[c]
                    # Rótulo único da faixa (0,1,2,…) daquele dia — versão legível do one-hot.
                    sheet[f"{c}_bin"] = bin_labels(analysis[c], ed)
                # Gravar a aba do horizonte.
                sheet.to_excel(w, sheet_name=f"h{h}d")
        # Confirmar onde os rótulos de faixa foram salvos.
        print(f"rótulos de faixa (bins) salvos em {out}/mma_dist_bins_{config.TICKER}.xlsx")


if __name__ == "__main__":
    # Executar o pipeline completo (rede + relatório) quando chamado como script.
    main()
