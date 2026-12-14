"""Exporta para o repositório irmão o que a v3.2 e a tela da v6 leem ("caiu sozinho, longe do setor").
Desde 13/12/2026 usa a lista pro e os GRUPOS do usuário (planning/PLAN.md, "o colado que caiu sozinho, grupos do usuário
e lista pro"): por papel do terço mais correlacionado com o grupo (história completa), as empresas pares (o mesmo grupo,
sem o próprio papel, sem as classes da mesma empresa e sem a controladora) e, por média, o corte de 30% do escore do
índice delas. O dia de hoje é medido lá, com os preços da v3.
Uso: exporta_v32.py   (lê dados_pro.pkl; baixe de novo com baixa_pro.py antes)"""
import os, subprocess, datetime
import numpy as np
import pandas as pd
from colados import JAN, DIV, FUNDO_REF, escore
from correlacoes_pro import AQUI, carrega_pro, pares_de
from vende_pro import indices

IRMAO = os.path.join(AQUI, "..", "..", "..", "charretia_previsor_movimentos_b3", "estudo")  # o repositório de publicação
# Os grupos do usuário estão normalizados (minúsculas, sem acento); a tela mostra o nome por extenso.
NOMES = {"agro": "Agro", "alimentos": "Alimentos e bebidas", "bancos": "Bancos e serviços financeiros",
         "celulose": "Papel, celulose e madeira", "combustiveis": "Distribuição de combustíveis",
         "construcao": "Construção", "educacionais": "Educação", "eletrica": "Energia elétrica",
         "farmacia": "Farmácias e medicamentos", "ferrovia": "Ferrovia", "gas": "Gás", "holding": "Holdings",
         "industriais": "Industriais", "locacao": "Locação", "mineracao": "Mineração", "petroleo": "Petróleo",
         "petroquimica": "Petroquímica e química", "rodovia": "Rodovias e logística", "saneamento": "Saneamento",
         "saude": "Saúde", "seguros": "Seguros", "servicos": "Serviços", "shoppings": "Shoppings e imóveis",
         "siderurgia": "Siderurgia", "supermercados": "Supermercados", "tecnologia": "Tecnologia e telecomunicações",
         "varejo": "Varejo", "vestuario": "Vestuário e calçados"}
LISTA = "src/entrada/tickers_liquidos_pro.xlsx"


def nome_grupo(g):
    """O nome do grupo para exibição; um grupo sem nome cadastrado aparece como veio."""
    return NOMES.get(g, g)


def main():
    C, ibov, d, tick = carrega_pro()
    info = d["info"]
    aprov = np.array([[dv in d["papeis"][t][1] for dv in DIV] for t in tick])
    pares = {t: pares_de(t, tick, info) for t in tick}
    S = indices(C, pares)
    R, Rs = C.pct_change(), S.pct_change()
    # Fase 1: o terço mais colado, com a correlação de toda a história, entre os papéis da divisão mais recente.
    corr = np.array([R[t].corr(Rs[t]) for t in tick])
    elig = aprov[:, -1] & ~np.isnan(corr)
    forte = elig & (corr >= np.quantile(corr[elig], 2 / 3))
    linhas = []
    for j in np.flatnonzero(forte):
        t = tick[j]
        # Fase 2: o corte de 30% do escore do índice das pares, por média, na história completa.
        for w in JAN:
            z = escore(S[[t]], w).iloc[:, 0].dropna()
            if len(z) < 500:  # o mesmo mínimo de escores dos cortes da v3
                continue
            linhas.append({"ticker": t, "setor": nome_grupo(info[t]["grupo"]), "correlacao": round(float(corr[j]), 4),
                           "pares": ";".join(pares[t]), "janela": w, "corte_setor": float(z.quantile(FUNDO_REF))})
    out = pd.DataFrame(linhas)
    out.to_csv(os.path.join(IRMAO, "colados_v32.csv"), index=False, lineterminator="\n")
    # Fase 3: TODOS os papéis da lista pro com grupo (vazio: sem índice ou sem dados), para a tela explicar quem fica de fora.
    lista = pd.read_excel(LISTA, sheet_name="tickers")
    lista = lista[lista["grupo"] != "etf"]
    cj = dict(zip(tick, corr)); ej = dict(zip(tick, elig)); fj = dict(zip(tick, forte))
    pd.DataFrame({"ticker": lista["ticker"], "setor": [nome_grupo(g) for g in lista["grupo"]],
                  "correlacao": [round(float(cj[t]), 4) if ej.get(t) else np.nan for t in lista["ticker"]],
                  "colado": [bool(fj.get(t, False)) for t in lista["ticker"]]}).to_csv(
        os.path.join(IRMAO, "colados_correlacoes.csv"), index=False, lineterminator="\n")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    sujo = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    open(os.path.join(IRMAO, "PROVENIENCIA_COLADOS_V32.md"), "w", encoding="utf-8", newline="\n").write(
        "# Proveniência da v3.2 (caiu sozinho, longe do setor)\n\n| campo | valor |\n|---|---|\n"
        f"| exportado em | {datetime.date.today():%d/%m/%Y} |\n| último pregão nos dados | {C.index[-1]:%d/%m/%Y} |\n"
        f"| roteiro | `estudos/colados/exporta_v32.py` do laboratório |\n| commit do laboratório | `{commit}` |\n"
        f"| alterações não commitadas | {'sim' if sujo else 'não'} |\n| papéis acompanhados | {out['ticker'].nunique()} |\n"
        f"| lista | `{LISTA}` (grupos do usuário, com controladora) |\n"
        "| regra | terço mais correlacionado com o grupo; corte de 2,5% da v3; índice das pares acima do corte de 30%; 45 pregões |\n"
        "| registro | `planning/PLAN.md`, \"o colado que caiu sozinho, grupos do usuário e lista pro\" (13/12/2026) |\n")
    print(out["ticker"].nunique(), "papéis acompanhados (corte", round(float(np.quantile(corr[elig], 2 / 3)), 2), ");",
          len(out), "linhas;", sorted(out["ticker"].unique()))


if __name__ == "__main__":
    main()
