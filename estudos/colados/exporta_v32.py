"""Exporta para o repositório irmão o que a v3.2 lê ("caiu sozinho, longe do setor"): estudo/colados_v32.csv.
Regra travada em 13/12/2026 (planning/PLAN.md, "o colado que se descolou, sem classes irmãs"). Por papel do terço mais
correlacionado com o setor (história completa): as empresas pares (o mesmo setor, sem o próprio papel e sem as classes da
mesma empresa) e, por média, o corte de 30% do escore do índice delas. O dia de hoje é medido lá, com os preços da v3.
Uso: exporta_v32.py   (lê dados.pkl; baixe de novo com baixa.py antes)"""
import os, pickle, subprocess, datetime
import numpy as np
import pandas as pd
from colados import AQUI, JAN, FUNDO_REF, carrega, escore
from vende import indice_setor_sem_irmas

IRMAO = os.path.join(AQUI, "..", "..", "..", "charretia_previsor_movimentos_b3", "estudo")  # o repositório de publicação
# Nomes de setor como a tela deve mostrar: a classificação de src/output/setores.csv trocou vírgulas por pontos e
# deixou um nome truncado. Só a exportação muda; os grupos do laboratório continuam com os nomes originais.
NOMES = {"ServMédHospit Análises e Diagnósticos00": "Serviços Médicos, Hospitalares, Análises e Diagnósticos"}


def nome_setor(s):
    """O nome do setor para exibição: o ajuste conhecido, ou o ponto de separação de volta a vírgula."""
    return NOMES.get(s, s.replace(". ", ", "))


def terco_mais_colado(R, Rs, elig):
    """Correlação dos retornos diários papel × índice do setor e o terço mais alto entre os elegíveis."""
    c = np.array([R.iloc[:, j].corr(Rs.iloc[:, j]) for j in range(R.shape[1])])
    ok = elig & ~np.isnan(c)
    corte = np.quantile(c[ok], 2 / 3)  # o terço mais alto
    return c, ok & (c >= corte)


def main():
    C, ibov, aprov, grupos, tick = carrega()
    S = indice_setor_sem_irmas(C, grupos)
    setor = pickle.load(open(os.path.join(AQUI, "dados.pkl"), "rb"))["setor"]
    # Fase 1: o terço mais colado, com a correlação de toda a história, entre os papéis da divisão mais recente.
    corr, forte = terco_mais_colado(C.pct_change(), S.pct_change(), aprov[:, -1])
    linhas = []
    for j in np.flatnonzero(forte):
        t = tick[j]
        # Fase 2: as pares, exatamente as que entram no índice do laboratório.
        mem = next(m for m in grupos.values() if j in m)
        pares = [tick[i] for i in mem if tick[i][:4] != t[:4]]
        # Fase 3: o corte de 30% do escore do índice das pares, por média, na história completa.
        for w in JAN:
            z = escore(S.iloc[:, [j]], w).iloc[:, 0].dropna()
            if len(z) < 500:  # o mesmo mínimo de escores dos cortes da v3
                continue
            linhas.append({"ticker": t, "setor": nome_setor(setor[t]), "correlacao": round(float(corr[j]), 4),
                           "pares": ";".join(pares), "janela": w, "corte_setor": float(z.quantile(FUNDO_REF))})
    out = pd.DataFrame(linhas)
    out.to_csv(os.path.join(IRMAO, "colados_v32.csv"), index=False, lineterminator="\n")
    # Fase 4: a correlação de TODOS os papéis da lista (vazia sem índice de setor), para a tela explicar quem fica de fora.
    elig = aprov[:, -1] & ~np.isnan(corr)
    pd.DataFrame({"ticker": tick, "setor": [nome_setor(setor[t]) for t in tick],
                  "correlacao": [round(float(c), 4) if e else np.nan for c, e in zip(corr, elig)],
                  "colado": forte}).to_csv(os.path.join(IRMAO, "colados_correlacoes.csv"), index=False, lineterminator="\n")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    sujo = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    open(os.path.join(IRMAO, "PROVENIENCIA_COLADOS_V32.md"), "w", encoding="utf-8", newline="\n").write(
        "# Proveniência da v3.2 (caiu sozinho, longe do setor)\n\n| campo | valor |\n|---|---|\n"
        f"| exportado em | {datetime.date.today():%d/%m/%Y} |\n| último pregão nos dados | {C.index[-1]:%d/%m/%Y} |\n"
        f"| roteiro | `estudos/colados/exporta_v32.py` do laboratório |\n| commit do laboratório | `{commit}` |\n"
        f"| alterações não commitadas | {'sim' if sujo else 'não'} |\n| papéis acompanhados | {out['ticker'].nunique()} |\n"
        "| regra | terço mais correlacionado com o setor; corte de 2,5% da v3; índice das pares acima do corte de 30%; 45 pregões |\n"
        "| registro | `planning/PLAN.md`, \"o colado que se descolou, sem classes irmãs\" (13/12/2026) |\n")
    print(out["ticker"].nunique(), "papéis acompanhados;", len(out), "linhas gravadas em", os.path.normpath(os.path.join(IRMAO, "colados_v32.csv")))


if __name__ == "__main__":
    main()
