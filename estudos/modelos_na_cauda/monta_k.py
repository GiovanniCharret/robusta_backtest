"""Página do KNN do Ibovespa com seis valores de k, e a leitura descritiva fora do decil 0. Estudo de 02/12/2026."""
import os, pickle, re
from datetime import datetime
import numpy as np
import pandas as pd
from robusta_ml.sweep_decis import agrupa_episodios

A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "ibov_k_out.pkl"), "rb"))
S, L, real, KS, close = d["S"], d["L"], d["real"], d["ks"], d["close"]
CAL = close.index
HS, REG = [20, 45], ["d0", "d1", "d2", "zona"]
DV = ["2006 a 2009", "2010 a 2013", "2014 a 2017", "2018 a 2021", "2022 a 2026"]
NOME = {"d0": "decil 0", "d1": "decil 1", "d2": "decil 2", "zona": "zona 0 a 2"}
ks = list(L); col = {k: i for i, k in enumerate(ks)}
V = np.array([[s[k] for k in ks] for s in S]); r = np.array([L[k] for k in ks])
mu, sd = np.nanmean(V, 0), np.nanstd(V, 0, ddof=1)
Z, z = (V - mu) / sd, (r - mu) / sd
mx1 = np.nanmax(Z[:, [col[h, f"knn{k}", g] for h in HS for k in KS for g in REG]], 1)


def pv(o, s):
    s = s[~np.isnan(s)]
    return (1 + (s >= o).sum()) / (1 + len(s))


def pd_(zz, mx):
    return (1 + (mx >= zz).sum()) / (1 + len(mx))


def ep(m, dt, h):
    return len(agrupa_episodios(np.unique(CAL.get_indexer(pd.DatetimeIndex(dt[m]))), h)) if m.any() else 0


def f1(x):
    return "—" if x is None or np.isnan(x) else f"{100 * x:+.1f}".replace(".", ",")


def fp(x):
    return f"{x:.3f}".replace(".", ",")


# Quadro 2: o modelo sozinho (frequência nos avisos menos a taxa-base) e o desconto sobre essas leituras.
SO = {}
for h in HS:
    for k in KS:
        for g in REG:
            i, ir = col[h, f"knn{k}", g], col[h, "regua", g]
            SO[h, k, g] = (r[i] + r[ir], V[:, i] + V[:, ir])
Zs = np.array([(v[1] - np.nanmean(v[1])) / np.nanstd(v[1], ddof=1) for v in SO.values()]).T
mx2 = np.nanmax(Zs, 1)


def so(h, k, g):
    o, s = SO[h, k, g]
    zz = (o - np.nanmean(s)) / np.nanstd(s, ddof=1)
    return o, np.nanmean(s), np.nanpercentile(s, 5), np.nanpercentile(s, 95), pv(o, s), pd_(zz, mx2)


def grafico(h):
    """Linha do KNN sozinho (aviso em 10% dos dias) por k, com a faixa de 5% a 95% do acaso e o decil 0 sozinho."""
    W, H, l, rr, t, b = 520, 250, 44, 12, 14, 34
    pts = [so(h, k, "d0") for k in KS]
    reg0 = r[col[h, "regua", "d0"]]
    vals = [p[0] for p in pts] + [p[2] for p in pts] + [p[3] for p in pts] + [reg0, 0]
    lo, hi = np.floor(min(vals) * 20) / 20, np.ceil(max(vals) * 20) / 20
    X = lambda j: l + j * (W - l - rr) / (len(KS) - 1)
    Y = lambda v: t + (hi - v) * (H - t - b) / (hi - lo)
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="KNN sozinho por k, {h} pregões">']
    for v in np.arange(lo, hi + 1e-9, 0.05):
        g.append(f'<line x1="{l}" x2="{W - rr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--rule)" stroke-width="{1.5 if abs(v) < 1e-9 else 1}"/>'
                 f'<text x="{l - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{100 * v:+.0f}</text>')
    banda = " ".join(f"{X(j):.1f},{Y(p[3]):.1f}" for j, p in enumerate(pts)) + " " + " ".join(f"{X(j):.1f},{Y(p[2]):.1f}" for j, p in reversed(list(enumerate(pts))))
    g.append(f'<polygon points="{banda}" fill="var(--rule)" opacity=".7"/>')
    g.append(f'<line x1="{l}" x2="{W - rr}" y1="{Y(reg0):.1f}" y2="{Y(reg0):.1f}" stroke="var(--v3)" stroke-width="2" stroke-dasharray="6 4"/>')
    g.append('<polyline fill="none" stroke="var(--knn)" stroke-width="2" points="' + " ".join(f"{X(j):.1f},{Y(p[0]):.1f}" for j, p in enumerate(pts)) + '"/>')
    for j, (k, p) in enumerate(zip(KS, pts)):
        g.append(f'<circle cx="{X(j):.1f}" cy="{Y(p[0]):.1f}" r="5" fill="var(--knn)" stroke="var(--surface)" stroke-width="2">'
                 f'<title>k = {k}: {f1(p[0])} pontos; acaso de {f1(p[2])} a {f1(p[3])}; valor-p {fp(p[4])}, com desconto {fp(p[5])}</title></circle>'
                 f'<text x="{X(j):.1f}" y="{H - 12}" text-anchor="middle">k {k}</text>')
    g.append("</svg>")
    return "".join(g)


def tab(cab, linhas):
    return '<div class="rol"><table><thead><tr>' + "".join(f"<th>{c}</th>" for c in cab) + "</tr></thead><tbody>" + \
        "".join("<tr>" + "".join(f"<td>{c}</td>" for c in ln) + "</tr>" for ln in linhas) + "</tbody></table></div>"


# Seção 2: a curva.
s2 = ""
for h in HS:
    ln = []
    for k in KS:
        a, zz = so(h, k, "d0"), so(h, k, "zona")
        fal = lambda g: f"{100 * np.mean([real[h, j]['mod'][f'knn{k}'][g].mean() for j in range(5)]):.0f}%"
        ln.append([f"k = {k}", fal("d0"), f1(a[0]), f1(a[1]), f"{f1(a[2])} a {f1(a[3])}", fp(a[4]), fp(a[5]), fal("zona"), f1(zz[0]), fp(zz[4]), fp(zz[5])])
    rg = "; ".join(f"{NOME[g]} {f1(r[col[h, 'regua', g]])}" for g in REG)
    s2 += f'<h3>{h} pregões</h3><div class="tres"><div>{grafico(h)}<div class="leg"><span><i style="background:var(--knn)"></i>KNN, aviso em 10% dos dias</span>' \
          f'<span><i style="background:var(--rule)"></i>acaso, de 5% a 95%</span><span><i style="background:var(--v3)"></i>decil 0 sozinho</span></div></div>' \
          f'<div><p class="mono">Réguas sozinhas: {rg}.</p>' + tab(["k", "falou de fato", "10% dos dias", "no acaso", "acaso de 5% a 95%", "valor-p", "com desconto", "falou de fato", "30% (zona)", "valor-p", "com desconto"], ln) + "</div></div>"
# Seção 3: contra cada régua.
s3 = ""
for h in HS:
    ln = []
    for k in KS:
        c = []
        for g in REG:
            i = col[h, f"knn{k}", g]
            c += [f1(r[i]), f"{fp(pv(r[i], V[:, i]))} → {fp(pd_(z[i], mx1))}"]
        ln.append([f"k = {k}", *c])
    s3 += f"<h3>{h} pregões</h3>" + tab(["k"] + [x for g in REG for x in (f"contra {NOME[g]}", "valor-p → com desconto")], ln)
# Seção 4: o predict.
ln = []
for k in KS:
    c = [f"k = {k}"]
    for h in HS:
        i = col[h, f"knn{k}", "acu"]
        av = np.mean([real[h, j]["mod"][f"knn{k}"]["pred"].mean() for j in range(5) if (h, j) in real])
        c += [f"{100 * av:.0f}%", f1(r[i]), f1(mu[i]), fp(pv(r[i], V[:, i]))]
    ln.append(c)
s4 = tab(["k", "20: avisou", "20: acurácia menos sempre", "no acaso", "valor-p", "45: avisou", "45: acurácia menos sempre", "no acaso", "valor-p"], ln)
# Seção 5: quanto o decil 0 aparece no teste, por divisão.
ln = []
for j in range(5):
    c = [DV[j]]
    for h in HS:
        R = real[h, j]
        m = R["dec"] == 0
        c += [f"{len(m)}", f"{m.sum()} ({100 * m.mean():.1f}%)".replace(".", ","), f"{ep(m, R['data'], h)}", f1(R['y'][m].mean() - R['y'].mean()) if m.any() else "—"]
    ln.append(c)
s5 = tab(["divisão", "20: dias de teste", "20: dias no decil 0", "episódios", "decil 0 menos taxa-base", "45: dias de teste", "45: dias no decil 0", "episódios", "decil 0 menos taxa-base"], ln)
# Seção 6: os avisos do KNN fora do decil 0 (descrição, sem acaso).
s6 = ""
for h in HS:
    ln = []
    for k in KS:
        c, med = [f"k = {k}"], []
        for j in range(5):
            R = real[h, j]
            M = R["mod"][f"knn{k}"]["d0"]
            fora, dentro = M & (R["dec"] != 0), M & (R["dec"] == 0)
            base_fora = R["y"][R["dec"] != 0].mean()
            x = R["y"][fora].mean() - base_fora if fora.any() else np.nan
            med.append(x)
            c.append(f"{f1(x)} <span class='mono'>({fora.sum()} dias, {ep(fora, R['data'], h)} ep.; {dentro.sum()} no decil 0)</span>")
        c.append(f"<b>{f1(np.nanmean(med))}</b>")
        ln.append(c)
    s6 += f"<h3>{h} pregões</h3>" + tab(["k", *DV, "média, peso igual"], ln)

CAB = re.search(r'<link rel="stylesheet"[^>]+>', open(os.path.join(A, "knn_tpl.html"), encoding="utf-8").read()).group(0)
t = open(os.path.join(A, "knn_tpl.html"), encoding="utf-8").read()
CSS = t[t.index("<style>"):t.index("</style>") + 8]
html = f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>KNN do Ibovespa por k</title>{CAB}{CSS}</head><body><div class="env">
<header><h1>KNN do Ibovespa por k</h1>
<p class="exp">O mesmo estudo de <code>modelos_ibovespa_decis.html</code>, só com o modelo de vizinhos mais próximos (KNN, <i>k-nearest neighbors</i>), agora com seis valores de k: 5, 11, 21, 51, 101 e 201. O registro escrito antes de rodar está em <code>planning/DIARIO_MODELOS_NA_CAUDA.md</code>, seção "O KNN do Ibovespa com outros k".</p>
<p class="mono">Ibovespa de {close.index[0].date()} a {close.index[-1].date()} · {len(S)} séries sorteadas (sementes 35000 a 35499) · gerada em {datetime.now():%d/%m/%Y %H:%M} · estudo, nada muda em produção</p></header>

<section><h2>1. O que foi rodado</h2>
<dl><dt>X</dt><dd>Distância do Ibovespa às médias de 20, 50, 90 e 200 pregões, em desvios-padrão, padronizadas com as estatísticas do treino.</dd>
<dt>y</dt><dd>1 se o Ibovespa "não caiu" em 20 ou 45 pregões; 0 se caiu.</dd>
<dt>Réguas</dt><dd>Decis 0, 1 e 2 da média de 90 (cortes do treino) e a zona 0 a 2.</dd>
<dt>Como o KNN avisa</dt><dd>Nos dias de nota mais alta, na mesma fração de dias que a régua cobriu no treino: 10% para cada decil, 30% para a zona. Por isso, contado sozinho, o KNN dá o mesmo número nos decis 0, 1 e 2.</dd>
<dt>Divisões</dt><dd>{", ".join(DV)}; peso igual por divisão.</dd>
<dt>Acaso</dt><dd>Séries que mantêm o tamanho de cada movimento e sorteiam a direção. O valor-p compara o real com o mesmo KNN nessas séries; "com desconto" compara com o melhor resultado de cada série entre as tentativas (48 em cada quadro).</dd>
<dt>Limite</dt><dd>O Ibovespa não tem período limpo: 2022 a 2026 já foi visto em estudos anteriores.</dd></dl></section>

<section><h2>2. O KNN sozinho, contra a taxa-base, por k</h2>
<p class="exp">Frequência de "não caiu" nos dias avisados menos a taxa-base da divisão, em pontos percentuais. A linha tracejada é o decil 0 sozinho. Passe o cursor nos pontos para ver os valores. <b>"Falou de fato"</b> é a fração de dias de teste em que o KNN avisou, média das divisões: com k = 5 a probabilidade só assume seis valores (0, 0,2, … 1) e, no treino, cada dia é vizinho de si mesmo; muitos dias empatam em 1,0 e o corte dos 10% deixa passar cerca de 20%. O k = 5 foi medido, portanto, com o dobro da cobertura dos outros.</p>{s2}</section>

<section><h2>3. O KNN contra cada régua</h2>
<p class="exp">Frequência de "não caiu" nos avisos do KNN menos a frequência nos dias da régua. Positivo: o KNN avisou em dias melhores que a régua.</p>{s3}</section>

<section><h2>4. A previsão comum do modelo (<code>predict</code>)</h2>
<p class="exp">"Avisou": fração de dias em que o KNN disse "não cai" (probabilidade acima de 50%). "Acurácia menos sempre": acurácia menos a de quem avisa todo dia, que é a taxa-base. "No acaso": a média dessa diferença nas séries sorteadas.</p>{s4}</section>

<section><h2>5. Quanto o decil 0 aparece no teste</h2>
<p class="exp">Dias e episódios do teste em que o Ibovespa estava no decil 0 da média de 90, por divisão.</p>{s5}</section>

<section><h2>6. Os avisos do KNN fora do decil 0</h2>
<p class="exp">Avisos do KNN na fração de 10% (os mesmos da seção 2), só nos dias em que o Ibovespa <b>não</b> estava no decil 0. O número é a frequência de "não caiu" nesses dias menos a frequência em todos os dias fora do decil 0. Entre parênteses: dias, episódios e quantos avisos caíram dentro do decil 0. <b>Descrição sem acaso:</b> esta leitura não foi registrada antes e não tem valor-p.</p>{s6}</section>
</div></body></html>"""
open("planning/html/knn_ibovespa_por_k.html", "w", encoding="utf-8", newline="\n").write(html)
print("ok", len(html))
