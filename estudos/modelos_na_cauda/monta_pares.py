"""Página do KNN do Ibovespa com as médias duas a duas, contra os decis 1 e 2 da média de 90. Estudo de 02/12/2026."""
import os, pickle, re
from datetime import datetime
import numpy as np
import pandas as pd
from robusta_ml.sweep_decis import agrupa_episodios
from pares import COMBOS, KS, HS

A = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(A, "pares_out.pkl"), "rb"))
S, L, real, close = d["S"], d["L"], d["real"], d["close"]
CAL = close.index
DV = ["2006 a 2009", "2010 a 2013", "2014 a 2017", "2018 a 2021", "2022 a 2026"]
nome = lambda c: " + ".join(map(str, c)) if len(c) == 2 else "as quatro"
# Valor-p cru e com desconto pelas 112 tentativas (máximo padronizado de cada série).
T = [(h, c, k, g) for h in HS for c in COMBOS for k in KS for g in (1, 2)]
V = np.array([[s[t] for t in T] for s in S]); r = np.array([L[t] for t in T])
mu, sd = np.nanmean(V, 0), np.nanstd(V, 0, ddof=1)
z = (r - mu) / sd; mx = np.nanmax((V - mu) / sd, 1)
P = {t: ((1 + (V[:, j] >= r[j]).sum()) / (1 + len(V)), (1 + (mx >= z[j]).sum()) / (1 + len(mx)), mu[j], z[j]) for j, t in enumerate(T)}
f1 = lambda x: "—" if x is None or np.isnan(x) else f"{100 * x:+.1f}".replace(".", ",")
fp = lambda x: f"{x:.3f}".replace(".", ",")
ep = lambda m, dt, h: len(agrupa_episodios(np.unique(CAL.get_indexer(pd.DatetimeIndex(dt[m]))), h)) if m.any() else 0


def cor(x, lim=0.25):
    """Fundo da célula: verde-azulado quando o KNN ganha, ocre quando perde; intensidade pelo tamanho."""
    if x is None or np.isnan(x):
        return ""
    p = min(abs(x) / lim, 1) * 45
    return f' class="{"pos" if x > 0 else "neg"}" style="--p:{p:.0f}%"'


def tab(cab, linhas, cls=""):
    return f'<div class="rol {cls}"><table><thead><tr>' + "".join(f"<th>{c}</th>" for c in cab) + "</tr></thead><tbody>" + \
        "".join("<tr>" + "".join(c if c.startswith("<td") else f"<td>{c}</td>" for c in ln) + "</tr>" for ln in linhas) + "</tbody></table></div>"


# Seção 2: as matrizes, uma por horizonte e régua.
s2 = ""
for h in HS:
    for g in (1, 2):
        ln = []
        for c in COMBOS:
            cel = [nome(c)]
            for k in KS:
                p, pdsc, _, _ = P[h, c, k, g]
                x = L[h, c, k, g]
                cel.append(f"<td{cor(x)}>{f1(x)} <span class='mono'>{fp(p)} → {fp(pdsc)}</span></td>")
            ln.append(cel)
        s2 += f'<div data-h="{h}" data-g="{g}" class="vista">' + tab(["médias"] + [f"k = {k}" for k in KS], ln) + "</div>"
# Seção 3: o KNN sozinho e a cobertura.
s3 = ""
for h in HS:
    ln = [[nome(c)] + [f"<td{cor(L[h, c, k, 'so'])}>{f1(L[h, c, k, 'so'])} <span class='mono'>{100 * L[h, c, k, 'cob']:.0f}%</span></td>" for k in KS] for c in COMBOS]
    s3 += f'<div data-h="{h}" class="vista">' + tab(["médias"] + [f"k = {k}" for k in KS], ln) + "</div>"
# Seção 4: as 15 melhores leituras pela nota padronizada.
ln = []
for t in sorted(T, key=lambda t: -P[t][3])[:15]:
    h, c, k, g = t
    p, pdsc, m, _ = P[t]
    ln.append([f"{h} pregões", nome(c), f"k = {k}", f"decil {g}", f"<td{cor(L[t])}>{f1(L[t])}</td>", f1(m), fp(p), fp(pdsc), f1(L[h, c, k, "so"]), f"{100 * L[h, c, k, 'cob']:.0f}%"])
s4 = tab(["horizonte", "médias", "k", "contra", "KNN menos régua", "no acaso", "valor-p", "com desconto", "KNN sozinho", "avisou"], ln)
# Seção 5: por divisão, cada combinação e k contra a régua.
s5 = ""
for h in HS:
    for g in (1, 2):
        ln = []
        for c in COMBOS:
            for k in KS:
                cel = [nome(c), f"k = {k}"]
                for i in range(5):
                    o = real[h, i]
                    m, rg = o["av"][c, k], o["dec"] == g
                    x = o["y"][m].mean() - o["y"][rg].mean() if m.any() and rg.any() else np.nan
                    cel.append(f"<td{cor(x, .4)}>{f1(x)} <span class='mono'>{100 * o['y'][m].mean():.0f}% · {ep(m, o['data'], h)} ep.</span></td>")
                cel.append(f"<td{cor(L[h, c, k, g])}><b>{f1(L[h, c, k, g])}</b></td>")
                ln.append(cel)
        s5 += f'<div data-h="{h}" data-g="{g}" class="vista">' + tab(["médias", "k", *DV, "média, peso igual"], ln) + "</div>"
# Seção 6: as réguas e a taxa-base, por divisão.
ln = []
for h in HS:
    for i in range(5):
        o = real[h, i]; y = o["y"]
        cel = [f"{h} pregões", DV[i], f"{len(y)}", f"{100 * y.mean():.1f}%".replace(".", ",")]
        for g in (1, 2):
            m = o["dec"] == g
            cel += [f"{m.sum()} dias, {ep(m, o['data'], h)} ep.", f"{100 * y[m].mean():.1f}%".replace(".", ",") if m.any() else "—"]
        ln.append(cel)
s6 = tab(["horizonte", "divisão", "dias de teste", "taxa-base", "decil 1", "não caiu no decil 1", "decil 2", "não caiu no decil 2"], ln)
reg = "; ".join(f"{h} pregões: decil 1 {f1(L[h, 'regua', 1])}, decil 2 {f1(L[h, 'regua', 2])}" for h in HS)

t = open(os.path.join(A, "knn_tpl.html"), encoding="utf-8").read()
CAB = re.search(r'<link rel="stylesheet"[^>]+>', t).group(0)
CSS = t[t.index("<style>"):t.index("</style>")] + """.neg{background:color-mix(in srgb,var(--v3) var(--p),transparent)}.pos{background:color-mix(in srgb,var(--knn) var(--p),transparent)}
td .mono{font-size:11px;margin-left:4px}.vista[hidden]{display:none}</style>"""
BAR = """<div class="barra"><div class="grupo"><span>horizonte</span><button data-sh="20" aria-pressed="true">20 pregões</button><button data-sh="45" aria-pressed="false">45 pregões</button></div>
<div class="grupo"><span>régua</span><button data-sg="1" aria-pressed="true">decil 1</button><button data-sg="2" aria-pressed="false">decil 2</button></div></div>"""
JS = """<script>let H='20',G='1';function mostra(){document.querySelectorAll('.vista').forEach(v=>{v.hidden=(v.dataset.h&&v.dataset.h!==H)||(v.dataset.g&&v.dataset.g!==G)});
document.querySelectorAll('[data-sh]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.sh===H));document.querySelectorAll('[data-sg]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.sg===G));
document.querySelectorAll('.qual').forEach(e=>e.textContent=H+' pregões, contra o decil '+G);document.querySelectorAll('.qualh').forEach(e=>e.textContent=H+' pregões')}
document.querySelectorAll('[data-sh]').forEach(b=>b.onclick=()=>{H=b.dataset.sh;mostra()});document.querySelectorAll('[data-sg]').forEach(b=>b.onclick=()=>{G=b.dataset.sg;mostra()});mostra();</script>"""
html = f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>KNN do Ibovespa em pares</title>{CAB}{CSS}</head><body><div class="env">
<header><h1>KNN do Ibovespa em pares</h1>
<p class="exp">O modelo de vizinhos mais próximos (KNN, <i>k-nearest neighbors</i>) com as distâncias do Ibovespa às médias combinadas duas a duas, e as quatro juntas como referência, contra os decis 1 e 2 da média de 90, os decis da v1. O registro escrito antes de rodar está em <code>planning/DIARIO_MODELOS_NA_CAUDA.md</code>, seção "O KNN do Ibovespa com as médias duas a duas".</p>
<p class="mono">Ibovespa de {close.index[0].date()} a {close.index[-1].date()} · {len(S)} séries sorteadas (sementes 37000 a 37499) · 112 tentativas no desconto · gerada em {datetime.now():%d/%m/%Y %H:%M} · estudo, nada muda em produção</p></header>
{BAR}
<section><h2>1. O que foi rodado</h2>
<dl><dt>X</dt><dd>Distâncias do Ibovespa às médias de 20, 50, 90 e 200 pregões, em desvios-padrão, padronizadas no treino. Sete combinações: os seis pares e as quatro juntas.</dd>
<dt>y</dt><dd>1 se o Ibovespa "não caiu" em 20 ou 45 pregões; 0 se caiu.</dd>
<dt>k</dt><dd>5, 11, 21 e 51 vizinhos.</dd>
<dt>Como o KNN avisa</dt><dd>Nos dias de teste com nota igual ou acima do corte dos 10% mais altos do treino (a fração de um decil). As notas do treino são calculadas fora da amostra: cada dia busca vizinhos só entre os dias a mais de h pregões dele. Empates se desfazem pela distância média aos vizinhos. Isso corrige a falha do estudo anterior, em que o k = 5 avisava em cerca de 20% dos dias.</dd>
<dt>Réguas</dt><dd>Decis 1 e 2 da média de 90, cortes do treino. Sozinhas, menos a taxa-base: {reg}.</dd>
<dt>Leitura</dt><dd>Frequência de "não caiu" nos avisos do KNN menos a frequência nos dias da régua, por divisão, com peso igual. Positivo: o KNN avisou em dias melhores que a régua.</dd>
<dt>Valor-p</dt><dd>Contra 500 séries que mantêm o tamanho de cada movimento e sorteiam a direção. "Com desconto" compara com o melhor resultado de cada série entre as 112 tentativas (7 combinações × 4 k × 2 horizontes × 2 réguas).</dd>
<dt>Limite</dt><dd>O Ibovespa não tem período limpo: 2022 a 2026 já foi visto em estudos anteriores.</dd></dl></section>

<section><h2>2. KNN menos a régua, combinação × k</h2>
<p class="exp">Em pontos percentuais. Ao lado, em cinza: valor-p cru → valor-p com desconto. Use a barra acima para trocar horizonte e régua. Agora: <b class="qual"></b>.</p>{s2}</section>

<section><h2>3. O KNN sozinho, contra a taxa-base</h2>
<p class="exp">Frequência de "não caiu" nos avisos menos a taxa-base, em pontos percentuais; em cinza, a fração de dias de teste em que o KNN avisou de fato (média das divisões). Não depende da régua. Agora: <b class="qualh"></b>.</p>{s3}</section>

<section><h2>4. As 15 melhores leituras</h2>
<p class="exp">Ordenadas pela nota padronizada (o resultado real menos a média do acaso, dividido pelo desvio-padrão do acaso), nos dois horizontes e nas duas réguas.</p>{s4}</section>

<section><h2>5. Por divisão</h2>
<p class="exp">KNN menos a régua em cada divisão, em pontos percentuais; em cinza, a frequência de "não caiu" nos avisos do KNN e quantos episódios eles formam. A última coluna é a média com peso igual, a da seção 2. Agora: <b class="qual"></b>.</p>{s5}</section>

<section><h2>6. As réguas e a taxa-base, por divisão</h2>
<p class="exp">Dias de teste, taxa-base e a frequência de "não caiu" nos dias dos decis 1 e 2 da média de 90.</p>{s6}</section>
</div>{JS}</body></html>"""
open("planning/html/knn_ibovespa_pares.html", "w", encoding="utf-8", newline="\n").write(html)
print("ok", len(html), "nan" in html.lower())
