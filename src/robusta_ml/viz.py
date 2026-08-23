from pathlib import Path
import shutil
import matplotlib
# Backend sem display: renderiza direto para arquivo (não abre janela).
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, export_graphviz, plot_tree


def surrogate_tree(X, y, max_depth: int = 3, random_state: int = 0) -> DecisionTreeRegressor:
    """
    Ajusta uma árvore de decisão RASA como modelo SUBSTITUTO (surrogate) interpretável.

    Por que existe: o OLS é linear e aditivo; uma árvore rasa dá uma visão COMPLEMENTAR e
    não-linear de quais features/limiares os dados "pedem", em forma visual. Não substitui o
    OLS — serve de lente extra para o aprendizado (e é o uso natural do graphviz).

    Entrada: X (features), y (retorno-alvo contínuo), max_depth (profundidade máxima, rasa
    para ser legível), random_state (reprodutibilidade).
    Fase 1: instanciar a DecisionTreeRegressor com a profundidade pedida.
    Fase 2: ajustar aos dados (X → y).
    Saída: a árvore ajustada (tem feature_importances_, get_depth(), etc.).
    """
    # Fase 1: árvore rasa (legível) e determinística.
    tree = DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)
    # Fase 2: ajustar aos dados.
    tree.fit(X, y)
    # Saída: árvore ajustada.
    return tree


def render_tree(tree: DecisionTreeRegressor, feature_names, out_stem) -> Path:
    """
    Renderiza a árvore para arquivo, robusta à AUSÊNCIA do binário Graphviz ('dot').

    Por que existe: o pacote python `graphviz` só monta o .dot; para virar PNG ele chama o
    binário `dot` do sistema, que pode não estar instalado. Então: sempre gravamos o .dot
    (renderizável depois com Graphviz instalado) e tentamos o PNG via Graphviz; se falhar,
    caímos para o matplotlib (plot_tree), que não precisa de binário nenhum.

    Entrada: tree (árvore ajustada), feature_names (nomes das colunas), out_stem (caminho-base
    sem extensão, ex.: src/output/tree_GGBR4_20d).
    Fase 1: gerar o texto DOT (export_graphviz) e gravá-lo em {stem}.dot.
    Fase 2: tentar renderizar {stem}.png com o Graphviz do sistema.
    Fase 3: se o Graphviz falhar, renderizar {stem}.png com matplotlib (fallback confiável).
    Saída: Path do PNG gravado.
    """
    # Normaliza o caminho-base.
    stem = Path(out_stem)
    # Fase 1: texto DOT da árvore (fica salvo para renderização posterior com Graphviz).
    dot = export_graphviz(tree, feature_names=list(feature_names), filled=True, rounded=True,
                          special_characters=True, precision=4)
    # Grava o .dot ao lado do PNG.
    stem.with_suffix(".dot").write_text(dot, encoding="utf-8")
    # Caminho do PNG de saída.
    png_path = stem.with_suffix(".png")
    # Fase 2: só tentar o Graphviz se o binário 'dot' existir no PATH — evita o Source.render
    # gravar um arquivo-fonte e falhar depois (deixando lixo sem extensão para trás).
    if shutil.which("dot"):
        try:
            # Import tardio: só é necessário se o binário existir.
            import graphviz
            # Renderiza para {stem}.png; cleanup remove o arquivo-fonte temporário do graphviz.
            graphviz.Source(dot).render(filename=stem.name, directory=str(stem.parent),
                                        format="png", cleanup=True)
            # Saída: PNG do Graphviz.
            return png_path
        except Exception:
            # Se o Graphviz falhar mesmo com o binário presente, cai para o matplotlib abaixo.
            pass
    # Fase 3: fallback matplotlib (não depende de binário do sistema; roda se não houve
    # 'dot' no PATH ou se o Graphviz falhou acima).
    fig, ax = plt.subplots(figsize=(16, 9))
    # Desenha a árvore diretamente na figura.
    plot_tree(tree, feature_names=list(feature_names), filled=True, rounded=True,
              fontsize=8, ax=ax, precision=4)
    # Salva o PNG e fecha a figura (libera memória).
    fig.savefig(png_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    # Saída: PNG do matplotlib.
    return png_path
