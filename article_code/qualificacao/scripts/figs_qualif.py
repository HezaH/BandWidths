"""Figuras novas do documento de qualificação (Estudos I e III).

Uso:
    python figs_qualif.py <resumo_por_instancia.csv> <oracle_newdata_por_instancia.csv> <pasta_saida>

Lê as tabelas consolidadas de article_code/comparison/tabelas (somente leitura)
e grava dois PNGs na pasta de saída, no mesmo estilo de icits2026/analise_icits.py.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
import pandas as pd

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"


def style(ax, grid_axis="both"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "\u2212"))


def fig_estudo1(resumo, path):
    df = pd.read_csv(resumo)
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=160)
    series = [("newdata", "newdata (82 instâncias)", BLUE, "o"),
              ("survey", "survey (22 instâncias)", ORANGE, "s")]
    for key, label, color, marker in series:
        d = df[df["dataset"] == key]
        ax.scatter(d["run_nodes"], d["vs_rcm_pct"], s=34, color=color, marker=marker, label=label,
                   zorder=3, edgecolors="white", linewidths=1.0)
    ax.set_xscale("log")
    ax.axhline(0, color=INK, lw=1.2, zorder=2)
    ax.text(1.0, 0, " RCM", color=INK, fontsize=8, va="center", ha="left",
            transform=ax.get_yaxis_transform())
    # rótulos seletivos: o melhor e o pior caso
    for idx in (df["vs_rcm_pct"].idxmin(), df["vs_rcm_pct"].idxmax()):
        r = df.loc[idx]
        txt = f"{r['instance']} ({r['vs_rcm_pct']:+.1f}%)".replace(".", ",").replace("-", "\u2212")
        ax.annotate(txt, (r["run_nodes"], r["vs_rcm_pct"]), xytext=(-7, -3), textcoords="offset points",
                    fontsize=7.5, color=INK, ha="right")
    ax.set_xlabel("Número de vértices do grafo processado (escala logarítmica)", fontsize=8, color=INK)
    ax.set_ylabel("Diferença da melhor banda\nem relação ao RCM (%)", fontsize=8, color=INK)
    style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              handletextpad=0.2, columnspacing=1.2)
    ax.text(0.995, 0.97, "abaixo da linha do RCM: banda menor (melhor)", transform=ax.transAxes, fontsize=7.5,
            color=MUTED, ha="right", va="top")
    ax.set_title("Estudo I: melhor banda obtida versus RCM (SciPy), por tamanho do grafo",
                 fontsize=9, loc="left", color=INK, pad=20)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return df


def fig_estudo3(oracle, path):
    df = pd.read_csv(oracle)
    cat = np.select([df["gain_honest_pct"] <= 0, df["gain_honest_pct"] < df["noise_pct"]],
                    ["sem ganho", "dentro do ruído"], "acima do ruído")
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=160)
    series = [("acima do ruído", BLUE, "o"), ("dentro do ruído", ORANGE, "s"), ("sem ganho", AQUA, "D")]
    for key, color, marker in series:
        d = df[cat == key]
        ax.scatter(d["noise_pct"], d["gain_honest_pct"], s=34, color=color, marker=marker,
                   label=f"{key} ({len(d)})", zorder=3, edgecolors="white", linewidths=1.0)
    lim = max(df["noise_pct"].max(), df["gain_honest_pct"].max()) * 1.05
    xs = np.array([0, lim])
    ax.plot(xs, xs, color=MUTED, lw=1.0, ls="--", zorder=2)
    ax.text(lim * 0.80, lim * 0.80, "ganho = ruído ", color=MUTED, fontsize=7.5, ha="right", va="bottom",
            rotation=0)
    ax.axhline(0, color=INK, lw=1.2, zorder=2)
    ax.set_xlim(-0.25, lim)
    ax.xaxis.set_major_formatter(COMMA)
    ax.yaxis.set_major_formatter(COMMA)
    ax.set_xlabel("Ruído entre sementes (desvio-padrão com centralidade fixa, em % da média da aleatória)", fontsize=8, color=INK)
    ax.set_ylabel("Ganho da melhor centralidade fixa\n(escolha honesta) sobre a aleatória (%)", fontsize=8,
                  color=INK)
    style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3,
              handletextpad=0.2, columnspacing=1.2)
    ax.set_title("Estudo III: ganho potencial de fixar a centralidade versus ruído das sementes (82 instâncias)",
                 fontsize=9, loc="left", color=INK, pad=20)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return pd.Series(cat).value_counts()


if __name__ == "__main__":
    resumo, oracle, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    d1 = fig_estudo1(resumo, out / "fig_estudo1_vs_rcm.png")
    print("Estudo I:", len(d1), "instâncias; mediana", round(d1["vs_rcm_pct"].median(), 2))
    print("Estudo III categorias:", fig_estudo3(oracle, out / "fig_estudo3_ganho_ruido.png").to_dict())
