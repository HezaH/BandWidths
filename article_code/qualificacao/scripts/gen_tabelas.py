"""Gera linhas LaTeX das tabelas do capítulo de resultados a partir das tabelas consolidadas.

Uso: python gen_tabelas.py <article_code> <saida.tex>
Somente leitura sobre article_code/comparison/tabelas.
"""
import sys
from pathlib import Path

import pandas as pd

base, out = Path(sys.argv[1]), Path(sys.argv[2])
tab = base / "comparison" / "tabelas"


def num(v, dec=0):
    """Formata com separador de milhar '.' e decimal ','."""
    if pd.isna(v):
        return "--"
    s = f"{v:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def tt(name):
    return "\\texttt{" + name.replace("_", "\\_") + "}"


CENT = {"Eigenvector": "Autovetor", "PageRank": "PageRank", "Betweenness": "Intermediação",
        "Closeness": "Proximidade", "Harmonic Centrality": "Harmônica", "Degree": "Grau",
        "Katz Centrality": "Katz"}

# Tabela exploratória (valores do capítulo original): instância, inicial, banda obtida, centralidade, arestas, nós, decay
EXPL = """bp_0 1549 573 Eigenvector 3275 822 63.01
bp_1000 1643 639 Eigenvector 4657 822 61.11
bp_1200 1643 641 PageRank 4720 822 60.99
bp_1400 1643 643 Betweenness 4785 822 60.86
bp_1600 1643 646 Closeness 4835 822 60.68
bp_200 1633 596 Betweenness 3800 822 63.50
bp_400 1627 628 Closeness 4026 822 61.40
bp_600 1627 624 Harmonic_Centrality 4170 822 61.65
bp_800 1643 631 PageRank 4530 822 61.59
shl_0 1285 523 PageRank 1682 663 59.30
lshp1009 1953 51 Degree 2928 1009 97.39
lshp1270 2457 59 Degree 3699 1270 97.60
lshp1561 3019 68 Degree 4560 1561 97.75
lshp1882 3641 74 Degree 5511 1882 97.97
lshp2233 4333 80 Degree 6552 2233 98.15
lshp2614 5085 89 Degree 7683 2614 98.25
lshp3025 5897 95 Degree 8904 3025 98.39
lshp3466 6769 104 Degree 10215 3466 98.46
lshp_265 511 26 Degree 744 265 94.91
lshp_406 783 33 Degree 1155 406 95.79
bcsstk01 71 29 Harmonic_Centrality 176 48 59.15
bcsstk02 131 65 Katz_Centrality 2145 66 50.38
bcsstk04 109 58 Closeness 1758 132 46.79
bcsstk05 55 29 Katz_Centrality 1135 153 47.27
bcsstk06 147 78 Eigenvector 3720 420 46.94
bcsstk07 147 78 Closeness 3720 420 46.94
bcsstk13 2509 561 Degree 40940 2003 77.64
orsirr_1 1185 205 Degree 5828 1030 82.70
orsirr_2 1185 199 Katz_Centrality 5084 886 83.21
bfwa398 185 97 Degree 3280 398 47.57
bfwa62 77 23 Degree 388 62 70.13
bfwa782 265 145 Harmonic_Centrality 6732 782 45.28
dw1024 2133 117 Degree 8066 2048 94.51
dw256A 537 66 Degree 1968 512 87.71
dw256B 555 57 PageRank 1988 512 89.73
dw4096 9241 244 Harmonic_Centrality 33554 8192 97.36"""

r = pd.read_csv(tab / "resumo_por_instancia.csv").set_index("instance")
lines = ["% --- tab:resultados (exploratória) ---"]
worse = equal = better = 0
ratios = []
for row in EXPL.splitlines():
    inst, ini, bc, cent, m, n, dec = row.split()
    ini, bc, m, n, dec = int(ini), int(bc), int(m), int(n), float(dec)
    b0, rcm = int(r.loc[inst, "original_bw"]), int(r.loc[inst, "rcm_bw"])
    ratio = bc / rcm
    ratios.append(ratio)
    worse += bc > rcm; equal += bc == rcm; better += bc < rcm
    red0 = 100 * (b0 - bc) / b0
    lines.append(f"{tt(inst)} & {num(n)} & {num(m)} & {num(ini)} & {num(b0)} & {CENT[cent.replace('_', ' ')]} & "
                 f"{num(bc)} & {num(rcm)} & {num(ratio, 2)} & {num(dec, 1)} & {num(red0, 1)} \\\\")
lines.append(f"% pior/igual/melhor que RCM: {worse}/{equal}/{better}; mediana razão {pd.Series(ratios).median():.3f}")

# Tabela SBPO (26 instâncias)
s = pd.read_csv(tab / "sbpo_tabela3_vs_execucoes.csv")
lines.append("% --- tab:res-sbpo ---")
for _, x in s.iterrows():
    lines.append(f"{tt(x['instance'])} & {num(x.art_original)} & {num(x.art_cuthill)} & {num(x.art_qmch)} & "
                 f"{num(x.original_bw)} & {num(x.rcm_bw)} & {num(x.full_rcm)} & {num(x.run_best)} & "
                 f"{num(x.random_best)} & {num(x.lower_bound)} \\\\")

# Tabela survey
sv = r[r["dataset"] == "survey"].sort_values("run_nodes")
lines.append("% --- tab:res-survey ---")
for inst, x in sv.iterrows():
    lines.append(f"{tt(inst)} & {num(x.run_nodes)} & {num(x.run_edges)} & {num(x.rcm_bw)} & {num(x.run_best)} & "
                 f"{num(x.random_best)} & {num(x.lower_bound)} & {num(x.vs_rcm_pct, 1)} & {num(x.global_time_s, 0)} \\\\")

# Resumo por classe
lines.append("% --- tab:res-classes ---")
nd = r[r["dataset"] == "newdata"]


def wtl(d):
    return (f"{(d.vs_rcm_pct < 0).sum()}/{(d.vs_rcm_pct == 0).sum()}/{(d.vs_rcm_pct > 0).sum()} & "
            f"{num(d.vs_rcm_pct.median(), 1)}")


for c, d in nd.groupby("classe"):
    lines.append(f"{c} & {len(d)} & {wtl(d)} \\\\")
lines.append(f"newdata & {len(nd)} & {wtl(nd)} \\\\")
lines.append(f"survey & {len(sv)} & {wtl(sv)} \\\\")
lines.append(f"total & {len(r)} & {wtl(r)} \\\\")
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
