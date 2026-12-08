"""Relatório único em HTML: respostas às considerações do artigo ICITS 2026 com os resultados de E1, E2 e E3.

Lê os resultados brutos (results/ e results_sbpo_parent/: runs.csv e decisions.csv) e as tabelas de
analise/ (geradas por analise_icits.py), refaz as análises novas (critério do SBS, custo até o RCM,
degenerescência do estado, concentração das ações no treino, correlação das sementes no início PP) e
grava um único arquivo HTML autocontido (gráficos SVG, sem dependências externas).

Uso (a partir de article_code):
    python icits2026/analise_consideracoes.py
    -> icits2026/analise/consideracoes_icits.html
"""
import html
import itertools
import json
import math
import os
from datetime import date

import numpy as np
import pandas as pd
from scipy import stats

import analise_icits as an
import report_icits as rep

HERE = os.path.dirname(os.path.abspath(__file__))
R_ART = os.path.join(HERE, "results")
R_PAI = os.path.join(HERE, "results_sbpo_parent")
AN = os.path.join(HERE, "analise")
OUT = os.path.join(AN, "consideracoes_icits.html")

DISC = an.DISCRIM
MESHES = ["lshp_265", "lshp_406", "lshp1009", "lshp1270", "lshp1561", "lshp1882"]
FIXED = [m for m in an.FIXED]


def pn(i):
    return i.replace("lshp_", "lshp")


def esc(s):
    return html.escape(str(s))


# ----------------------------------------------------------------------------------------------
# Valores publicados no artigo (samplepaper.tex), para comparação
# ----------------------------------------------------------------------------------------------
PAPER_T3 = {  # DQN, Random, SBS, VBS
    "bcsstk01": (26.20, 26.43, 25.97, 25.83), "bp_0": (573.43, 572.93, 572.93, 572.70),
    "bp_200": (600.57, 597.30, 598.07, 597.63), "lshp_265": (25.00, 25.00, 25.20, 24.40),
    "lshp_406": (31.37, 31.27, 31.83, 30.67), "lshp1009": (51.23, 50.80, 50.40, 50.40),
    "lshp1270": (58.07, 57.63, 56.93, 56.93), "lshp1561": (64.27, 64.27, 63.50, 63.50),
    "lshp1882": (70.93, 70.73, 70.03, 70.03), "shl_0": (493.33, 497.80, 501.17, 485.00)}
PAPER_T4 = {  # (W/T/L vs Random, p_H, W/T/L vs SBS, p_H) do ponto de vista do DQN
    "bcsstk01": ("10/15/5", 0.179, "4/16/10", 0.179), "bp_0": ("19/0/11", 0.959, "10/3/17", 0.852),
    "bp_200": ("7/1/22", 0.022, "8/3/19", 0.036), "lshp_265": ("8/15/7", 0.953, "8/20/2", 0.116),
    "lshp_406": ("5/17/8", 0.499, "14/14/2", 0.006), "lshp1009": ("2/14/14", 0.003, "2/8/20", 0.0005),
    "lshp1270": ("6/8/16", 0.056, "1/7/22", 0.0005), "lshp1561": ("10/10/10", 1.0, "3/8/19", 0.001),
    "lshp1882": ("9/8/13", 0.465, "1/7/22", 0.0005), "shl_0": ("18/1/11", 0.076, "22/2/6", 0.001)}
PAPER_PP = {  # variação com início PP (%): DQN, Random
    "bcsstk01": (7.25, 6.81), "bp_0": (9.69, 9.74), "bp_200": (5.33, 5.79), "shl_0": (10.03, 9.21),
    "lshp_265": (-4.28, -4.40), "lshp_406": (-4.37, -3.97), "lshp1009": (-3.77, -2.70),
    "lshp1270": (-3.69, -3.12), "lshp1561": (-3.07, -3.22), "lshp1882": (-2.72, -2.49)}


# ----------------------------------------------------------------------------------------------
# Cálculos
# ----------------------------------------------------------------------------------------------
def wilcoxon(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    if np.all(d == 0):
        return 1.0
    return float(stats.wilcoxon(x, y, zero_method="wilcox", correction=False, method="approx").pvalue)


def holm(p):
    p = np.asarray(p, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def compare(runs, a, b, insts=DISC):
    p = runs.pivot_table(index=["Instance", "Seed"], columns="Method", values="Best Bandwidth")
    rows, ps = [], []
    for i in insts:
        x, y = p.loc[i][a].values, p.loc[i][b].values
        ps.append(wilcoxon(x, y))
        rows.append(dict(inst=i, a=x.mean(), b=y.mean(), diff=(x - y).mean(),
                         wtl=f"{(x < y).sum()}/{(x == y).sum()}/{(x > y).sum()}"))
    for r, q, praw in zip(rows, holm(ps), ps):
        r["pH"], r["p"] = float(q), praw
    return rows


def gap_by_sbs(runs):
    nm = runs.groupby(["Method", "Instance"])["Normalized Bandwidth"].mean().unstack()
    bw = runs.groupby(["Method", "Instance"])["Best Bandwidth"].mean().unstack()[DISC]
    vbs = nm.loc[FIXED].min(axis=0).mean()
    exc = (100 * (bw / bw.loc[FIXED].min(axis=0) - 1)).mean(axis=1)
    crits = [("Melhor rank médio (critério do artigo)", nm.loc[FIXED].rank(axis=0).mean(axis=1).idxmin()),
             ("Menor banda normalizada média (escala do GapClosed)", nm.loc[FIXED].mean(axis=1).idxmin()),
             ("Menor excesso médio sobre o VBS", exc.loc[FIXED].idxmin())]
    rows = []
    for label, sbs in crits:
        s = nm.loc[sbs].mean()
        row = dict(crit=label, sbs=sbs.replace("Fixed:", ""), gap=s - vbs)
        for m in ["DQN", "Random", "AP", "UCB1"]:
            row[m] = 100 * (s - nm.loc[m].mean()) / (s - vbs)
        rows.append(row)
    return rows, exc


def excess_over_vbs(runs, methods):
    bw = runs.groupby(["Method", "Instance"])["Best Bandwidth"].mean().unstack()[DISC]
    vbs = bw.loc[FIXED].min(axis=0)
    return {m: (100 * (bw.loc[m] / vbs - 1)).to_dict() for m in methods}


def pp_change(runs):
    bw = runs.groupby(["Method", "Instance"])["Best Bandwidth"].mean().unstack()
    return {i: (100 * (bw.loc["DQN-PP", i] / bw.loc["DQN", i] - 1), 100 * (bw.loc["Random-PP", i] / bw.loc["Random", i] - 1))
            for i in DISC}


def seed_correlation(runs):
    p = runs.pivot_table(index=["Instance", "Seed"], columns="Method", values="Best Bandwidth")
    out = {}
    for i in DISC:
        x = p.loc[i]

        def c(a, b):
            if x[a].std() == 0 or x[b].std() == 0:
                return None
            return float(stats.pearsonr(x[a], x[b])[0])
        out[i] = dict(base=c("DQN", "Random"), pp=c("DQN-PP", "Random-PP"), sd_pp=float(x["DQN-PP"].std()),
                      ident_pp=float((x["DQN-PP"] == x["Random-PP"]).mean()))
    return out


def decision_analyses(results_dir):
    inst = pd.read_csv(os.path.join(results_dir, "instances.csv")).set_index("Instance")
    runs = pd.read_csv(os.path.join(results_dir, "runs.csv"))
    dec = pd.read_csv(os.path.join(results_dir, "decisions.csv"),
                      dtype={"Instance": "category", "Method": "category", "Phase": "category", "Action": "category"})
    dec = dec[dec.Instance.isin(DISC)]
    dec["B0"] = dec.Instance.map(inst["Initial Bandwidth"]).astype(float)
    dec["RCM"] = dec.Instance.map(inst["RCM Bandwidth"]).astype(float)
    vbs = runs[runs.Method.isin(FIXED)].groupby(["Instance", "Method"])["Best Bandwidth"].mean().groupby(level=0).min()
    dec["VBS"] = dec.Instance.map(vbs).astype(float)
    res = {}

    # custo (em decisões de 15 construções) até alcançar / superar o RCM
    budget = {}
    for m in ["DQN", "Random", "AP", "Fixed:Degree"]:
        s = dec[dec.Method == m]
        for i in DISC:
            si = s[s.Instance == i]
            le = si[si.Incumbent <= si.RCM].groupby("Seed").Decision.min()
            lt = si[si.Incumbent < si.RCM].groupby("Seed").Decision.min()
            budget[(m, i)] = dict(le_d1=100 * (le <= 1).sum() / 30, le_d10=100 * (le <= 10).sum() / 30,
                                  le_ever=100 * len(le) / 30, lt_ever=100 * len(lt) / 30,
                                  lt_med=float(lt.median()) if len(lt) else None)
    res["budget"] = budget

    # curvas: excesso do incumbente sobre o VBS (%) por decisão
    curves = {}
    for m in ["DQN", "Random", "AP", "Fixed:Degree"]:
        s = dec[dec.Method == m]
        e = 100 * (s.Incumbent / s.VBS - 1)
        curves[m] = e.groupby([s.Instance.astype(str), s.Decision]).mean().groupby(level=1).mean().tolist()
    res["curves"] = curves

    # concentração das ações na fase de treino
    conc = {}
    for m in ["DQN", "UCB1", "AP", "Random"]:
        s = dec[(dec.Method == m) & (dec.Phase == "train")]
        cnt = s.groupby(["Instance", "Seed", "Action"], observed=True).size()
        p = cnt / cnt.groupby(level=[0, 1], observed=True).transform("sum")
        ent = -(p * np.log(p)).groupby(level=[0, 1], observed=True).sum() / np.log(7)
        s2 = s[s.Decision > 150]
        cnt2 = s2.groupby(["Instance", "Seed", "Action"], observed=True).size()
        p2 = cnt2 / cnt2.groupby(level=[0, 1], observed=True).transform("sum")
        conc[m] = dict(entropy=float(ent.mean()), top=100 * float(p.groupby(level=[0, 1], observed=True).max().mean()),
                       top2=100 * float(p2.groupby(level=[0, 1], observed=True).max().mean()))
    res["conc"] = conc

    # estado do DQN: variação das features depois da 1ª decisão, e escala da recompensa
    s = dec[(dec.Method == "DQN") & (dec.Phase == "train")].sort_values(["Instance", "Seed", "Decision"]).copy()
    s["Bt"] = s.Bandwidth / s.B0
    s["Bs"] = s.Incumbent / s.B0
    s2 = s[s.Decision >= 2]
    g = s2.groupby(["Instance", "Seed"], observed=True)
    sd = g[["Bt", "Bs"]].std().groupby(level=0, observed=True).mean()
    rng = g["Bs"].agg(lambda x: x.max() - x.min()).groupby(level=0, observed=True).mean()
    r1 = s[s.Decision == 1].groupby("Instance", observed=True).Reward.mean()
    rsd = s2.groupby("Instance", observed=True).Reward.std()
    res["state"] = {i: dict(sd_Bt=float(sd.loc[i, "Bt"]), sd_Bs=float(sd.loc[i, "Bs"]), rng_Bs=float(rng.loc[i]),
                            r1=float(r1.loc[i]), rsd=float(rsd.loc[i])) for i in DISC}
    return res


# ----------------------------------------------------------------------------------------------
# Gráficos SVG
# ----------------------------------------------------------------------------------------------
_ids = itertools.count(1)


def nice_ticks(lo, hi, n=5):
    span = (hi - lo) or 1.0
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if raw <= m * mag)
    v, ticks = math.floor(lo / step) * step, []
    while v <= math.ceil(hi / step) * step + 1e-9:
        ticks.append(round(v, 10))
        v += step
    return ticks


def fmt_num(v, fmt):
    return fmt.format(v).replace("-", "−").replace(".", ",")


def legend(series):
    items = "".join(f'<span class="lg"><i style="background:var(--{s["cls"]})"></i>{esc(s["name"])}</span>' for s in series)
    return f'<div class="legend">{items}</div>'


def table_view(cats, series, fmt, unit, extra_cols=None):
    head = "".join(f"<th>{esc(s['name'])}</th>" for s in series)
    if extra_cols:
        head += "".join(f"<th>{esc(n)}</th>" for n, _ in extra_cols)
    body = ""
    for k, c in enumerate(cats):
        cells = "".join(f"<td>{'—' if s['values'][k] is None else fmt_num(s['values'][k], fmt) + unit}</td>" for s in series)
        if extra_cols:
            cells += "".join(f"<td>{esc(vals[k])}</td>" for _, vals in extra_cols)
        body += f"<tr><td>{esc(c)}</td>{cells}</tr>"
    return (f'<details class="tv"><summary>Ver os dados em tabela</summary><table class="num"><thead><tr><th></th>{head}'
            f"</tr></thead><tbody>{body}</tbody></table></details>")


def bar_path(xa, xb, y, h, r=4.0):
    """Barra horizontal de xa (linha de base) a xb, com a ponta de dados arredondada."""
    if abs(xb - xa) < 0.5:
        return f"M{xa:.1f},{y:.1f}h0.5v{h:.1f}h-0.5Z"
    r = min(r, h / 2, abs(xb - xa))
    if xb > xa:
        return (f"M{xa:.1f},{y:.1f}H{xb - r:.1f}Q{xb:.1f},{y:.1f} {xb:.1f},{y + r:.1f}V{y + h - r:.1f}"
                f"Q{xb:.1f},{y + h:.1f} {xb - r:.1f},{y + h:.1f}H{xa:.1f}Z")
    return (f"M{xa:.1f},{y:.1f}H{xb + r:.1f}Q{xb:.1f},{y:.1f} {xb:.1f},{y + r:.1f}V{y + h - r:.1f}"
            f"Q{xb:.1f},{y + h:.1f} {xb + r:.1f},{y + h:.1f}H{xa:.1f}Z")


def hbars(cats, series, *, xlabel, fmt="{:.1f}", unit="%", refs=(), bar=8, gap=2, label_w=96, width=760,
          title="", extra_cols=None, domain=None):
    n = len(series)
    group_h = n * bar + (n - 1) * gap
    pad = 9
    top, axis_h = 22 if refs else 8, 40
    plot_h = len(cats) * (group_h + 2 * pad)
    H = top + plot_h + axis_h
    x0, x1 = label_w, width - 18
    vals = [v for s in series for v in s["values"] if v is not None] + [r[0] for r in refs] + [0]
    ticks = nice_ticks(*(domain or (min(vals), max(vals))))
    lo, hi = ticks[0], ticks[-1]

    def sx(v):
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)
    o = [f'<svg class="chart" viewBox="0 0 {width} {H}" role="img" aria-label="{esc(title)}">']
    for t in ticks:
        o.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{top}" y2="{top + plot_h}"/>')
        o.append(f'<text class="tick" x="{sx(t):.1f}" y="{top + plot_h + 16}" text-anchor="middle">{fmt_num(t, "{:g}")}</text>')
    o.append(f'<text class="axt" x="{(x0 + x1) / 2:.1f}" y="{H - 6}" text-anchor="middle">{esc(xlabel)}</text>')
    for k, c in enumerate(cats):
        yg = top + k * (group_h + 2 * pad) + pad
        o.append(f'<text class="cat" x="{x0 - 8}" y="{yg + group_h / 2 + 4:.1f}" text-anchor="end">{esc(c)}</text>')
        for j, s in enumerate(series):
            v = s["values"][k]
            if v is None:
                continue
            y = yg + j * (bar + gap)
            tip = json.dumps({"h": c, "rows": [[s["cls"], fmt_num(v, fmt) + unit, s["name"]]]}, ensure_ascii=False)
            o.append(f'<path class="mk" style="fill:var(--{s["cls"]})" d="{bar_path(sx(0), sx(v), y, bar)}" data-tip="{esc(tip)}"/>')
    o.append(f'<line class="base" x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{top - 2}" y2="{top + plot_h}"/>')
    for v, lab in refs:
        o.append(f'<line class="ref" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{top - 4}" y2="{top + plot_h}"/>')
        o.append(f'<text class="reft" x="{sx(v) + 4:.1f}" y="{top - 8}">{esc(lab)}</text>')
    o.append("</svg>")
    return legend(series) + "".join(o) + table_view(cats, series, fmt, unit, extra_cols)


def log_lines(x, series, *, title, ylabel, ymin=0.1, ymax=20, width=380, height=270):
    cid = f"lc{next(_ids)}"
    x0, x1, top, bot = 48, width - 12, 12, height - 40
    lx0, lx1 = 0.0, math.log10(x[-1])
    ly0, ly1 = math.log10(ymin), math.log10(ymax)

    def sx(v):
        return x0 + (math.log10(v) - lx0) / (lx1 - lx0) * (x1 - x0)

    def sy(v):
        return bot - (math.log10(max(v, ymin)) - ly0) / (ly1 - ly0) * (bot - top)
    o = [f'<svg class="chart lc" id="{cid}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    for t in [y for y in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if ymin <= y <= ymax]:
        o.append(f'<line class="grid" x1="{x0}" x2="{x1}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>')
        o.append(f'<text class="tick" x="{x0 - 6}" y="{sy(t) + 4:.1f}" text-anchor="end">{fmt_num(t, "{:g}")}</text>')
    for t in (1, 2, 5, 10, 20, 50, 100, 200, 360):
        o.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{top}" y2="{bot}"/>')
        o.append(f'<text class="tick" x="{sx(t):.1f}" y="{bot + 15}" text-anchor="middle">{t}</text>')
    o.append(f'<line class="base" x1="{x0}" x2="{x1}" y1="{bot}" y2="{bot}"/>')
    o.append(f'<line class="ref" x1="{sx(300):.1f}" x2="{sx(300):.1f}" y1="{top}" y2="{bot}"/>')
    o.append(f'<text class="reft" x="{sx(300) - 4:.1f}" y="{top + 10}" text-anchor="end">fim do treino</text>')
    o.append(f'<text class="axt" x="{(x0 + x1) / 2:.1f}" y="{height - 6}" text-anchor="middle">decisão (escala log)</text>')
    o.append(f'<text class="axt" transform="translate(12,{(top + bot) / 2:.1f}) rotate(-90)" text-anchor="middle">{esc(ylabel)}</text>')
    for s in series:
        pts = " ".join(f"{sx(xi):.1f},{sy(v):.1f}" for xi, v in zip(x, s["values"]))
        o.append(f'<polyline class="ln" style="stroke:var(--{s["cls"]})" points="{pts}"/>')
    o.append(f'<line class="xh" x1="0" x2="0" y1="{top}" y2="{bot}" visibility="hidden"/>')
    for s in series:
        o.append(f'<circle class="dot" r="4" style="fill:var(--{s["cls"]})" visibility="hidden"/>')
    o.append(f'<rect class="hit" x="{x0}" y="{top}" width="{x1 - x0}" height="{bot - top}"/>')
    o.append("</svg>")
    meta = dict(x0=x0, x1=x1, lx0=lx0, lx1=lx1, ly0=ly0, ly1=ly1, top=top, bot=bot, ymin=ymin, n=len(x), title=title,
                series=[dict(name=s["name"], cls=s["cls"], v=[round(v, 3) for v in s["values"]]) for s in series])
    o.append(f'<script type="application/json" data-for="{cid}">{json.dumps(meta, ensure_ascii=False)}</script>')
    return "".join(o)


# ----------------------------------------------------------------------------------------------
# Componentes de texto
# ----------------------------------------------------------------------------------------------
BADGE = {"ok": ("✔", "Confirmada"), "part": ("◐", "Parcial"), "no": ("✖", "Não se sustenta"),
         "na": ("○", "Não verificável"), "new": ("✚", "Achado novo"), "warn": ("▲", "Atenção")}


def badge(kind, text=None):
    icon, label = BADGE[kind]
    return f'<span class="badge b-{kind}"><i>{icon}</i>{esc(text or label)}</span>'


def tile(label, value, note):
    return f'<div class="tile"><div class="tl">{esc(label)}</div><div class="tv2">{value}</div><div class="tn">{note}</div></div>'


def df_table(rows, cols, cls="num"):
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def f(v, d=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{d}f}".replace("-", "−").replace(".", ",")


def fp(p):
    if p < 0.001:
        return "&lt;0,001"
    return f(p, 3)


def sigb(p, txt=None):
    s = txt or fp(p)
    return f"<b>{s}</b>" if p < 0.05 else s


# ----------------------------------------------------------------------------------------------
# Montagem
# ----------------------------------------------------------------------------------------------
def build():
    ra = pd.read_csv(os.path.join(R_ART, "runs.csv"))
    rp = pd.read_csv(os.path.join(R_PAI, "runs.csv"))
    csv = lambda name: pd.read_csv(os.path.join(AN, name))
    print("analisando decisions.csv (construção do artigo)...", flush=True)
    da = decision_analyses(R_ART)
    print("analisando decisions.csv (ordem do pai)...", flush=True)
    dp = decision_analyses(R_PAI)

    mean_a = ra.groupby(["Method", "Instance"])["Best Bandwidth"].mean().unstack()
    std_a = ra.groupby(["Method", "Instance"])["Best Bandwidth"].std().unstack()
    mean_p = rp.groupby(["Method", "Instance"])["Best Bandwidth"].mean().unstack()
    inst = pd.read_csv(os.path.join(R_ART, "instances.csv")).set_index("Instance")
    gap_a, exc_a = gap_by_sbs(ra)
    gap_p, exc_p = gap_by_sbs(rp)
    gci = csv("gap_artigo.csv").set_index("método")
    fr = csv("friedman.csv")
    tost_a = csv("dqn_vs_random_tost.csv")
    tost_p = csv("dqn_vs_random_tost_pai.csv")
    tost_pp = an.paired_table(ra, "DQN-PP", "Random-PP", with_tost=True)
    corr = seed_correlation(ra)
    corr_p = seed_correlation(rp)
    ppc = pp_change(ra)
    ppc_p = pp_change(rp)
    e1 = pd.read_csv(os.path.join(R_PAI, "tables", "e1_construction_comparison.csv")).set_index("Instance")
    t4 = pd.read_csv(os.path.join(R_ART, "tables", "table4_posthoc.csv")).set_index("Instance")
    pol_a, pol_p = csv("politica_artigo.csv").set_index("Unnamed: 0"), csv("politica_pai.csv").set_index("Unnamed: 0")
    first_a, first_p = csv("primeira_decisao_artigo.csv"), csv("primeira_decisao_pai.csv")
    rew_a, rew_p = csv("recompensa_dqn_artigo.csv").set_index("Unnamed: 0"), csv("recompensa_dqn_pai.csv").set_index("Unnamed: 0")
    conv_a, conv_p = csv("convergencia_artigo.csv").set_index("Method"), csv("convergencia_pai.csv").set_index("Method")
    nd = csv("bcsstk_nao_discriminantes.csv")
    comps = {}
    for lab, runs in (("art", ra), ("pai", rp)):
        for a, b in [("DQN@half_unit_tie", "DQN"), ("AP@half_unit_tie", "AP"), ("UCB1@half_unit_tie", "UCB1"),
                     ("AP", "Random"), ("AP", "DQN"), ("UCB1", "Random"), ("DQN", "Random")]:
            comps[(lab, a, b)] = compare(runs, a, b)
    ap_vbs = csv("ap_vs_vbs.csv")

    S = []  # seções
    # ------------------------------------------------------------------ resumo
    g0 = gap_a[0]
    gmin = min(r["AP"] for r in gap_a)
    gmax = max(r["AP"] for r in gap_a)
    S.append(f"""
<section id="resumo">
<h2>1. Resumo: respostas diretas</h2>
<div class="tiles">
{tile("DQN × Random (TOST, δ = 1 unid. ou 1%)", "9 de 10", "instâncias com equivalência estatística; 10 de 10 com a ordem do pai")}
{tile("Escolha da melhor centralidade na fase gulosa", "14,8%", "DQN, contra 14,3% ao acaso e 40,0% do adaptive pursuit")}
{tile("GapClosed do adaptive pursuit (E3)", f"{f(gmin,0)}–{f(gmax,0)}%", "nos três critérios de SBS; o do DQN vai de −37% a +14%")}
{tile("Banda do DQN com a ordem do pai (E1)", "−16% a −36%", "e de 0,85 a 0,99 × RCM nas 10 instâncias discriminantes")}
</div>
<table class="ans">
<thead><tr><th>Pergunta ou consideração do artigo</th><th>Resposta com os dados</th><th>Situação</th></tr></thead>
<tbody>
<tr><td><b>P1.</b> O DQN agrega valor além da diversificação, com orçamento igual?</td>
<td>Não. O DQN é estatisticamente <b>equivalente</b> à seleção aleatória (não só "não diferente"), fica atrás de Katz, Degree e Random no Friedman e escolhe a melhor centralidade no nível do acaso.</td><td>{badge("ok", "Confirmada e reforçada")}</td></tr>
<tr><td><b>P2.</b> De onde vêm os ganhos?</td>
<td>Da construção. O início PP explica 2,2% a 4,2% nas malhas (e piora as outras famílias). A ordem dentro dos níveis (E1) explica 16% a 36% e elimina o fator de 1,5 frente ao RCM.</td><td>{badge("ok", "Confirmada e completada")}</td></tr>
<tr><td><b>E1.</b> Ordem do pai (Cuthill–McKee) dentro dos níveis</td>
<td>Era a causa do fator residual. Com 15 construções (1 decisão), o método já iguala ou supera o RCM em 67% a 83% das sementes nas malhas e em todas as de bcsstk01 e bp_200.</td><td>{badge("ok")}</td></tr>
<tr><td><b>E2.</b> Reescalar a recompensa para que toda melhoria valha mais que um empate</td>
<td>Nenhum efeito significativo (DQN, UCB1 e AP, nas duas construções). Empates são só 0,1% a 3% das decisões. A ameaça dominante é outra: a 1ª transição, normalizada por B0, concentra 90% a 97% da recompensa positiva nas malhas.</td><td>{badge("no", "Diagnóstico do artigo não se sustenta")}</td></tr>
<tr><td><b>E3.</b> Comparar com bandits (UCB1, adaptive pursuit)</td>
<td>O adaptive pursuit fecha {f(g0["AP"],0)}% do gap (IC 95%: 59% a 90%) e é o melhor rank de Friedman. O UCB1 degenerou em rodízio uniforme por um problema de escala da recompensa normalizada.</td><td>{badge("new", "Achado novo: seleção tem valor")}</td></tr>
<tr><td>Ameaça: SBS escolhido por rank, gap medido em banda normalizada</td>
<td>A ameaça se materializa. Com o SBS escolhido na própria escala do gap (Eigenvector), o GapClosed do DQN passa de +8% para <b>−37%</b>. Só o AP é robusto ao critério.</td><td>{badge("warn", "Métrica frágil")}</td></tr>
<tr><td>Ameaça: ausência de diferença não é equivalência</td>
<td>TOST pareado: equivalência em 9/10 instâncias (artigo) e 10/10 (pai). shl_0 é inconclusivo (σ ≈ 9).</td><td>{badge("ok", "Respondida")}</td></tr>
<tr><td>Ameaça: o início PP pode deixar as ações parecidas</td>
<td>Com PP + ordem do pai, DQN-PP e Random-PP dão resultados <b>idênticos semente a semente</b> em 5 das 10 instâncias, inclusive onde há variância (bcsstk01, shl_0). Ali a ação escolhida não muda nada.</td><td>{badge("ok", "Confirmada")}</td></tr>
<tr><td>Afirmação: aprender custa ~5,4% a 6,2% de tempo</td>
<td>Não verificável aqui: DQN e Random rodaram em momentos e cargas diferentes.</td><td>{badge("na")}</td></tr>
</tbody></table>
</section>""")

    # ------------------------------------------------------------------ artigo e protocolo
    S.append(f"""
<section id="artigo">
<h2>2. O que o artigo propõe e como foi testado</h2>
<p>O artigo <i>A Matched-Budget Assessment of DQN Centrality Selection for Matrix Bandwidth Minimization</i> avalia um DQN que escolhe,
a cada decisão, uma de sete centralidades para guiar 15 construções aleatorizadas por níveis (BFS com LCR, α = 0,3). São 300 decisões de treino
e 60 gulosas, ou 5.400 construções por execução. Ele faz duas perguntas:</p>
<ol>
<li><b>P1:</b> a política aprendida escolhe melhor do que um seletor que não sabe nada (Random), com o mesmo orçamento?</li>
<li><b>P2:</b> se não escolhe, de onde vêm as melhorias que o método obtém?</li>
</ol>
<p>A conclusão do artigo propõe três próximos passos, que aqui viraram as extensões:
<b>E1</b>, ordem do pai dentro dos níveis (Cuthill–McKee); <b>E2</b>, recompensa em que toda melhoria estrita vale mais que um empate (empate = 0,5/B0);
<b>E3</b>, bandits UCB1 e adaptive pursuit (AP) como comparadores. A seção de discussão lista ainda as ameaças à validade, respondidas na seção 10.</p>
{df_table([
    ["Instâncias", "13 HB (4 bcsstk, 6 malhas lshp, bp_0, bp_200, shl_0); 10 discriminantes (bcsstk04/05/06 devolvem B0 em todas as sementes)"],
    ["Sementes e orçamento", "30 sementes pareadas; 300 + 60 decisões × 15 construções = 5.400 construções por execução"],
    ["Execuções", f"{len(ra):,} com a construção do artigo + {len(rp):,} com a ordem do pai = {len(ra) + len(rp):,}".replace(",", ".")],
    ["Métodos", "DQN, Random, 7 centralidades fixas, DQN-PP e Random-PP (ablação), UCB1 e AP (E3), versões E2 de DQN, UCB1 e AP"],
    ["Estatística", "Wilcoxon pareado (aprox. normal, zeros removidos, sem correção), Holm, Friedman, TOST pareado, bootstrap das sementes"],
    ["Dados", "<code>results/</code> (construção do artigo) e <code>results_sbpo_parent/</code> (E1): <code>runs.csv</code> e <code>decisions.csv</code>"],
], ["Item", "Valor"], cls="kv")}
</section>""")

    # ------------------------------------------------------------------ fidelidade
    rows = []
    for i in DISC:
        pd_, pr, ps, pv = PAPER_T3[i]
        sbs = mean_a.loc["Fixed:Katz", i]
        vbs = mean_a.loc[FIXED, i].min()
        rows.append([pn(i), int(inst.loc[i, "Initial Bandwidth"]), int(inst.loc[i, "RCM Bandwidth"]),
                     f"{f(mean_a.loc['DQN', i])} <span class='mut'>({f(pd_)})</span>",
                     f"{f(mean_a.loc['Random', i])} <span class='mut'>({f(pr)})</span>",
                     f"{f(sbs)} <span class='mut'>({f(ps)})</span>",
                     f"{f(vbs)} <span class='mut'>({f(pv)})</span>",
                     mean_a.loc[FIXED, i].idxmin().replace("Fixed:", "")])
    t3 = df_table(rows, ["Instância", "B0", "RCM", "DQN", "Random", "SBS (Katz)", "VBS", "Centralidade VBS"])
    # Tabela 4: concordância de significância
    rows4, agree = [], 0
    for i in DISC:
        wa, pa, ws, ps_ = PAPER_T4[i]
        w_r, p_r = t4.loc[pn(i), "vs Random W/T/L"], t4.loc[pn(i), "vs Random p_H"]
        w_s, p_s = t4.loc[pn(i), "vs SBS W/T/L"], t4.loc[pn(i), "vs SBS p_H"]

        def dirn(wtl, p):
            w, _, l = map(int, wtl.split("/"))
            return "=" if p >= 0.05 else ("melhor" if w > l else "pior")
        a1, b1, a2, b2 = dirn(wa, pa), dirn(w_r, p_r), dirn(ws, ps_), dirn(w_s, p_s)
        agree += (a1 == b1) + (a2 == b2)
        rows4.append([pn(i), f"{wa} · {sigb(pa)}", f"{w_r} · {sigb(p_r)}", "✔" if a1 == b1 else "✖",
                      f"{ws} · {sigb(ps_)}", f"{w_s} · {sigb(p_s)}", "✔" if a2 == b2 else "✖"])
    t4h = df_table(rows4, ["Instância", "vs Random: artigo", "vs Random: reprodução", "Igual?",
                           "vs SBS: artigo", "vs SBS: reprodução", "Igual?"])
    claims = [
        ("Instâncias (B0 e RCM)", "Tab. 3", "13/13 idênticos", "ok"),
        ("Médias de DQN, Random, SBS e VBS", "Tab. 3", "diferença mediana 0,15%, máx. 0,89%", "ok"),
        ("SBS = Katz (rank médio 2,50)", "Seç. 4.1", "Katz, rank 2,46", "ok"),
        ("Friedman rejeita; Degree, Katz e Random à frente do DQN", "χ² = 52,2", "χ² = 46,3; mesma ordem (Katz e Degree trocam)", "ok"),
        ("DQN não é melhor que o Random", "pior em bp_200 e lshp1009", "pior só em lshp406; equivalente em 9/10 (TOST)", "ok"),
        ("Padrão de significância por instância (Tab. 4)", "—", f"{agree} de 20 testes concordam no veredito", "part"),
        ("GapClosed: DQN 2,2%, Random ≈ −19%", "Seç. 4.2", "8,1% e 6,3%, com IC de ±20 p.p. e sinal dependente do SBS", "part"),
        ("Fase gulosa quase nunca melhora", "20/390", "23/390", "ok"),
        ("PP melhora todas as malhas", "−2,5% a −4,4%", "−2,2% a −4,2%", "ok"),
        ("PP piora as demais famílias", "+5,3% a +10,0%", "+3,1% a +8,3% (variância alta em bp)", "ok"),
        ("DQN-PP = Random-PP", "p_H ≥ 0,317", "p_H = 1,0 em todas; TOST na seção 4", "ok"),
        ("Fator residual de ~1,5 frente ao RCM", "1,45–1,50", "1,45–1,50", "ok"),
        ("Ordem dentro do nível é a causa provável", "conjectura", "E1: −16% a −36%, abaixo do RCM", "ok"),
        ("Aprender custa pouco em tempo", "+5,4% / +6,2%", "cargas diferentes, não comparável", "na"),
    ]
    S.append(f"""
<section id="fidelidade">
<h2>3. Fidelidade da reprodução</h2>
<p>Antes de responder às considerações, é preciso saber se a base de comparação é a mesma. Ela é. Valores reproduzidos, com o publicado entre parênteses:</p>
{t3}
<p class="note">As diferenças de média ficam dentro do ruído entre sementes (desvio de 0,5 a 9 unidades). As centralidades VBS trocam
só em bp_0 e bp_200, cujas médias diferem em menos de 1 unidade.</p>
{df_table([[a, b, c, badge(k)] for a, b, c, k in claims], ["Afirmação do artigo", "Artigo", "Reprodução", "Veredito"])}
<h3>A significância por instância não se reproduz</h3>
<p>As conclusões agregadas se repetem. Já <b>quais</b> instâncias dão diferença significativa mudam entre a execução do artigo e esta.
O artigo acha o DQN pior que o Random em bp_200 e lshp1009; aqui, só em lshp406. Contra o SBS, o artigo acha o DQN melhor em shl_0
(p<sub>H</sub> = 0,001); aqui, p<sub>H</sub> = 0,098.</p>
{t4h}
<p class="cons"><b>Consideração.</b> Com diferenças médias de 0,1 a 0,6 unidade numa banda inteira, a significância por instância está na
fronteira do ruído entre execuções. O texto não deve apoiar argumento em instâncias específicas da Tabela 4. O que se sustenta é o padrão agregado.</p>
</section>""")

    # ------------------------------------------------------------------ P1
    exc = excess_over_vbs(ra, ["DQN", "Random", "AP", "Fixed:Katz"])
    c1 = hbars([pn(i) for i in DISC],
               [dict(name="DQN", cls="s1", values=[exc["DQN"][i] for i in DISC]),
                dict(name="Random", cls="s2", values=[exc["Random"][i] for i in DISC]),
                dict(name="Adaptive pursuit (E3)", cls="s3", values=[exc["AP"][i] for i in DISC]),
                dict(name="SBS (Katz)", cls="ref", values=[exc["Fixed:Katz"][i] for i in DISC])],
               xlabel="Excesso da banda média sobre o VBS (%)", fmt="{:.2f}", bar=7, title="Excesso sobre o VBS")
    tost_rows = [[r.Instance,
                  f(r["dif. média"]), f(r["margem δ"]), fp(r["p_H"]), sigb(r["p_H TOST"]),
                  "equivalentes" if r["p_H TOST"] < 0.05 else "inconclusivo"] for _, r in tost_a.iterrows()]
    pp_tost_eq = int((tost_pp["p_H TOST"] < 0.05).sum())
    frw = fr.set_index(["construção", "conjunto"])
    gap_rows = [[esc(r["crit"]), r["sbs"], f(100 * r["gap"] / 1, 3)] + [f(r[m], 1) + "%" for m in ["DQN", "Random", "UCB1", "AP"]] for r in gap_a]
    c2 = hbars([r["sbs"] + (" (artigo)" if k == 0 else "") for k, r in enumerate(gap_a)],
               [dict(name="DQN", cls="s1", values=[r["DQN"] for r in gap_a]),
                dict(name="Random", cls="s2", values=[r["Random"] for r in gap_a]),
                dict(name="Adaptive pursuit", cls="s3", values=[r["AP"] for r in gap_a]),
                dict(name="UCB1", cls="s4", values=[r["UCB1"] for r in gap_a])],
               xlabel="GapClosed (%) conforme a centralidade adotada como SBS", fmt="{:.1f}", bar=9, label_w=120,
               title="GapClosed por critério de SBS")
    ci_rows = []
    for m, lab in [("DQN", "DQN"), ("Random", "Random"), ("UCB1", "UCB1"), ("AP", "Adaptive pursuit")]:
        r = gci.loc[m]
        ci_rows.append([lab, f(r["GapClosed (%)"], 1) + "%", f"{f(r['IC95 inf (%)'], 1)}% a {f(r['IC95 sup (%)'], 1)}%",
                        f"{f(r['sem 1 instância: mín (%)'], 1)}% a {f(r['sem 1 instância: máx (%)'], 1)}%",
                        f(r["excesso médio s/ VBS (%)"], 2) + "%"])
    pol_methods = ["DQN", "DQN (E2)", "UCB1", "AP", "Random"]
    c7 = hbars(pol_methods,
               [dict(name="Construção do artigo", cls="ref", values=[pol_a.loc[m, "% gulosas na centralidade VBS"] for m in pol_methods]),
                dict(name="Ordem do pai (E1)", cls="pai", values=[pol_p.loc[m, "% gulosas na centralidade VBS"] for m in pol_methods])],
               xlabel="Decisões gulosas que usam a centralidade VBS da instância (%)", refs=[(100 / 7, "acaso: 14,3%")],
               fmt="{:.1f}", bar=9, title="Escolha da centralidade VBS")
    S.append(f"""
<section id="p1">
<h2>4. Pergunta 1: o DQN agrega valor além da diversificação?</h2>
<h3>4.1 Ranking global e comparações pareadas</h3>
{df_table([[c, k, f(r.chi2_F, 2), f"{r.p:.1e}".replace(".", ","), esc(r.ranks).replace(".", ",").replace("DQN", "<b>DQN</b>").replace("AP ", "<b>AP</b> ")]
           for (c, k), r in frw.iterrows()], ["Construção", "Conjunto", "χ²<sub>F</sub>", "p", "Ranks médios (melhor → pior)"])}
<p>O Friedman rejeita a igualdade, mas a diferença não favorece o DQN: Katz (3,31), Degree (3,46) e Random (3,62) ficam à frente dele (3,92),
como no artigo (3,27 / 3,31 / 3,35 contra 4,08). Com os bandits incluídos, o AP passa a liderar (3,88) e o DQN cai para 6º.</p>

<h3>4.2 Equivalência, e não só ausência de diferença</h3>
<p>O artigo admite que "a ausência de diferenças significativas não é evidência de equivalência". O TOST pareado, com margem δ = max(1 unidade, 1% da banda VBS), responde a isso:</p>
{df_table(tost_rows, ["Instância", "DQN − Random (média)", "δ", "p<sub>H</sub> Wilcoxon", "p<sub>H</sub> TOST", "Conclusão"])}
<p>São 9 de 10 instâncias com equivalência (10 de 10 na ordem do pai). Na ablação, o mesmo TOST dá equivalência entre DQN-PP e Random-PP em
<b>{pp_tost_eq} de 10</b> instâncias. A frase do artigo pode passar de "não significativamente diferente" para "equivalente dentro de 1 unidade ou 1%".</p>

<h3>4.3 Distância ao VBS por instância</h3>
<p>O equivalente à Figura 3 do artigo, com o AP (E3) acrescentado. O DQN fica entre {f(min(exc["DQN"].values()), 1)}% e {f(max(exc["DQN"].values()), 1)}% acima do VBS
(artigo: 0,1% a 2,5%), faixa parecida com a do Random ({f(min(exc["Random"].values()), 1)}% a {f(max(exc["Random"].values()), 1)}%), e o Random fica mais perto do VBS
que o DQN em {sum(exc["Random"][i] < exc["DQN"][i] for i in DISC)} de 10 instâncias (6 de 10 no artigo). Em excesso médio, o AP ({f(exc_a["AP"], 2)}%) é o único seletor
abaixo da melhor centralidade fixa (Degree, {f(exc_a["Fixed:Degree"], 2)}%). DQN ({f(exc_a["DQN"], 2)}%) fica atrás até do Random ({f(exc_a["Random"], 2)}%) e do Katz ({f(exc_a["Fixed:Katz"], 2)}%).</p>
{c1}

<h3>4.4 O GapClosed é frágil, e o artigo já desconfiava disso</h3>
<p>O artigo nota que o SBS é escolhido por rank médio enquanto o gap é medido na banda normalizada. Os dados mostram que essa escolha muda o resultado.
Pelo rank, o SBS é Katz. Pela banda normalizada média, a escala em que o próprio GapClosed é calculado, o SBS é <b>Eigenvector</b>. Pelo excesso médio sobre o VBS, é <b>Degree</b>.</p>
{df_table(gap_rows, ["Critério do SBS", "SBS", "Gap SBS−VBS (×100)", "DQN", "Random", "UCB1", "AP"])}
{c2}
<p>Com Eigenvector como SBS, o gap encolhe um terço e o DQN passa de +8% para <b>−37%</b>: fica pior que o SBS. O valor do artigo (2,2%) e o desta reprodução (8,1%)
dependem, portanto, de uma escolha de definição. O AP fica entre 62% e 76% nos três critérios, e é o único resultado de GapClosed que não depende dela.</p>
{df_table(ci_rows, ["Seletor", "GapClosed (SBS Katz)", "IC 95% (bootstrap das sementes)", "Sem 1 instância (mín–máx)", "Excesso médio sobre o VBS"])}
<p class="cons"><b>Consideração.</b> O artigo contrasta DQN (2,2%) com Random (≈ −19%). Com IC de cerca de ±20 p.p., leave-one-out de −42% a +31% para o Random
(shl_0 concentra ~69% do gap) e sinal dependente do SBS, esse contraste não se sustenta como número. A leitura qualitativa, de que nenhum dos dois captura
o gap, se sustenta. Recomenda-se reportar o <b>excesso médio sobre o VBS</b> como métrica principal (estável e sem denominador pequeno), deixando o
GapClosed como secundário, com IC e com o SBS definido na mesma escala.</p>

<h3>4.5 O que a política aprende</h3>
{c7}
{df_table([[m, f(pol_a.loc[m, "fração da ação mais usada"], 1) + "%", f(pol_a.loc[m, "nº médio de ações distintas"], 2)] for m in pol_methods],
          ["Seletor (construção do artigo, fase gulosa)", "Fração da ação mais usada", "Nº médio de ações distintas"])}
<p>O DQN converge para uma ação (87% das decisões gulosas), mas ela é a melhor centralidade em 14,8% dos casos, o mesmo que um sorteio (14,3%).
A seção 9 mostra por quê: a ação para a qual ele converge é, em boa parte, a sorteada na 1ª decisão.</p>
<p class="verdict">{badge("ok", "P1 confirmada e reforçada")} O DQN não agrega valor sobre a diversificação aleatória. Ele é equivalente ao Random,
fica atrás da melhor fixa e escolhe a melhor ação no nível do acaso. O E3 qualifica a conclusão: a seleção <i>tem</i> valor (o AP captura de 62% a 76% do gap).
O que falha é o DQN nesta formulação.</p>
</section>""")

    # ------------------------------------------------------------------ P2
    c6 = hbars([pn(i) for i in DISC],
               [dict(name="DQN", cls="s1", values=[ppc[i][0] for i in DISC]),
                dict(name="Random", cls="s2", values=[ppc[i][1] for i in DISC])],
               xlabel="Variação da banda média com o início pseudo-periférico (%) — negativo = melhora", fmt="{:+.2f}",
               bar=8, title="Efeito do início PP",
               extra_cols=[("Artigo: DQN", [f(PAPER_PP[i][0]) + "%" for i in DISC]), ("Artigo: Random", [f(PAPER_PP[i][1]) + "%" for i in DISC])])
    corr_rows = [[pn(i), f(corr[i]["base"]), f(corr[i]["pp"]), f(corr[i]["sd_pp"], 1)] for i in DISC]
    S.append(f"""
<section id="p2">
<h2>5. Pergunta 2: de onde vêm os ganhos?</h2>
<h3>5.1 Ablação 2×2: seletor × vértice inicial</h3>
{c6}
<ul>
<li><b>Malhas:</b> o início PP reduz a banda em 2,2% a 4,2% sob os dois seletores (artigo: 2,5% a 4,4%). As barras de DQN e Random são quase iguais.</li>
<li><b>Outras famílias:</b> o início PP aumenta a banda em 3,1% a 8,3% (artigo: 5,3% a 10,0%). A direção se mantém; a magnitude é menor.</li>
<li><b>Fator residual frente ao RCM</b> nas quatro maiores malhas: 1,45 a 1,50 com DQN-PP, igual ao artigo.</li>
</ul>
<h3>5.2 A variância alta de bp_0 e bp_200 com PP tem causa identificada</h3>
<p>Nesta reprodução, bp_0 com PP tem desvio de 23,6 (artigo: 3,0) e média 32 unidades menor. A suspeita era o conjunto de vértices pseudo-periféricos
(<code>get_peripheral_pool</code>), sorteado a partir de 16 vértices aleatórios <b>a cada execução</b>. Como esse sorteio usa a semente da execução, DQN-PP e
Random-PP com a mesma semente partem do mesmo conjunto. Se o conjunto domina o resultado, os dois devem andar juntos semente a semente. É o que acontece:</p>
{df_table(corr_rows, ["Instância", "Correlação DQN × Random (início por centralidade)", "Correlação DQN-PP × Random-PP", "Desvio do DQN-PP"])}
<p>Em bp_0 e bp_200, a correlação entre sementes sobe de cerca de zero para <b>0,96</b> com o início PP: a semente, via conjunto PP, explica ~92% da variância.
A hipótese deixa de ser conjectura. Isso não muda a direção do efeito, mas explica a divergência numérica com o artigo e indica que o código do artigo
provavelmente fixava o vértice PP por instância.</p>
<p class="cons"><b>Consideração sobre o pareamento.</b> Fora do início PP, a correlação entre DQN e Random com a mesma semente fica entre −0,35 e +0,46.
As sementes compartilhadas não induzem trajetórias parecidas (os seletores consomem o gerador de forma diferente), então o teste pareado ganha pouco poder
com o pareamento. O teste continua válido, mas "mesmas sementes" não significa "mesmas construções".</p>
<p class="verdict">{badge("ok", "P2 confirmada")} Os ganhos nas malhas vêm do início PP, que o seletor nem cria nem amplifica. O fator de ~1,5 frente ao RCM permanece,
o que leva à hipótese testada em E1.</p>
</section>""")

    # ------------------------------------------------------------------ E1
    c4 = hbars([pn(i) for i in DISC],
               [dict(name="Construção do artigo", cls="ref", values=[100 * (e1.loc[pn(i), "DQN/RCM (artigo)"] - 1) for i in DISC]),
                dict(name="Ordem do pai (E1)", cls="pai", values=[100 * (e1.loc[pn(i), "DQN/RCM (pai)"] - 1) for i in DISC])],
               xlabel="Banda média do DQN em relação ao RCM (%) — negativo = melhor que o RCM", fmt="{:+.1f}", bar=9,
               title="DQN em relação ao RCM", extra_cols=[("RCM", [str(int(inst.loc[i, "RCM Bandwidth"])) for i in DISC]),
                                                          ("DQN artigo", [f(e1.loc[pn(i), "DQN (artigo)"]) for i in DISC]),
                                                          ("DQN pai", [f(e1.loc[pn(i), "DQN (pai)"]) for i in DISC])])
    b = dp["budget"]
    c5 = hbars([pn(i) for i in DISC],
               [dict(name="≤ RCM após 1 decisão (15 construções)", cls="o1", values=[b[("DQN", i)]["le_d1"] for i in DISC]),
                dict(name="≤ RCM após 10 decisões (150 construções)", cls="o2", values=[b[("DQN", i)]["le_d10"] for i in DISC]),
                dict(name="< RCM ao fim (5.400 construções)", cls="o3", values=[b[("DQN", i)]["lt_ever"] for i in DISC])],
               xlabel="Sementes do DQN com ordem do pai (%)", fmt="{:.0f}", bar=7, domain=(0, 100),
               title="Custo para alcançar o RCM",
               extra_cols=[("Mediana de decisões até < RCM", [f(b[("DQN", i)]["lt_med"], 0) for i in DISC]),
                           ("Random: ≤ RCM após 1 decisão", [f(b[("Random", i)]["le_d1"], 0) + "%" for i in DISC])])
    disp_rows = [[pn(i), f(e1.loc[pn(i), "dispersão das fixas (artigo, %)"], 1) + "%", f(e1.loc[pn(i), "dispersão das fixas (pai, %)"], 1) + "%",
                  f(e1.loc[pn(i), "variação do DQN (%)"], 1) + "%"] for i in DISC]
    t5p = pd.read_csv(os.path.join(R_PAI, "tables", "table5_ablation.csv")).set_index("Instance")
    pp_rows = [[pn(i), t5p.loc[pn(i), "DQN"], t5p.loc[pn(i), "DQN-PP"], t5p.loc[pn(i), "Random-PP"], t5p.loc[pn(i), "W/T/L"],
                f(100 * corr_p[i]["ident_pp"], 0) + "%"] for i in DISC]
    nd_rows = [[r.Instance, r.B0, r.RCM, r.iloc[3], r.iloc[4]] for _, r in nd.iterrows()]
    S.append(f"""
<section id="e1">
<h2>6. Extensão E1: ordem do pai dentro dos níveis</h2>
<p>Na construção do artigo, cada nível inteiro é ordenado por centralidade e embaralhado (LCR), o que separa vizinhos. Na ordem do pai, os filhos de cada vértice
são rotulados logo depois do pai, como no Cuthill–McKee, e a centralidade só ordena os filhos de um mesmo pai. Todo o protocolo (principal, ablação, E2 e E3) foi rodado de novo.</p>
{c4}
<p>A hipótese do artigo se confirma sem ambiguidade. A banda do DQN cai de 16% a 36%, e o método passa a ficar <b>abaixo do RCM, na média, nas 10 instâncias
discriminantes</b> (razão de 0,85 a 0,99), sem nenhuma semente acima do RCM. Nas famílias BP e SHL, a vantagem é grande (até −12% em bp_200).</p>

<h3>6.1 A ressalva do orçamento assimétrico perde força</h3>
<p>O relatório anterior ressalvava que o método usa 5.400 construções contra uma única ordenação do RCM. Os dados de cada decisão permitem medir o custo real:</p>
{c5}
<p>Com uma única decisão (15 construções), o DQN com ordem do pai já <b>iguala ou supera</b> o RCM em 67% a 83% das sementes nas malhas e em 100% em bcsstk01 e bp_200.
Em 10 decisões, isso vale para pelo menos 90% das sementes em todas as instâncias. O Random e o Degree fixo mostram o mesmo padrão, então isso é mérito da construção.
<b>Superar estritamente</b> o RCM é outra história: nas quatro maiores malhas, acontece em só 30% a 60% das sementes e tarde (mediana de 72 a 235 decisões).
A afirmação defensável é: <i>a construção com a ordem do pai alcança o RCM com custo pequeno e o supera nas famílias BP, SHL e bcsstk; nas malhas grandes, o multi-start
rende no máximo 1 unidade a menos que o RCM</i>.</p>

<h3>6.2 Com a ordem do pai, a escolha da centralidade quase não importa</h3>
{df_table(disp_rows, ["Instância", "Dispersão das 7 fixas (artigo)", "Dispersão das 7 fixas (pai)", "Variação do DQN"])}
<p>A diferença entre a melhor e a pior centralidade fixa cai de 6,5–8,2% para 0,4–1,7% nas malhas. Só bp_0 aumenta (0,8% → 4,5%). Nesse regime, todos os seletores
ficam equivalentes ao Random (nenhuma comparação significativa, nem do AP), e o GapClosed fica mal condicionado: o gap SBS−VBS é 13 vezes menor e todos os seletores dão
de −126% a −177%. O excesso sobre o VBS (0,23% a 0,35%) é a métrica que ainda faz sentido.</p>

<h3>6.3 Ablação PP com a ordem do pai</h3>
{df_table(pp_rows, ["Instância", "DQN", "DQN-PP", "Random-PP", "W/T/L (DQN-PP × Random-PP)", "Sementes com resultado idêntico"])}
<p>O padrão da ablação é estável entre as construções: o PP ajuda pouco nas malhas e piora bcsstk01 (+11,5%), bp (+5% a +6%) e shl_0 (+3,2%). O dado mais forte é outro:
em bcsstk01, lshp265, lshp406, lshp1009 e shl_0, DQN-PP e Random-PP dão <b>exatamente o mesmo resultado em 100% das sementes</b>, inclusive onde há variância entre
sementes (desvio de 0,9 em bcsstk01 e de 2,9 em shl_0). Com o início fixo num vértice periférico e a ordem do pai, a centralidade não muda nenhuma construção. Isso confirma
a suspeita do artigo de que o PP "pode deixar as ações mais parecidas", aqui ao extremo.</p>

<h3>6.4 Instâncias não discriminantes</h3>
{df_table(nd_rows, ["Instância", "B0", "RCM", "Menor banda de uma construção (artigo)", "Menor banda de uma construção (pai)"])}
<p>Em bcsstk04 e bcsstk06, a ordenação original já vence o RCM e todas as construções. <b>bcsstk05</b> é um contraexemplo: o RCM chega a 24, e nenhuma das ~4,5 milhões de
construções passa de 28, nem com a ordem do pai. O artigo deveria registrar isso. A ablação PP não incluiu bcsstk05, e rodá-la é um teste barato.</p>
<p class="verdict">{badge("ok", "E1 confirmada: maior efeito de todo o estudo")} A ordem dentro dos níveis explicava o fator de 1,5. O ganho é uma ordem de grandeza maior que qualquer mudança
no seletor. Em troca, a seleção quase perde o espaço para agregar valor nestas instâncias.</p>
</section>""")

    # ------------------------------------------------------------------ E2
    def comp_summary(lab, a, b):
        rr = comps[(lab, a, b)]
        sig = [f"{pn(r['inst'])} ({r['wtl']}, p<sub>H</sub> = {fp(r['pH'])})" for r in rr if r["pH"] < 0.05]
        return ("; ".join(sig) if sig else "nenhuma"), min(r["pH"] for r in rr)
    e2rows = []
    for lab, nm in (("art", "artigo"), ("pai", "pai (E1)")):
        for a, b, n in [("DQN@half_unit_tie", "DQN", "DQN"), ("UCB1@half_unit_tie", "UCB1", "UCB1"), ("AP@half_unit_tie", "AP", "AP")]:
            s, mn = comp_summary(lab, a, b)
            e2rows.append([nm, f"{n} (E2) × {n}", s, f(mn, 3)])
    tie_rows = []
    for i in DISC:
        ii = i
        tie_rows.append([pn(i), f(rew_a.loc[pn(ii), "% decisões empate"], 1) + "%", f(rew_a.loc[pn(ii), "% da recompensa positiva vinda de empates"], 1) + "%",
                         f(rew_p.loc[pn(ii), "% decisões empate"], 1) + "%", f(rew_p.loc[pn(ii), "% da recompensa positiva vinda de empates"], 1) + "%"])
    S.append(f"""
<section id="e2">
<h2>7. Extensão E2: recompensa reescalada (empate = 0,5/B0)</h2>
<p>O artigo aponta a escala da recompensa como a <b>principal</b> ameaça à validade: como o empate vale 0,01 e a melhoria vale (B*−B)/B0, um empate rende mais que qualquer
melhoria menor que 0,01·B0 (8,2 unidades nas BP, 18,6 em lshp1882). O E2 troca o empate por 0,5/B0, abaixo de qualquer melhoria estrita (≥ 1/B0).</p>
{df_table(e2rows, ["Construção", "Comparação (Holm entre as 10 instâncias)", "Instâncias com diferença significativa", "Menor p<sub>H</sub>"])}
<p><b>Nenhum seletor muda</b>, em nenhuma das duas construções. Isso não prova que a escala é irrelevante; prova que ela não era o que limitava estes seletores.
O motivo aparece na composição da recompensa do DQN:</p>
{df_table(tie_rows, ["Instância", "Decisões em empate (artigo)", "Recompensa positiva de empates (artigo)", "Decisões em empate (pai)", "Recompensa positiva de empates (pai)"])}
<p>Na construção do artigo, os empates são só 0,1% a 3,2% das decisões: depois das primeiras decisões, 95% a 98% delas devolvem banda <b>pior</b> que o incumbente.
Mudar o valor do empate mexe num termo que quase nunca dispara. Com a ordem do pai, as malhas chegam rápido a um platô (RCM ± 1) e os empates passam a 47–72% das decisões.
A ameaça do artigo passa a valer, mas as centralidades quase não diferem nesse regime (seção 6.2), então não há o que aprender, qualquer que seja a recompensa.</p>
<p class="verdict">{badge("no", "E2: o diagnóstico do artigo não se sustenta")} A escala do empate é uma ameaça real no papel e secundária na prática. A ameaça dominante é a
normalização por B0 com o incumbente inicial igual a B0 (seção 9.1).</p>
</section>""")

    # ------------------------------------------------------------------ E3
    def crow(lab, a, b, nm):
        s, mn = comp_summary(lab, a, b)
        rr = comps[(lab, a, b)]
        worse = [pn(r["inst"]) for r in rr if r["pH"] < 0.05 and r["diff"] > 0]
        return [nm, s if not worse else s + " (pior)", f(mn, 3)]
    e3rows = [crow("art", "AP", "Random", "AP × Random"), crow("art", "AP", "DQN", "AP × DQN"), crow("art", "UCB1", "Random", "UCB1 × Random"),
              crow("pai", "AP", "Random", "AP × Random (pai)"), crow("pai", "AP", "DQN", "AP × DQN (pai)")]
    vbs_worse = ", ".join(f"{r.Instance} (p<sub>H</sub> = {fp(r.p_H)})" for _, r in ap_vbs.iterrows() if r.p_H < 0.05)
    ca, cp = da["conc"], dp["conc"]
    conc_rows = [[m, f(ca[m]["entropy"], 3), f(ca[m]["top"], 1) + "%", f(ca[m]["top2"], 1) + "%", f(cp[m]["entropy"], 3)] for m in ["DQN", "UCB1", "AP", "Random"]]
    S.append(f"""
<section id="e3">
<h2>8. Extensão E3: bandits (UCB1 e adaptive pursuit)</h2>
<p>O artigo nota que, como as ações não alteram o grafo, a formulação é "próxima de um contextual bandit", e indica UCB1 e adaptive pursuit como comparadores naturais.
Os dois usam a mesma divisão 300 + 60 do DQN e a mesma recompensa de entrada.</p>
{df_table(e3rows, ["Comparação (Holm entre as 10 instâncias)", "Instâncias com diferença significativa", "Menor p<sub>H</sub>"])}
<ul>
<li><b>O adaptive pursuit</b> é o único seletor com ganho robusto. Supera DQN e Random em bcsstk01 e shl_0, nunca é significativamente pior que eles, tem o melhor rank de
Friedman (3,88, à frente de Katz com 4,23), fica a 0,72% do VBS em média e fecha de 62% a 76% do gap nos três critérios de SBS. Perde para o VBS só em {vbs_worse},
onde Degree é muito superior às demais.</li>
<li><b>O UCB1</b> não difere do Random em nenhuma instância (GapClosed de 19%, IC −1% a 36%).</li>
<li><b>Com a ordem do pai</b>, nenhum seletor difere do Random, porque as centralidades quase não diferem entre si. O AP continua o melhor seletor adaptativo (rank 4,65).</li>
</ul>

<h3>8.1 Por que o UCB1 falhou: ele nunca saiu da exploração</h3>
{df_table(conc_rows, ["Seletor", "Entropia normalizada das ações no treino (artigo)", "Ação mais usada no treino", "Ação mais usada (decisões 151–300)", "Entropia (pai)"])}
<p>O UCB1 tem entropia <b>máxima (1,000)</b>, mais uniforme até que a do Random (0,995), e sua ação mais usada fica em ~15% (1/7 = 14,3%) mesmo na 2ª metade do treino: ele fez um rodízio exato entre as sete ações.
A causa está em <code>bandits.py</code>. A recompensa é normalizada online para [0, 1] pelo mínimo e máximo já vistos (<code>RunningMinMax</code>). O máximo é fixado pelo pico da 1ª
decisão (≈ 0,9 nas malhas), e todas as recompensas seguintes ficam espremidas perto de zero, com diferenças da ordem de 0,01. O bônus de exploração c·√(2 ln n / n<sub>a</sub>)
com c = 1 vale ~0,6. O termo de exploração é 50 vezes maior que o de aproveitamento, e o UCB1 vira um Random que, no fim, escolhe a ação de maior média.</p>
<p>O AP é imune a isso. Ele escolhe por <b>argmax</b> da estimativa, que não depende da escala, e com α = 0,8 a estimativa segue as recompensas recentes. Além disso, a
<code>RunningMinMax</code> devolve 0,5 na 1ª observação, então o pico da 1ª decisão não infla a ação sorteada. O AP aproveita o termo de penalidade, −0,05·(B<sub>t</sub>−B*)/B0,
que é na prática uma medida densa da qualidade de cada centralidade.</p>
<p class="cons"><b>Consideração metodológica.</b> "Mesma recompensa, aprendiz diferente" não é exato: os bandits recebem a recompensa transformada por <code>RunningMinMax</code>, e o DQN a
recebe crua. Parte da vantagem do AP pode vir dessa transformação, e não do mecanismo de pursuit. A ablação que separa os dois efeitos é rodar o DQN com a mesma normalização
(ou o AP com a recompensa crua). O resultado também é conservador para o UCB1: com c ≈ 0,01–0,05 ou normalização por posto, ele provavelmente se aproximaria do AP.</p>
<p class="verdict">{badge("new", "E3: a seleção tem valor quando o seletor combina com o problema")} Um bandit simples e invariante à escala captura de 62% a 76% do gap que o DQN não captura.
O resultado negativo do artigo é sobre o DQN nesta formulação, não sobre a seleção adaptativa.</p>
</section>""")

    # ------------------------------------------------------------------ mecanismo
    st = da["state"]
    fd = first_a[first_a["método"] == "DQN"].set_index("Instance")
    fdp = first_p[first_p["método"] == "DQN"].set_index("Instance")
    mech_rows = [[pn(i), f(st[i]["r1"], 3), f(st[i]["rsd"], 4), f(st[i]["r1"] / st[i]["rsd"], 0) + "×",
                  f(fd.loc[pn(i), "% recompensa positiva da 1ª decisão"], 1) + "%",
                  f(fd.loc[pn(i), "% sementes: ação gulosa dominante = ação da 1ª decisão"], 1) + "%"] for i in DISC]
    state_rows = [[pn(i), f(st[i]["sd_Bt"], 4), f(st[i]["sd_Bs"], 4), f(st[i]["rng_Bs"], 4)] for i in DISC]
    x = list(range(1, 361))
    lines_series = lambda d: [dict(name="DQN", cls="s1", values=d["curves"]["DQN"]), dict(name="Random", cls="s2", values=d["curves"]["Random"]),
                              dict(name="Adaptive pursuit", cls="s3", values=d["curves"]["AP"]), dict(name="Degree (fixa)", cls="ref", values=d["curves"]["Fixed:Degree"])]
    ls_a = lines_series(da)
    c3 = (legend(ls_a) + '<div class="sm">' +
          '<figure><figcaption>Construção do artigo</figcaption>' + log_lines(x, ls_a, title="Curvas: construção do artigo", ylabel="excesso sobre o VBS (%)") + "</figure>"
          '<figure><figcaption>Ordem do pai (E1)</figcaption>' + log_lines(x, lines_series(dp), title="Curvas: ordem do pai", ylabel="excesso sobre o VBS (%)") + "</figure></div>")
    marks = [1, 10, 60, 300, 360]
    curve_tbl = table_view([f"decisão {k}" for k in marks],
                           [dict(name=f"{s['name']} (artigo)", cls=s["cls"], values=[s["values"][k - 1] for k in marks]) for s in ls_a] +
                           [dict(name=f"{s['name']} (pai)", cls=s["cls"], values=[s["values"][k - 1] for k in marks]) for s in lines_series(dp)],
                           "{:.2f}", "%")
    conv_rows = [[m, f(conv_a.loc[m, "última melhoria (mediana)"], 0), f(conv_a.loc[m, "% do ganho até a decisão 60"], 0) + "%",
                  f(conv_a.loc[m, "% execuções com melhoria após 300"], 1) + "%", f(conv_p.loc[m, "última melhoria (mediana)"], 0)]
                 for m in ["DQN", "Random", "AP", "UCB1", "Fixed:Katz (SBS)"]]
    S.append(f"""
<section id="mecanismo">
<h2>9. Por que o DQN falha: o mecanismo nos dados</h2>
<h3>9.1 Uma única transição domina o sinal de aprendizado</h3>
<p>A melhoria é normalizada por B0, a banda da ordenação do arquivo, e o incumbente começa em B0. Na 1ª decisão, a construção leva a banda de B0 (1.858 em lshp1882) para ~75,
e a recompensa dessa transição é ≈ 0,95. Todas as seguintes são minúsculas:</p>
{df_table(mech_rows, ["Instância", "Recompensa da 1ª decisão", "Desvio das demais recompensas", "Razão", "Recompensa positiva vinda da 1ª decisão", "Sementes presas à ação da 1ª decisão"])}
<p>Nas malhas, a 1ª recompensa é de 450 a 900 vezes o desvio de todas as outras, e responde por 90% a 97% da recompensa positiva que entra no replay. Como ε = 1 nesse momento,
a ação dessa decisão é <b>sorteada</b>. A política gulosa final fica presa a ela em 27% a 47% das sementes nas malhas, contra 14,3% ao acaso. Nas famílias BP e SHL, as
construções oscilam dezenas de unidades e o efeito some. Com o E2, a fração vinda da 1ª decisão <b>sobe</b> (97–99% nas malhas), porque o empate fica menor e a 1ª melhoria não muda.</p>

<h3>9.2 O estado não carrega informação: o DQN vira um bandit sem contexto</h3>
<p>O estado tem 12 features. Depois da 1ª decisão, as que descrevem a busca quase não variam:</p>
{df_table(state_rows, ["Instância", "Desvio de B<sub>t</sub>/B0 na execução", "Desvio de B*/B0", "Amplitude de B*/B0 (decisões 2–300)"])}
<p>Nas malhas, B*/B0 tem desvio de {f(min(st[i]["sd_Bs"] for i in MESHES), 4)} a {f(max(st[i]["sd_Bs"] for i in MESHES), 4)} e amplitude de no máximo {f(max(st[i]["rng_Bs"] for i in MESHES), 3)} ao longo de toda a execução, e B<sub>t</sub>/B0 tem desvio de {f(min(st[i]["sd_Bt"] for i in MESHES), 3)} a {f(max(st[i]["sd_Bt"] for i in MESHES), 3)}. Com a ordem do pai é ainda menos: a amplitude de B*/B0 nas malhas fica entre {f(min(dp["state"][i]["rng_Bs"] for i in MESHES), 4)} e {f(max(dp["state"][i]["rng_Bs"] for i in MESHES), 4)}. Já t/T varia de 0 a 1 (desvio 0,29), e τ/T ~0,2.
Na prática, a rede recebe o relógio, o contador de estagnação e as taxas ρ, que quase sempre são zero. A função Q que ela aprende é uma função do tempo, sem contexto.
Isso confirma, com números, a observação do artigo de que a formulação é "próxima de um contextual bandit": é um bandit não estacionário, e um bandit adequado (AP) resolve melhor.</p>

<h3>9.3 Convergência: o orçamento excede o necessário</h3>
{c3}
{curve_tbl}
{df_table(conv_rows, ["Seletor", "Última melhoria, mediana (artigo)", "% do ganho até a decisão 60 (artigo)", "Execuções que melhoram na fase gulosa", "Última melhoria, mediana (pai)"])}
<p>Com a construção do artigo, cerca de 80% do ganho sai nas primeiras 60 decisões (1/6 do orçamento). Com a ordem do pai, metade das execuções não melhora mais depois da
decisão ~30. As curvas de DQN e Random ficam sobrepostas o tempo todo; o AP se separa delas depois de ~50 decisões, quando a pursuit concentra a probabilidade, e termina
abaixo do Degree fixo (0,72% contra 0,94%).</p>
</section>""")

    # ------------------------------------------------------------------ considerações do artigo
    thr = [
        ("Escala da recompensa: empate vale mais que melhorias &lt; 0,01·B0 (\"a mais importante\")",
         "E2 sem efeito; empates em 0,1–3,2% das decisões; a 1ª transição concentra 90–97% da recompensa positiva nas malhas.",
         "Real, mas secundária. A ameaça dominante é a normalização por B0 com o incumbente inicial em B0.", "part"),
        ("O VBS é estático",
         "Nenhum seletor supera o VBS; o AP fica a 0,72% dele. Nenhum GapClosed passa de 100%.",
         "Adequado aqui. Um oráculo dinâmico (melhor ação por decisão) exigiria contrafactuais e não foi calculado.", ("ok", "Não afeta aqui")),
        ("SBS escolhido por rank, gap medido em banda normalizada",
         "SBS por banda normalizada = Eigenvector; GapClosed do DQN vai a −37%; Random a −40%; AP 62%.",
         "A ameaça se materializa: o sinal do resultado do DQN depende do critério.", "warn"),
        ("Normalização por B0 faz shl_0 dominar o gap",
         "shl_0 concentra ~69% do gap; tirar uma instância leva o Random de −42% a +31%.",
         "Confirmada. Use o excesso médio sobre o VBS como métrica principal.", "ok"),
        ("Ausência de diferença não é equivalência",
         f"TOST: 9/10 (artigo), 10/10 (pai); DQN-PP × Random-PP: {pp_tost_eq}/10.",
         "Respondida: há equivalência prática.", ("ok", "Respondida")),
        ("Formulação próxima de um contextual bandit; UCB1 e AP não testados",
         "AP: melhor seletor (62–76% do gap). Estado quase constante após a 1ª decisão. UCB1 degenerado por escala.",
         "Confirmada e ampliada.", "ok"),
        ("O início PP pode deixar as ações mais parecidas",
         "Com PP + pai, DQN-PP = Random-PP em 100% das sementes em 5/10 instâncias.",
         "Confirmada, ao extremo, na construção corrigida.", "ok"),
        ("Treino em uma instância, 237 atualizações",
         "DQN converge (87% numa ação), mas para a ação errada; 80% do ganho até a decisão 60.",
         "Mais atualizações não resolveriam: o problema é o sinal, não a quantidade de treino. Treino entre instâncias não foi testado.", "part"),
        ("13 instâncias de 4 famílias",
         "Com E1, a dispersão entre centralidades cai a 0,4–1,7% nas malhas.",
         "Continua valendo, e pesa mais: o potencial da seleção precisa ser medido em instâncias mais heterogêneas.", "part"),
        ("Aprender custa ~5,4% a 6,2% de tempo",
         "DQN e Random rodaram em etapas e cargas diferentes.",
         "Não verificável nesta reprodução.", "na"),
    ]
    S.append(f"""
<section id="consideracoes">
<h2>10. Ameaças à validade do artigo, uma a uma</h2>
{df_table([[a, b, c, badge(*k) if isinstance(k, tuple) else badge(k)] for a, b, c, k in thr], ["Consideração do artigo (Seç. 4.4)", "Evidência", "Resposta", "Situação"])}
</section>""")

    # ------------------------------------------------------------------ melhorias
    S.append(f"""
<section id="melhorias">
<h2>11. Melhorias e considerações propostas</h2>
<h3>11.1 No texto do artigo</h3>
<ol>
<li><b>Trocar "não significativamente diferente" por "equivalente (TOST, δ = 1 unidade ou 1%)"</b> no DQN × Random e no DQN-PP × Random-PP. Isso responde à ameaça que o próprio artigo levanta.</li>
<li><b>Rebaixar o GapClosed a métrica secundária.</b> Reportar o excesso médio sobre o VBS como principal; se o GapClosed ficar, mostrar o IC, o leave-one-out e o SBS definido na mesma escala
(com Eigenvector, o DQN fica em −37%). Não contrastar DQN (2,2%) com Random (−19%).</li>
<li><b>Reformular a principal ameaça.</b> Trocar "o empate vale mais que melhorias pequenas" por "a 1ª transição, normalizada por B0 a partir de um incumbente igual a B0, domina o sinal de recompensa".</li>
<li><b>Não apoiar argumentos em instâncias específicas da Tabela 4.</b> O padrão por instância não se repete entre execuções; o Holm entre as 10 instâncias é mais adequado à família de testes examinada.</li>
<li><b>Explicar as instâncias não discriminantes</b> (bcsstk04/06: a ordem original vence o RCM e todas as construções) e registrar bcsstk05 como contraexemplo em que o RCM é melhor.</li>
<li><b>Especificar o vértice PP</b> (fixo por instância ou sorteado por execução). Nesta reprodução, o sorteio explica ~92% da variância de bp_0 e bp_200 com PP.</li>
</ol>
<h3>11.2 Experimentos, em ordem de custo-benefício</h3>
{df_table([
    ["1", "Corrigir a recompensa do DQN: incumbente inicial = uma construção (ou o RCM); melhoria normalizada pelo incumbente corrente, (B*<sub>t−1</sub> − B<sub>t</sub>)/B*<sub>t−1</sub>; ou descartar a 1ª transição do replay / recortar a recompensa", "~1 h (só DQN, duas construções)", "Testa diretamente se o DQN pode aprender (seção 9.1)"],
    ["2", "Ablação da normalização: DQN com <code>RunningMinMax</code> (como os bandits) e AP com a recompensa crua", "~1 h", "Separa o efeito do aprendiz do efeito da transformação da recompensa (seção 8.1)"],
    ["3", "UCB1 com c ∈ {0,01; 0,05; 0,1} ou normalização por posto; sensibilidade do AP a α, β e P<sub>min</sub>", "~1 h", "Hoje o UCB1 é um Random disfarçado; o AP não foi ajustado"],
    ["4", "Ablação PP com a ordem do pai incluindo bcsstk05; vértice PP fixo por instância", "minutos", "Fecha o contraexemplo e remove a variância artificial em bp"],
    ["5", "Orçamento de 60–120 decisões, ou parada por estagnação", "reduz o custo", "80% do ganho sai até a decisão 60; libera orçamento para mais instâncias"],
    ["6", "Base survey (instâncias maiores e heterogêneas) com a ordem do pai", "horas", "Com E1, a seleção quase não importa nas 13 HB; é preciso saber se volta a importar"],
    ["7", "Estado com features que variam: B<sub>t</sub>/B*<sub>t−1</sub>, qualidade relativa recente de cada ação; depois, features do grafo e treino entre instâncias", "dias", "Só faz sentido após 1–3; hoje o estado é quase constante (seção 9.2)"],
    ["8", "Medir o custo do aprendizado com DQN e Random intercalados, na mesma máquina e carga", "~1 h", "Única afirmação do artigo não verificada"],
], ["#", "Experimento", "Custo estimado", "Por quê"])}
<h3>11.3 No código</h3>
<ul>
<li><b>Laço da construção do artigo com grafo desconexo (corrigido).</b> Em <code>init_Solution_Centrality_lcr</code> com <code>parent_order=False</code>, se a fila esvaziasse antes de rotular os <i>n</i> vértices (grafo desconexo), o <code>while l &lt; n</code> não avançava. Agora a busca continua a partir de um vértice não visitado, como no ramo da ordem do pai. A escolha não consome o gerador aleatório, e as rotulações em grafos conexos ficaram idênticas às de antes (verificado por hash em bcsstk01, lshp265, bp_0 e shl_0), então os resultados deste relatório não mudam.</li>
<li><b>Documentar a transformação da recompensa nos bandits</b> (<code>RunningMinMax</code>, 1ª observação = 0,5) e ajustar o comentário "mesma recompensa" de <code>bandits.py</code>.</li>
<li><b>Fixar o conjunto PP por instância</b> (com semente própria), para que a variância medida seja a do método e não a do sorteio dos vértices de partida.</li>
</ul>
</section>""")

    # ------------------------------------------------------------------ ameaças desta análise
    S.append("""
<section id="limites">
<h2>12. Limites desta análise</h2>
<ul>
<li><b>Base pequena:</b> 13 instâncias de 4 famílias, só 10 discriminantes. As conclusões de E1 e E3 valem para essas famílias.</li>
<li><b>Margem do TOST:</b> δ = max(1, 1% do VBS) é uma escolha de relevância prática. Com δ abaixo de 1 unidade, a equivalência não se sustenta nas instâncias pequenas, onde a banda é inteira.</li>
<li><b>Hiperparâmetros fixos</b> dos bandits (UCB1 c = 1; AP α = β = 0,8, P<sub>min</sub> = 0,1/7), sem ajuste. O AP é conservador nesse sentido; o UCB1 está subestimado.</li>
<li><b>Múltiplas tabelas:</b> o Holm controla o erro dentro de cada tabela, não entre elas. Os achados principais (E1, AP, 1ª transição, critério do SBS) têm efeitos grandes e não dependem de p-valores na fronteira.</li>
<li><b>Plataforma:</b> Windows local, 12 núcleos lógicos (o artigo usou VMs Ubuntu do GitHub). As trajetórias mudam entre plataformas mesmo com as mesmas sementes.</li>
<li><b>Paleta dos gráficos:</b> paleta de referência na ordem documentada como validada para pares adjacentes; o validador automático não foi executado (Node.js indisponível).</li>
</ul>
</section>""")

    toc = [("resumo", "Resumo"), ("artigo", "Artigo e protocolo"), ("fidelidade", "Fidelidade"), ("p1", "Pergunta 1"), ("p2", "Pergunta 2"),
           ("e1", "E1: ordem do pai"), ("e2", "E2: recompensa"), ("e3", "E3: bandits"), ("mecanismo", "Mecanismo"), ("consideracoes", "Ameaças"),
           ("melhorias", "Melhorias"), ("limites", "Limites")]
    nav = "".join(f'<a href="#{a}">{esc(b)}</a>' for a, b in toc)
    page = TEMPLATE.replace("{{NAV}}", nav).replace("{{BODY}}", "\n".join(S)).replace("{{DATE}}", date.today().strftime("%d/%m/%Y"))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(page)
    print("gravado:", OUT)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ICITS 2026: respostas às considerações do artigo com E1, E2 e E3</title>
<style>
:root{color-scheme:light;
 --surface:#ffffff;--page:#f9f9f9;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);
 --s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--ref:#a8a8a8;--pai:#008a17;
 --o1:#84b9f3;--o2:#257de0;--o3:#0f4a96;
 --good:#0aac23;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d;--accent:#257de0;--wash:rgba(37,125,224,.06)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;
 --surface:#191919;--page:#0b0b0b;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
 --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--ref:#777777;--pai:#0aac23;
 --o1:#1757ac;--o2:#338ced;--o3:#9dc8f7;--accent:#338ced;--wash:rgba(51,140,237,.10)}}
:root[data-theme="dark"]{color-scheme:dark;
 --surface:#191919;--page:#0b0b0b;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);
 --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--ref:#777777;--pai:#0aac23;
 --o1:#1757ac;--o2:#338ced;--o3:#9dc8f7;--accent:#338ced;--wash:rgba(51,140,237,.10)}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
header{background:var(--surface);border-bottom:1px solid var(--border);padding:28px 0 18px}
.wrap{max-width:1040px;margin:0 auto;padding:0 24px}
h1{font-size:26px;line-height:1.25;margin:0 0 6px}
.sub{color:var(--ink2);margin:0}
nav{position:sticky;top:0;z-index:5;background:var(--surface);border-bottom:1px solid var(--border)}
nav .wrap{display:flex;gap:4px;flex-wrap:wrap;padding-top:6px;padding-bottom:6px;align-items:center}
nav a{color:var(--ink2);text-decoration:none;font-size:13px;padding:4px 8px;border-radius:6px}
nav a:hover{background:var(--wash);color:var(--ink)}
#theme{margin-left:auto;font:inherit;font-size:13px;color:var(--ink2);background:none;border:1px solid var(--border);border-radius:6px;padding:3px 10px;cursor:pointer}
section{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:8px 28px 22px;margin:22px 0}
h2{font-size:21px;margin:18px 0 10px}
h3{font-size:16.5px;margin:22px 0 6px}
p,li{max-width:84ch}
code{font-size:13px;background:var(--wash);padding:1px 5px;border-radius:4px}
.mut{color:var(--ink2);font-size:12.5px}
.note{color:var(--ink2);font-size:13.5px}
.cons{border-left:3px solid var(--accent);background:var(--wash);padding:10px 14px;border-radius:0 8px 8px 0}
.verdict{border:1px solid var(--border);padding:12px 14px;border-radius:8px}
.tw{overflow-x:auto;margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:6px 10px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
th{color:var(--ink2);font-weight:600;font-size:12.5px;border-bottom:1px solid var(--axis)}
table.num td{font-variant-numeric:tabular-nums}
table.kv td:first-child{color:var(--ink2);white-space:nowrap;width:180px}
table.ans td:nth-child(3){white-space:nowrap}
.badge{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;font-weight:600;white-space:nowrap}
.badge i{font-style:normal;display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;color:#fff;font-size:11px}
.b-ok i{background:var(--good)}.b-part i{background:var(--warning);color:#0b0b0b}.b-warn i{background:var(--serious)}
.b-no i{background:var(--critical)}.b-na i{background:var(--ink2)}.b-new i{background:var(--accent)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:12px 0 18px}
.tile{border:1px solid var(--border);border-radius:10px;padding:12px 14px}
.tl{font-size:12.5px;color:var(--ink2)}
.tv2{font-size:26px;font-weight:600;margin:2px 0}
.tn{font-size:12.5px;color:var(--ink2)}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin:14px 0 4px;font-size:13px;color:var(--ink2)}
.lg{display:inline-flex;align-items:center;gap:6px}
.lg i{width:12px;height:12px;border-radius:3px;display:inline-block}
svg.chart{width:100%;height:auto;display:block;overflow:visible}
svg .grid{stroke:var(--grid);stroke-width:1}
svg .base{stroke:var(--axis);stroke-width:1}
svg .ref{stroke:var(--ink2);stroke-width:1}
svg .reft,svg .tick,svg .axt{fill:var(--ink2);font-size:11.5px}
svg .tick{font-variant-numeric:tabular-nums}
svg .cat{fill:var(--ink);font-size:12.5px}
svg .mk{cursor:default}
svg .mk:hover{opacity:.8}
svg .ln{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
svg .xh{stroke:var(--axis);stroke-width:1}
svg .dot{stroke:var(--surface);stroke-width:2}
svg .hit{fill:transparent}
.sm{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.sm figure{margin:0}
.sm figcaption{font-size:13px;font-weight:600;margin:6px 0 2px}
@media (max-width:760px){.sm{grid-template-columns:1fr}section{padding:6px 16px 18px}}
details.tv{margin:6px 0 14px}
details.tv summary{cursor:pointer;color:var(--ink2);font-size:13px}
#tip{position:fixed;pointer-events:none;z-index:10;background:var(--surface);color:var(--ink);border:1px solid var(--border);
 box-shadow:0 4px 16px rgba(0,0,0,.12);border-radius:8px;padding:8px 10px;font-size:12.5px;display:none;min-width:140px}
#tip .h{color:var(--ink2);margin-bottom:4px}
#tip .r{display:flex;align-items:center;gap:8px;white-space:nowrap}
#tip .k{width:12px;height:2px;border-radius:1px;display:inline-block}
#tip b{font-variant-numeric:tabular-nums}
footer{color:var(--ink2);font-size:12.5px;padding:10px 0 40px}
@media print{nav,#theme{display:none}section{break-inside:avoid-page;border:none}}
</style>
</head>
<body>
<header><div class="wrap">
<h1>Respostas às considerações do artigo ICITS 2026, com os resultados de E1, E2 e E3</h1>
<p class="sub"><i>A Matched-Budget Assessment of DQN Centrality Selection for Matrix Bandwidth Minimization</i>: reprodução completa (12.120 execuções),
extensões propostas na conclusão do artigo e análises próprias sobre os dados de cada decisão. Gerado em {{DATE}}.</p>
</div></header>
<nav><div class="wrap">{{NAV}}<button id="theme" type="button">Tema</button></div></nav>
<main class="wrap">
{{BODY}}
</main>
<footer class="wrap">Fonte: <code>icits2026/results</code>, <code>icits2026/results_sbpo_parent</code> e <code>icits2026/analise</code>.
Gerado por <code>icits2026/analise_consideracoes.py</code>. Valores entre parênteses na seção 3 são os publicados no artigo. p<sub>H</sub> em negrito: &lt; 0,05.</footer>
<div id="tip" role="tooltip"></div>
<script>
(function(){
const tip=document.getElementById('tip');
function render(h,rows){tip.replaceChildren();const hd=document.createElement('div');hd.className='h';hd.textContent=h;tip.appendChild(hd);
 rows.forEach(r=>{const d=document.createElement('div');d.className='r';const k=document.createElement('span');k.className='k';k.style.background='var(--'+r[0]+')';
 const b=document.createElement('b');b.textContent=r[1];const l=document.createElement('span');l.textContent=r[2];d.append(k,b,l);tip.appendChild(d);});
 tip.style.display='block';}
function place(e){const w=tip.offsetWidth,h=tip.offsetHeight;let x=e.clientX+14,y=e.clientY+14;
 if(x+w>innerWidth-8)x=e.clientX-w-14;if(y+h>innerHeight-8)y=e.clientY-h-14;tip.style.left=x+'px';tip.style.top=y+'px';}
function hide(){tip.style.display='none';}
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('pointerenter',e=>{const t=JSON.parse(el.dataset.tip);render(t.h,t.rows);place(e);});
 el.addEventListener('pointermove',place);el.addEventListener('pointerleave',hide);});
document.querySelectorAll('svg.lc').forEach(svg=>{
 const m=JSON.parse(document.querySelector('script[data-for="'+svg.id+'"]').textContent);
 const hit=svg.querySelector('.hit'),xh=svg.querySelector('.xh'),dots=svg.querySelectorAll('.dot');
 const sx=v=>m.x0+(Math.log10(v)-m.lx0)/(m.lx1-m.lx0)*(m.x1-m.x0);
 const sy=v=>m.bot-(Math.log10(Math.max(v,m.ymin))-m.ly0)/(m.ly1-m.ly0)*(m.bot-m.top);
 hit.addEventListener('pointermove',e=>{const pt=svg.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;
  const p=pt.matrixTransform(svg.getScreenCTM().inverse());
  let d=Math.round(Math.pow(10,m.lx0+(p.x-m.x0)/(m.x1-m.x0)*(m.lx1-m.lx0)));d=Math.max(1,Math.min(m.n,d));
  const X=sx(d);xh.setAttribute('x1',X);xh.setAttribute('x2',X);xh.setAttribute('visibility','visible');
  const rows=[];m.series.forEach((s,i)=>{const v=s.v[d-1];dots[i].setAttribute('cx',X);dots[i].setAttribute('cy',sy(v));dots[i].setAttribute('visibility','visible');
   rows.push([s.cls,v.toFixed(2).replace('.',',')+'%',s.name]);});
  rows.sort((a,b)=>parseFloat(a[1].replace(',','.'))-parseFloat(b[1].replace(',','.')));
  render(m.title.replace('Curvas: ','')+' — decisão '+d,rows);place(e);});
 hit.addEventListener('pointerleave',()=>{hide();xh.setAttribute('visibility','hidden');dots.forEach(c=>c.setAttribute('visibility','hidden'));});});
const root=document.documentElement,btn=document.getElementById('theme');
btn.addEventListener('click',()=>{const dark=root.dataset.theme?root.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
 root.dataset.theme=dark?'light':'dark';});
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    build()
