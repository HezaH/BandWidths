"""Análises complementares do relatório analítico (analise/RELATORIO_ANALITICO.md).

Complementa o report_icits.py com o que o artigo não calcula: estatística de Friedman das duas
construções, intervalo bootstrap e sensibilidade do GapClosed, teste de equivalência (TOST) entre o DQN e
a seleção aleatória, comportamento das políticas na fase gulosa, convergência do incumbente, composição
da recompensa, comparações pareadas dos bandits (E3) e da recompensa reescalada (E2) e o ganho da
ordem do pai (E1) frente ao RCM.

Uso (a partir de article_code):
    python icits2026/analise_icits.py                       # icits2026/results e icits2026/results_sbpo_parent
    python icits2026/analise_icits.py --results <pasta> --parent <pasta>
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, t as student_t

import report_icits as rep

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "analise")
FIXED = rep.FIXED
DISCRIM = ["bcsstk01", "bp_0", "bp_200", "lshp_265", "lshp_406", "lshp1009", "lshp1270", "lshp1561",
           "lshp1882", "shl_0"]
SELECTORS = ["DQN", "DQN@half_unit_tie", "UCB1", "UCB1@half_unit_tie", "AP", "AP@half_unit_tie", "Random"]
LABEL = {"DQN": "DQN", "DQN@half_unit_tie": "DQN (E2)", "UCB1": "UCB1", "UCB1@half_unit_tie": "UCB1 (E2)",
         "AP": "AP", "AP@half_unit_tie": "AP (E2)", "Random": "Random"}
# paleta de referência (slots 1-3 validados em todos os pares) + tinta neutra para referências
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def matrix(runs, methods, insts):
    """inst x semente x método -> banda (DataFrame com MultiIndex (inst, seed))."""
    sub = runs[runs.Method.isin(methods) & runs.Instance.isin(insts)]
    return sub.pivot_table(index=["Instance", "Seed"], columns="Method", values="Best Bandwidth")


def friedman(runs, methods):
    means = runs[runs.Method.isin(methods)].groupby(["Instance", "Method"])["Best Bandwidth"].mean().unstack()
    stat, p = friedmanchisquare(*[means[m] for m in methods])
    ranks = means[methods].rank(axis=1).mean().sort_values()
    return stat, p, ranks


def gap_closed(means_norm, sbs, method):
    vbs = means_norm[FIXED].min(axis=1).mean()
    sb = means_norm[sbs].mean()
    return (sb - means_norm[method].mean()) / (sb - vbs)


def gap_bootstrap(runs, sbs, methods, n_boot=2000, seed=0):
    """GapClosed com IC 95% por bootstrap pareado das sementes (as mesmas sementes para todos os métodos)."""
    rng = np.random.default_rng(seed)
    insts = sorted(runs.Instance.unique())
    allm = FIXED + methods
    M = matrix(runs, allm, insts)
    b0 = runs.groupby("Instance")["Initial Bandwidth"].first()
    norm = M.div(b0, axis=0, level="Instance")
    cube = np.stack([norm.loc[i][allm].to_numpy() for i in insts])   # inst x seed x método
    n_seed = cube.shape[1]
    point = cube.mean(axis=1)
    idx = {m: k for k, m in enumerate(allm)}
    fixed_idx = [idx[m] for m in FIXED]

    def gc(means, m):
        vbs = means[:, fixed_idx].min(axis=1).mean()
        sb = means[:, idx[sbs]].mean()
        return (sb - means[:, idx[m]].mean()) / (sb - vbs)
    boot = {m: [] for m in methods}
    for _ in range(n_boot):
        s = rng.integers(0, n_seed, n_seed)
        means = cube[:, s, :].mean(axis=1)
        for m in methods:
            boot[m].append(gc(means, m))
    rows = []
    for m in methods:
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        loo = [gc(np.delete(point, k, axis=0), m) for k in range(len(insts))]
        excess = [(point[k, idx[m]] / point[k, fixed_idx].min() - 1) * 100
                  for k, i in enumerate(insts) if i in DISCRIM]
        rows.append({"método": LABEL.get(m, m), "GapClosed (%)": 100 * gc(point, m), "IC95 inf (%)": 100 * lo,
                     "IC95 sup (%)": 100 * hi, "sem 1 instância: mín (%)": 100 * min(loo),
                     "sem 1 instância: máx (%)": 100 * max(loo),
                     "excesso médio s/ VBS (%)": np.mean(excess)})
    return pd.DataFrame(rows)


def tost(d, delta, alpha=0.05):
    """TOST pareado (t): equivalência se a diferença média estiver em (-delta, delta)."""
    d = np.asarray(d, float)
    n, m, s = len(d), d.mean(), d.std(ddof=1)
    if s == 0:
        return 0.0 if abs(m) < delta else 1.0
    se = s / np.sqrt(n)
    p1 = 1 - student_t.cdf((m + delta) / se, n - 1)
    p2 = student_t.cdf((m - delta) / se, n - 1)
    return float(max(p1, p2))


def paired_table(runs, a, b, insts=DISCRIM, with_tost=False):
    rows, ps = [], []
    for i in insts:
        x, y = rep.paired(runs, i, a), rep.paired(runs, i, b)
        x, y = x.align(y, join="inner")
        p = rep.wilcoxon_paper(x, y)
        ps.append(p)
        w, t, l = rep.wtl(x, y)
        row = {"Instance": rep.pname(i), f"{LABEL.get(a, a)}": x.mean(), f"{LABEL.get(b, b)}": y.mean(),
               "dif. média": (x - y).mean(), "W/T/L": f"{w}/{t}/{l}", "p": p}
        if with_tost:
            ref = runs[(runs.Instance == i) & runs.Method.isin(FIXED)].groupby("Method")["Best Bandwidth"].mean().min()
            delta = max(1.0, 0.01 * ref)
            row["margem δ"] = delta
            row["p TOST"] = tost(x - y, delta)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["p_H"] = rep.holm(ps)
    if with_tost:
        df["p_H TOST"] = rep.holm(df["p TOST"].to_numpy())
    return df


def load_dec(results_dir):
    cols = ["Instance", "Method", "Seed", "Decision", "Phase", "Action", "Bandwidth", "Incumbent", "Reward"]
    return pd.read_csv(os.path.join(results_dir, "decisions.csv"), usecols=cols)


def vbs_centrality(runs):
    m = runs[runs.Method.isin(FIXED)].groupby(["Instance", "Method"])["Best Bandwidth"].mean().unstack()
    return m.idxmin(axis=1).str.replace("Fixed:", "", regex=False)


def policy_table(dec, runs):
    """Fase gulosa: fração das decisões na melhor centralidade fixa (VBS) e concentração da política."""
    vbs = vbs_centrality(runs)
    g = dec[(dec.Phase == "greedy") & dec.Method.isin(SELECTORS) & dec.Instance.isin(DISCRIM)].copy()
    g["hit"] = g.Action == g.Instance.map(vbs)
    per_run = g.groupby(["Method", "Instance", "Seed"]).agg(
        hit=("hit", "mean"), top=("Action", lambda a: a.value_counts(normalize=True).iloc[0]),
        n_act=("Action", "nunique"))
    out = per_run.groupby("Method").agg(hit=("hit", "mean"), top=("top", "mean"), n_act=("n_act", "mean"))
    out = out.reindex([m for m in SELECTORS if m in out.index])
    out.index = [LABEL[m] for m in out.index]
    out.columns = ["% gulosas na centralidade VBS", "fração da ação mais usada", "nº médio de ações distintas"]
    out.iloc[:, :2] *= 100
    return out


def convergence_table(dec):
    """Decisão da última melhoria estrita do incumbente e fração do ganho total obtida até a decisão 60."""
    d = dec[dec.Method.isin(["DQN", "Random", "AP", "UCB1", "Fixed:Katz"]) & dec.Instance.isin(DISCRIM)]
    d = d.sort_values(["Method", "Instance", "Seed", "Decision"])
    first_inc = d.groupby(["Method", "Instance", "Seed"])["Incumbent"].transform("first")
    prev = d.groupby(["Method", "Instance", "Seed"])["Incumbent"].shift(1)
    d = d.assign(improved=d.Incumbent < prev.fillna(first_inc + 1))
    last = d[d.improved].groupby(["Method", "Instance", "Seed"])["Decision"].max()
    final = d.groupby(["Method", "Instance", "Seed"])["Incumbent"].last()
    at60 = d[d.Decision == 60].set_index(["Method", "Instance", "Seed"])["Incumbent"]
    first = d[d.Decision == 1].set_index(["Method", "Instance", "Seed"])["Incumbent"]
    gain_frac = ((first - at60) / (first - final).replace(0, np.nan)).fillna(1.0)
    after300 = d[(d.Decision > 300) & d.improved].groupby(["Method", "Instance", "Seed"]).size()
    res = pd.DataFrame({"última melhoria (mediana)": last.groupby("Method").median(),
                        "última melhoria (p90)": last.groupby("Method").quantile(0.9),
                        "% do ganho até a decisão 60": 100 * gain_frac.groupby("Method").mean(),
                        "% execuções com melhoria após 300": 100 * after300.groupby("Method").size()
                        / final.groupby("Method").size()})
    return res.rename(index={"Fixed:Katz": "Fixed:Katz (SBS)"})


def reward_composition(dec, method="DQN"):
    """De onde vem a recompensa positiva do DQN no treino: melhorias estritas vs empates (0,01)."""
    d = dec[(dec.Method == method) & (dec.Phase == "train") & dec.Instance.isin(DISCRIM)].copy()
    d = d.sort_values(["Instance", "Seed", "Decision"])
    d["kind"] = np.where(d.Reward > 0.0100001, "melhoria", np.where(np.isclose(d.Reward, 0.01), "empate",
                         np.where(d.Reward > 0, "melhoria", "piora")))
    g = d.groupby(["Instance", "kind"])["Reward"].agg(["sum", "size"]).unstack(fill_value=0)
    out = pd.DataFrame({
        "% decisões empate": 100 * g[("size", "empate")] / g["size"].sum(axis=1),
        "% decisões melhoria": 100 * g[("size", "melhoria")] / g["size"].sum(axis=1),
        "recompensa total de empates": g[("sum", "empate")],
        "recompensa total de melhorias": g[("sum", "melhoria")],
        "recompensa total de pioras": g[("sum", "piora")]})
    out["% da recompensa positiva vinda de empates"] = 100 * out["recompensa total de empates"] / (
        out["recompensa total de empates"] + out["recompensa total de melhorias"])
    out.index = [rep.pname(i) for i in out.index]
    return out


def first_decision_credit(dec):
    """Peso da 1ª decisão (queda a partir de B0, ação sorteada com ε = 1) na recompensa do DQN e
    aprisionamento da política gulosa nessa ação."""
    rows = []
    for m in ["DQN", "DQN@half_unit_tie"]:
        x = dec[(dec.Method == m) & dec.Instance.isin(DISCRIM)]
        tr = x[x.Phase == "train"]
        first = tr[tr.Decision == 1].set_index(["Instance", "Seed"])
        g = x[x.Phase == "greedy"]
        top = g.groupby(["Instance", "Seed"])["Action"].agg(lambda a: a.value_counts().index[0])
        lock = (top == first["Action"].reindex(top.index))
        for inst in DISCRIM:
            t_i = tr[tr.Instance == inst]
            f_i = first.loc[inst, "Reward"].sum()
            rows.append({"método": LABEL[m], "Instance": rep.pname(inst),
                         "% recompensa positiva da 1ª decisão": 100 * f_i / t_i.Reward[t_i.Reward > 0].sum(),
                         "% |recompensa| da 1ª decisão": 100 * f_i / t_i.Reward.abs().sum(),
                         "% sementes: ação gulosa dominante = ação da 1ª decisão": 100 * lock.loc[inst].mean()})
    return pd.DataFrame(rows)


def e1_vs_rcm(runs_p, runs_a):
    rows = []
    for i in sorted(runs_p.Instance.unique()):
        rcm = runs_p[runs_p.Instance == i]["RCM Bandwidth"].iloc[0]
        b0 = runs_p[runs_p.Instance == i]["Initial Bandwidth"].iloc[0]
        dq = rep.paired(runs_p, i, "DQN")
        allp = runs_p[(runs_p.Instance == i) & ~runs_p.Method.str.endswith("-PP")]["Best Bandwidth"]
        rows.append({"Instance": rep.pname(i), "B0": b0, "RCM": rcm,
                     "DQN artigo": rep.paired(runs_a, i, "DQN").mean(), "DQN pai (E1)": dq.mean(),
                     "melhor E1 (qualquer método)": allp.min(),
                     "% sementes DQN E1 < RCM": 100 * (dq < rcm).mean(),
                     "% sementes DQN E1 = RCM": 100 * (dq == rcm).mean(),
                     "DQN E1 / RCM": dq.mean() / rcm})
    return pd.DataFrame(rows)


def min_seen(dec, inst):
    return dec[dec.Instance == inst]["Bandwidth"].min()


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def fig_construction(runs_a, runs_p, path):
    insts = DISCRIM
    lab = [rep.pname(i) for i in insts]
    rcm = runs_a.groupby("Instance")["RCM Bandwidth"].first()
    series = [("Construção do artigo (DQN)", rep.paired, runs_a, "DQN", BLUE, "o"),
              ("Artigo + início PP (DQN-PP)", rep.paired, runs_a, "DQN-PP", ORANGE, "s"),
              ("Ordem do pai, E1 (DQN)", rep.paired, runs_p, "DQN", AQUA, "D")]
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=160)
    y = np.arange(len(insts))[::-1]
    for k, (name, f, r, m, c, mk) in enumerate(series):
        v = [f(r, i, m).mean() / rcm[i] for i in insts]
        ax.scatter(v, y + (k - 1) * 0.22, s=36, color=c, marker=mk, label=name, zorder=3,
                   edgecolors="white", linewidths=1.0)
    ax.axvline(1.0, color=INK, lw=1.2)
    ax.text(1.0, 0.01, " RCM", color=INK, fontsize=8, va="bottom", transform=ax.get_xaxis_transform())
    ax.set_yticks(y, lab)
    ax.set_xlabel("Banda média / banda do RCM  (menor é melhor; < 1 vence o RCM)", fontsize=8, color=INK)
    style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handletextpad=0.2,
              columnspacing=1.0)
    ax.set_title("A ordem dentro dos níveis, não o seletor, define a qualidade", fontsize=10, loc="left",
                 color=INK, pad=22)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_gap(gap, path):
    g = gap.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=160)
    y = np.arange(len(g)) + 0.6
    ax.set_ylim(0, len(g) + 0.4)
    ax.hlines(y, g["IC95 inf (%)"], g["IC95 sup (%)"], color=BLUE, lw=2, zorder=2)
    ax.scatter(g["GapClosed (%)"], y, s=40, color=BLUE, zorder=3, edgecolors="white", linewidths=1.0)
    for yy, v in zip(y, g["GapClosed (%)"]):
        ax.text(v, yy + 0.22, f"{v:.0f}%", fontsize=7.5, ha="center", color=INK)
    for x, t in [(0, "SBS (Katz)"), (100, "VBS")]:
        ax.axvline(x, color=MUTED, lw=1, ls="--")
        ax.text(x, 0.01, f" {t}", fontsize=7.5, ha="left", va="bottom", color=MUTED,
                transform=ax.get_xaxis_transform())
    ax.set_yticks(y, g["método"])
    ax.set_xlabel("GapClosed (%) com IC 95% bootstrap das sementes", fontsize=8, color=INK)
    style(ax)
    ax.set_title("Só o adaptive pursuit fecha parte relevante do gap SBS–VBS", fontsize=10, loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_hits(pol, path):
    p = pol.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=160)
    y = np.arange(len(p))
    ax.barh(y, p["% gulosas na centralidade VBS"], height=0.55, color=BLUE)
    for yy, v in zip(y, p["% gulosas na centralidade VBS"]):
        ax.text(v + 0.8, yy, f"{v:.0f}%", va="center", fontsize=7.5, color=INK)
    ax.axvline(100 / 7, color=INK, lw=1.2)
    ax.text(100 / 7 + 0.3, 1.0, "acaso (1/7 = 14%)", fontsize=7.5, color=INK, va="bottom",
            transform=ax.get_xaxis_transform())
    ax.set_yticks(y, p.index)
    ax.set_xlabel("% das decisões gulosas na centralidade de melhor média (VBS)", fontsize=8, color=INK)
    style(ax)
    ax.set_title("O DQN escolhe a melhor centralidade tanto quanto o acaso", fontsize=10, loc="left", color=INK,
                 pad=16)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--parent", default=os.path.join(HERE, "results_sbpo_parent"))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    runs_a, _, _, _ = rep.load(args.results)
    runs_p, _, _, _ = rep.load(args.parent)
    out = {}

    # Friedman nas duas construções (conjunto do artigo e conjunto ampliado com os bandits)
    base = ["DQN", "Random"] + FIXED
    ext = base + ["UCB1", "AP"]
    rows = []
    for name, r in [("artigo", runs_a), ("pai (E1)", runs_p)]:
        for setname, ms in [("DQN, Random, 7 fixas", base), ("+ UCB1 e AP", ext)]:
            stat, p, ranks = friedman(r, ms)
            rows.append({"construção": name, "conjunto": setname, "chi2_F": stat, "p": p,
                         "ranks": "; ".join(f"{k.replace('Fixed:', '')} {v:.2f}" for k, v in ranks.items())})
    out["friedman"] = pd.DataFrame(rows)

    sel = ["DQN", "Random", "UCB1", "AP", "DQN@half_unit_tie", "UCB1@half_unit_tie", "AP@half_unit_tie"]
    out["gap_artigo"] = gap_bootstrap(runs_a, "Fixed:Katz", sel)
    out["gap_pai"] = gap_bootstrap(runs_p, "Fixed:Degree", sel)

    out["dqn_vs_random_tost"] = paired_table(runs_a, "DQN", "Random", with_tost=True)
    out["dqn_vs_random_tost_pai"] = paired_table(runs_p, "DQN", "Random", with_tost=True)
    out["ap_vs_random"] = paired_table(runs_a, "AP", "Random")
    out["ap_vs_dqn"] = paired_table(runs_a, "AP", "DQN")
    out["ucb1_vs_random"] = paired_table(runs_a, "UCB1", "Random")
    vbs_c = vbs_centrality(runs_a)
    rows = []
    for i in DISCRIM:
        x, y = rep.paired(runs_a, i, "AP"), rep.paired(runs_a, i, "Fixed:" + vbs_c[i])
        w, t, l = rep.wtl(x, y)
        rows.append({"Instance": rep.pname(i), "AP": x.mean(), "VBS": y.mean(), "centralidade VBS": vbs_c[i],
                     "W/T/L": f"{w}/{t}/{l}", "p": rep.wilcoxon_paper(x, y)})
    df = pd.DataFrame(rows)
    df["p_H"] = rep.holm(df.p)
    out["ap_vs_vbs"] = df
    out["e2_dqn"] = paired_table(runs_a, "DQN@half_unit_tie", "DQN")
    out["e2_ap"] = paired_table(runs_a, "AP@half_unit_tie", "AP")
    out["e1_vs_rcm"] = e1_vs_rcm(runs_p, runs_a)

    print("lendo decisions.csv (artigo)...", flush=True)
    dec_a = load_dec(args.results)
    out["politica_artigo"] = policy_table(dec_a, runs_a)
    out["convergencia_artigo"] = convergence_table(dec_a)
    out["recompensa_dqn_artigo"] = reward_composition(dec_a)
    out["primeira_decisao_artigo"] = first_decision_credit(dec_a)
    minseen = {"bcsstk04": min_seen(dec_a, "bcsstk04"), "bcsstk05": min_seen(dec_a, "bcsstk05"),
               "bcsstk06": min_seen(dec_a, "bcsstk06")}
    del dec_a
    print("lendo decisions.csv (pai)...", flush=True)
    dec_p = load_dec(args.parent)
    out["politica_pai"] = policy_table(dec_p, runs_p)
    out["convergencia_pai"] = convergence_table(dec_p)
    out["recompensa_dqn_pai"] = reward_composition(dec_p)
    out["primeira_decisao_pai"] = first_decision_credit(dec_p)
    for k in list(minseen):
        minseen[k] = (minseen[k], min_seen(dec_p, k))
    del dec_p
    out["bcsstk_nao_discriminantes"] = pd.DataFrame(
        [{"Instance": k, "B0": runs_a[runs_a.Instance == k]["Initial Bandwidth"].iloc[0],
          "RCM": runs_a[runs_a.Instance == k]["RCM Bandwidth"].iloc[0],
          "menor banda de uma construção (artigo)": a, "menor banda de uma construção (pai)": b}
         for k, (a, b) in minseen.items()])

    for k, df in out.items():
        df.to_csv(os.path.join(OUT, f"{k}.csv"), index=not isinstance(df.index, pd.RangeIndex))
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 4):
            print(f"\n=== {k}\n{df}")

    fig_construction(runs_a, runs_p, os.path.join(OUT, "fig1_construcao_vs_rcm.png"))
    g = out["gap_artigo"].set_index("método").loc[["DQN", "DQN (E2)", "Random", "UCB1", "UCB1 (E2)", "AP", "AP (E2)"]].reset_index()
    fig_gap(g, os.path.join(OUT, "fig2_gapclosed_ic.png"))
    fig_hits(out["politica_artigo"], os.path.join(OUT, "fig3_escolha_vbs.png"))
    print("\nSaída:", OUT)


if __name__ == "__main__":
    main()
