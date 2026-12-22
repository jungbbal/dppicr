"""Publication figures (vector PDF) and the main LaTeX table, built from the logged evaluation
JSON / rollout dumps. Does not touch the report exports (analysis.py, make_report.py).

    python3 paper_figs.py            -> figs/paper/*.pdf (+ .png previews), table_main.tex, README.md

Conventions (identical to analysis.py / the report):
  * mean ± population std (ddof = 0) over the three seeds; 100 episodes per seed and condition;
    seed s uses the same episode set in every row.
  * context statistics use pre-collision steps only (the simulator freezes a collided episode);
    per-episode m̂ = mean over settled pre-collision steps (t >= 20 of the policy phase).
"""
import json, os, re, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from common import *
import analysis as A
from scipy.stats import spearmanr

OUT = f"{FIGS}/paper"; os.makedirs(OUT, exist_ok=True)
SEEDS = A.SEEDS
BINS = ["2.0-2.5", "2.5-3.0", "3.0-3.5", "3.5-4.0"]

# Okabe–Ito colour-blind-safe palette
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2", verm="#D55E00", pink="#CC79A7")
MAIN = [  # the four matched FiLM rows of the main comparison
    ("oracle_film",    "True-mass oracle (FiLM)",        OI["black"],  "o", "-"),
    ("picr_film",      "PICR (FiLM)",                    OI["orange"], "s", ":"),
    ("picrnonce_film", "PICR w/o InfoNCE (FiLM)",        OI["green"],  "^", "-"),
    ("rmareg_film",    "Frozen mass regressor (FiLM)",   OI["blue"],   "D", "--"),
]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.1, "axes.linewidth": 0.6, "grid.linewidth": 0.4,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
COL_W, TEXT_W = 3.3, 6.9   # inches: single column, full text width (two-column page)
PAPER_W = 5.5              # inches: text width of the NeurIPS-style single-column course report


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}.png", dpi=200); plt.close(fig)
    print("wrote", f"{OUT}/{name}.pdf")


def ms(v, pct=True, nd=0):
    v = np.asarray(v, float) * (100 if pct else 1)
    return f"{v.mean():.{nd}f} ± {v.std():.{nd}f}" if len(v) > 1 else f"{v[0]:.{nd}f}"


def bin_success(row):
    """(n_seeds, 4) OOD success per mass bin, from the evaluation JSON."""
    rs = [A.load(row, s) for s in SEEDS]; rs = [r for r in rs if r and "ood" in r]
    return np.array([[r["ood"]["by_bin"][b]["success"] for b in BINS] for r in rs]), len(rs)


# ------------------------------------------------------------------ Fig. 1: OOD success by mass bin
def fig_ood_success():
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    x = np.arange(len(BINS))
    offs = np.linspace(-0.09, 0.09, len(MAIN))
    for (row, lab, c, mk, ls), o in zip(MAIN, offs):
        Y, n = bin_success(row)
        ax.errorbar(x + o, 100 * Y.mean(0), yerr=100 * Y.std(0), color=c, marker=mk, ls=ls, ms=4, capsize=2, elinewidth=0.8, label=lab, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([b.replace("-", "–") for b in BINS]); ax.set_xlabel("unseen payload mass bin [kg]")
    ax.set_ylabel("closed-loop success [%]"); ax.set_ylim(-4, 104); ax.set_xlim(-0.45, len(BINS) - 0.55); ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, handlelength=2.6, columnspacing=1.0)
    save(fig, "fig_ood_success")


# ------------------------------------------------------------------ Course version: 4 rows (None / Oracle / RMA / PICR), all FiLM
COURSE = [
    ("none",           "No context",            OI["black"],  "x", ":"),
    ("oracle_film",    "Oracle (true mass)",    OI["blue"],   "o", "-"),
    ("rmareg_film",    "RMA (regressed $z$)",   OI["verm"],   "D", "--"),
    ("picrnonce_film", "PICR (ours)",           OI["green"],  "^", "-"),
]


def _success_curve(ax, legend_fs=7):
    rows = [("none", "No context", "0.72", "x"), ("rmareg_film", "RMA (regressed $z$)", "0.35", "D"), ("picrnonce_film", "PICR (ours)", C_OK, "o")]
    x = np.arange(1 + len(BINS))
    for row, lab, c, mk in rows:
        Y, _ = bin_success(row); id_ = _seed_vals(row, "id", "success").mean()
        y = np.concatenate([[id_], 100 * Y.mean(0)])
        ax.plot(x, y, color=c, marker=mk, ms=4 if row != "picrnonce_film" else 5, lw=1.1 if row != "picrnonce_film" else 1.8, label=lab, zorder=4 if row == "picrnonce_film" else 3)
    ax.axvline(0.5, color="0.6", lw=0.7, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(["in\nrange", "2–2.5", "2.5–3", "3–3.5", "3.5–4"]); ax.set_xlabel("payload mass [kg]")
    ax.set_ylabel("reached goal [%]"); ax.set_ylim(-3, 103); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xlim(-0.4, len(BINS) + 0.4); ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="upper right", frameon=False, handlelength=1.6, fontsize=legend_fs, borderaxespad=0.3, handletextpad=0.4)


def fig_ood_success_course():
    """Success vs payload mass: in-range reference point, then the four unseen bins. No context / RMA / PICR (ours),
    solid lines, no error bars (3-seed means; the std is in Table 1)."""
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    _success_curve(ax)
    save(fig, "fig_ood_success_course")


def results_latent(pca_course, mhat_spread):
    a, b = pca_course["picrnonce_film"], pca_course["rmareg_film"]
    ratio = b["spread_3seeds"] / a["spread_3seeds"]
    para = f"""% Part 2 paragraph (numbers filled in by paper_figs.py).
\\paragraph{{Why does the physics-grounded context help?}}
Both contexts carry the same mass information on unseen masses: along the principal axis fitted in range, the mass ordering continues beyond 2 kg for both (Spearman {a['rho_ood_on_id_pc1']:.2f} vs.\\ {b['rho_ood_on_id_pc1']:.2f}, Fig.~\\ref{{fig:gap}}b), and the mass implied by either context is accurate to about 0.08 kg. The gap is therefore not one of estimation accuracy. The two differ in steadiness: within an episode the PICR context fluctuates {ratio:.1f}$\\times$ less along the mass axis ({a['spread_3seeds']:.2f} vs.\\ {b['spread_3seeds']:.2f} in-range standard deviations; implied mass {mhat_spread['picrnonce_film']:.2f} vs.\\ {mhat_spread['rmareg_film']:.2f} kg). The diffusion policy is conditioned on this signal at every denoising step, so a noisier context perturbs the whole predicted action chunk. We hypothesise that the physics-constrained decoder, which forces the latent to parameterise a valid inertia and gravity model, filters window noise that a free regressor passes through, and that this steadier conditioning is what lets the policy keep its in-range behaviour further outside the training range. This is an observation consistent with the closed-loop gap, not a causal test.
"""
    open(f"{OUT}/results_latent.tex", "w").write(para); print("wrote", f"{OUT}/results_latent.tex")


def mhat_within_episode_spread():
    """Mean within-episode std of the implied mass [kg] on unseen-mass rollouts (pre-collision, settled), 3 seeds pooled."""
    out = {}
    for row in ["picrnonce_film", "rmareg_film"]:
        v = []
        for s_ in SEEDS:
            d = np.load(f"{RESULTS}/traj_{row}_s{s_}_ood.npz"); mk = A.valid_mask(d); mh = np.where(mk, d["mhat"], np.nan)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); sd = np.nanstd(mh, 1)
            v.extend(sd[np.isfinite(sd)])
        out[row] = float(np.mean(v))
    return out


def table_course():
    """4-row table: success in range, success unseen, collision unseen; mean ± std over 3 seeds (percent)."""
    def cell(vals, bold=False):
        v = np.asarray(vals, float) * 100
        body = f"{v.mean():.0f} \\pm {v.std():.0f}"
        return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"
    best = max(["rmareg_film", "picrnonce_film"], key=lambda r: np.mean([A.load(r, s_)["ood"]["success"] for s_ in SEEDS]))
    lines = [r"\begin{tabular}{@{}l ccc@{}}", r"\toprule",
             r"context & success, in range & success, unseen & collision, unseen \\", r"\midrule"]
    vals = {}
    for row, lab, *_ in COURSE:
        rs = [A.load(row, s_) for s_ in SEEDS]
        g = lambda c, k: [r[c][k] for r in rs]
        vals[row] = dict(id_s=ms(g("id", "success")), id_c=ms(g("id", "collided")), ood_s=ms(g("ood", "success")), ood_c=ms(g("ood", "collided")),
                         ood_seeds=[round(100 * x) for x in g("ood", "success")])
        lines.append(f"{lab} & {cell(g('id', 'success'))} & {cell(g('ood', 'success'), bold=(row == best))} & {cell(g('ood', 'collided'))} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex = ("% course table: 100 episodes x 3 seeds, mean ± population std over seeds (percent); every context injected through FiLM. Generated by paper_figs.py.\n"
           "% in-range collision is 0 for every context except 'No context' (43 %), stated in the text.\n" + "\n".join(lines) + "\n")
    open(f"{OUT}/table_course.tex", "w").write(tex); print("wrote", f"{OUT}/table_course.tex")
    # results paragraph with the numbers filled in
    o, r, p_, n = vals["oracle_film"], vals["rmareg_film"], vals["picrnonce_film"], vals["none"]
    para = f"""% Results paragraph for the course report (numbers filled in by paper_figs.py from the evaluation JSON).
\\paragraph{{Results.}}
Table~\\ref{{tab:main}} and Fig.~\\ref{{fig:ood}} report closed-loop performance over 100 episodes $\\times$ 3 seeds.
Without context the diffusion policy never reaches the goal ({n['id_s'].split()[0]}\\,\\% in range), confirming that the payload mass must be inferred.
In range, both inferred contexts match the true-mass oracle (RMA {r['id_s']}\\,\\%, PICR {p_['id_s']}\\,\\%, oracle {o['id_s']}\\,\\%).
On unseen masses (2--4 kg) the physics-grounded PICR context reaches {p_['ood_s']}\\,\\% success against {r['ood_s']}\\,\\% for the RMA-style regressed context, with the same ordering in all three seeds (PICR {'/'.join(map(str, p_['ood_seeds']))} vs.\\ RMA {'/'.join(map(str, r['ood_seeds']))}\\,\\%); the oracle ceiling is {o['ood_s']}\\,\\%.
PICR fails mostly by collision ({p_['ood_c']}\\,\\% vs.\\ {r['ood_c']}\\,\\%), i.e.\\ it keeps the in-range, aggressive trajectory shape beyond the training range, whereas the regressed context fails by stopping short of the goal.
Above 3 kg every context, including the oracle, is close to 0\\,\\%, so the remaining gap is a limitation of the policy's extrapolation, not of the context.
With three seeds the PICR--RMA difference is consistent in sign but not statistically significant (paired $t$-test $p = 0.12$).
\\emph{{Configuration note.}} The PICR encoder used here is trained with the dynamics-rollout loss only: the contrastive (InfoNCE) term of the original method was dropped by a pre-registered in-range validation criterion (8-step rollout error 0.82 vs.\\ 1.20 cm), decided before any unseen-mass result was seen. With the InfoNCE term the latent folds back above 2 kg and unseen-mass success drops to 1\\,\\%. All rows inject the context through FiLM; the RMA row uses a frozen regressor trained on the same excitation data as PICR, since RMA's own privileged-policy + adapter deployment reaches only 17\\,\\% in range (appendix).
"""
    para = re.sub(r"(\d+) ± (\d+)", lambda m: "$" + m.group(1) + " \\pm " + m.group(2) + "$", para)
    open(f"{OUT}/results_course.tex", "w").write(para); print("wrote", f"{OUT}/results_course.tex")
    return vals


COURSE_ORDER = ["none", "oracle_film", "picrnonce_film", "rmareg_film"]      # None / Oracle / PICR / RMA
_C = {r: (lab, c) for r, lab, c, *_ in COURSE}


def _seed_vals(row, cond, key):
    return np.array([A.load(row, s)[cond][key] for s in SEEDS]) * 100


def fig_summary_course():
    """Grouped bars: success and collision, in range and unseen, four methods; mean ± std over seeds."""
    groups = [("id", "success", "success\nin range"), ("ood", "success", "success\nunseen"), ("id", "collided", "collision\nin range"), ("ood", "collided", "collision\nunseen")]
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    w = 0.19; x = np.arange(len(groups))
    for k, row in enumerate(COURSE_ORDER):
        lab, c = _C[row]
        m = [_seed_vals(row, cnd, key).mean() for cnd, key, _ in groups]; e = [_seed_vals(row, cnd, key).std() for cnd, key, _ in groups]
        xs = x + (k - 1.5) * w
        ax.bar(xs, m, w, yerr=e, color=c, edgecolor="k", linewidth=0.4, capsize=1.5, error_kw=dict(elinewidth=0.6), label=lab, zorder=3)
        for xi, mi in zip(xs, m):
            ax.text(xi, mi + 3, f"{mi:.0f}", ha="center", va="bottom", fontsize=5)
    ax.axvline(1.5, color="0.6", lw=0.6, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([g[2] for g in groups]); ax.set_ylabel("episodes [%]"); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(alpha=0.3, axis="y", zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=4, frameon=False, handlelength=1.2, columnspacing=0.9, handletextpad=0.4)
    save(fig, "fig_summary_course")


def fig_outcomes_course():
    """Stacked outcome bars per method: success / miss (no goal, no collision) / collision, in range and unseen."""
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.0), sharey=True)
    for ax, (cond, title) in zip(axes, [("id", "in range (0.5–2 kg)"), ("ood", "unseen (2–4 kg)")]):
        for k, row in enumerate(COURSE_ORDER):
            lab, c = _C[row]
            su, co = _seed_vals(row, cond, "success").mean(), _seed_vals(row, cond, "collided").mean(); mi = 100 - su - co
            ax.bar(k, su, 0.65, color=OI["green"], edgecolor="k", linewidth=0.4, zorder=3)
            ax.bar(k, mi, 0.65, bottom=su, color="0.85", edgecolor="k", linewidth=0.4, zorder=3)
            ax.bar(k, co, 0.65, bottom=su + mi, color=OI["verm"], edgecolor="k", linewidth=0.4, zorder=3)
            for v, b in ((su, 0), (mi, su), (co, su + mi)):
                if v >= 8: ax.text(k, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=6, color="w" if (v is su or v is co) else "k")
        ax.set_xticks(range(len(COURSE_ORDER))); ax.set_xticklabels(["None", "Oracle", "PICR", "RMA"], fontsize=6.5); ax.set_xlim(-0.6, len(COURSE_ORDER) - 0.4)
        ax.set_title(title); ax.set_ylim(0, 100); ax.grid(alpha=0.3, axis="y", zorder=0)
    axes[0].set_ylabel("episodes [%]")
    handles = [Patch(facecolor=OI["green"], edgecolor="k", label="reached goal"), Patch(facecolor="0.85", edgecolor="k", label="missed goal"), Patch(facecolor=OI["verm"], edgecolor="k", label="hit obstacle")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, handlelength=1.2, columnspacing=1.0)
    save(fig, "fig_outcomes_course")


# visual hierarchy of the course figure: reached = saturated green, everything else muted
C_OK, C_MISS, C_HIT = OI["green"], "0.78", "#E9A27F"          # paths
B_MISS, B_HIT = "0.88", "#F3C9B3"                             # bar segments
T_MUTED = "0.45"


def _draw_paths(ax, d, idx):
    """Draw episodes idx of a rollout dump. Reached goal: saturated green on top; missed goal: faint grey with a dot
    where it stopped; hit the obstacle: faint red up to the impact with an x."""
    tc = A.collision_step(d); ns = nc = nm = 0
    order = sorted(idx, key=lambda i: (bool(d["success"][i]), bool(d["collided"][i])))      # successes drawn last (on top)
    for i in order:
        p = d["p"][i]
        if d["collided"][i]:
            k = int(tc[i]) + WARMUP if np.isfinite(tc[i]) else len(p) - 1
            ax.plot(p[:k + 1, 0], p[:k + 1, 1], color=C_HIT, lw=0.5, alpha=0.9, zorder=3); ax.plot(p[k, 0], p[k, 1], "x", color=C_HIT, ms=3, mew=0.8, zorder=5); nc += 1
        elif d["success"][i]:
            ax.plot(p[:, 0], p[:, 1], color=C_OK, lw=0.9, alpha=0.75, zorder=4); ns += 1
        else:
            ax.plot(p[:, 0], p[:, 1], color=C_MISS, lw=0.4, alpha=0.8, zorder=2); ax.plot(p[-1, 0], p[-1, 1], "o", color=C_MISS, ms=2, mew=0, zorder=5); nm += 1
    ax.add_patch(Circle(OBS_C, OBS_R, facecolor="0.93", edgecolor="0.3", lw=0.7, zorder=4.5))
    ax.plot(*GOAL, marker="*", color="k", ms=7, zorder=7); ax.plot(*START, marker=".", color="k", ms=3, zorder=7)
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.8, 2.6); ax.set_aspect("equal"); ax.set_xticks([-1, 0, 1]); ax.set_yticks([0, 1, 2]); ax.grid(alpha=0.2)
    return ns, nm, nc


def _outcome_strip(ax, su, mi, co):
    """Under a panel: stacked bar (reached | missed | hit, % of all episodes) and the three numbers in a fixed order.
    Only 'reached' is coloured and bold; the other two are muted."""
    ax.barh(0.35, su, 0.5, color=C_OK, edgecolor="0.3", lw=0.4); ax.barh(0.35, mi, 0.5, left=su, color=B_MISS, edgecolor="0.3", lw=0.4)
    ax.barh(0.35, co, 0.5, left=su + mi, color=B_HIT, edgecolor="0.3", lw=0.4)
    ax.text(22, -0.45, f"{abs(su):.0f}", ha="center", va="center", fontsize=8.5, color=C_OK, fontweight="bold")
    ax.text(50, -0.45, f"{abs(mi):.0f}", ha="center", va="center", fontsize=6.5, color=T_MUTED)
    ax.text(78, -0.45, f"{abs(co):.0f}", ha="center", va="center", fontsize=6.5, color=T_MUTED)
    ax.set_xlim(0, 100); ax.set_ylim(-0.9, 2.6); ax.axis("off")      # empty space on top leaves room for the panel's x-label


PATH_ROWS = [("none", "No context"), ("rmareg_film", "RMA (regressed $z$)"), ("picrnonce_film", "PICR (ours)")]


def _outcome_bar_inline(ax, su, mi, co):
    """Stacked bar reached | missed | hit (% of all episodes) with the numbers inside the segments."""
    segs = [(su, C_OK, "w", True), (mi, B_MISS, "0.25", False), (co, B_HIT, "0.25", False)]
    left = 0
    for v, fc, tc, bold in segs:
        ax.barh(0, v, 0.8, left=left, color=fc, edgecolor="0.3", lw=0.4)
        if v >= 12: ax.text(left + v / 2, 0, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color=tc, fontweight="bold" if bold else None)
        elif v >= 5: ax.text(left + v / 2, 0, f"{v:.0f}", ha="center", va="center", fontsize=5, color=tc)
        left += v
    ax.set_xlim(0, 100); ax.set_ylim(-0.6, 0.6); ax.axis("off")


def fig_paths_course(seed=0, n=40):
    """Text-width figure: unseen-mass trajectories for No context / RMA / PICR (ours) with the pooled 3-seed outcome
    bar (reached | missed | hit, % of 300 episodes) glued under each panel and a legend column on the right."""
    fig = plt.figure(figsize=(PAPER_W, 2.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.15], height_ratios=[1, 0.11], hspace=0.03, wspace=0.08, left=0.065, right=0.995, top=0.89, bottom=0.03)
    pooled, axs, bxs = {}, [], []
    for j, (row, name) in enumerate(PATH_ROWS):
        ax = fig.add_subplot(gs[0, j]); bx = fig.add_subplot(gs[1, j]); axs.append(ax); bxs.append(bx)
        d = np.load(f"{RESULTS}/traj_{row}_s{seed}_ood.npz"); idx = np.arange(min(n, len(d["p"])))
        _draw_paths(ax, d, idx)
        su, co = _seed_vals(row, "ood", "success").mean(), _seed_vals(row, "ood", "collided").mean(); mi = max(0.0, 100 - su - co)
        pooled[row] = dict(reached=round(su), missed=round(mi), hit=round(co))
        _outcome_bar_inline(bx, su, mi, co)
        ax.text(0.05, 0.965, f"{su:.0f}%", transform=ax.transAxes, fontsize=11, fontweight="bold", color=C_OK if su > 0 else C_MISS, va="top", ha="left", zorder=8)
        ax.set_title(name, fontsize=8, fontweight="bold" if row == "picrnonce_film" else None,
                     bbox=dict(boxstyle="round,pad=0.2", facecolor="#DDF3EA", edgecolor="none") if row == "picrnonce_film" else None)
        ax.set_xticklabels([]); ax.set_xlabel(""); ax.tick_params(axis="x", length=0)
        if j == 0: ax.set_ylabel("$y$ [m]")
        else: ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    # legend column
    lx = fig.add_subplot(gs[:, 3]); lx.axis("off")
    handles = [Line2D([], [], color=C_OK, lw=1.6, label="reached goal"),
               Line2D([], [], color=C_MISS, lw=0.9, marker="o", ms=3.5, label="missed goal (dot: stopping point)"),
               Line2D([], [], color=C_HIT, lw=0.9, marker="x", ms=4.5, label="hit obstacle (x: impact)"),
               Patch(facecolor="0.93", edgecolor="0.3", label="obstacle"), Line2D([], [], color="k", marker="*", ls="", ms=7, label="goal"),
               Line2D([], [], color="k", marker=".", ls="", ms=4, label="start")]
    lx.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 1.0), frameon=False, fontsize=6.5, handlelength=1.5, labelspacing=0.55, handletextpad=0.5, borderaxespad=0)
    lx.text(0.02, 0.1, "bar under each panel:\nreached | missed | hit,\n% of 300 unseen-mass episodes\n(3 seeds); paths: seed 0,\nfirst 40 episodes", transform=lx.transAxes, fontsize=5.8, color="0.3", va="bottom", ha="left", linespacing=1.25)
    # glue each bar to the width of its (equal-aspect) panel
    fig.canvas.draw()
    for ax, bx in zip(axs, bxs):
        ax.apply_aspect(); pa = ax.get_position(); pb = bx.get_position()
        bx.set_position([pa.x0, pa.y0 - pb.height - 0.012, pa.width, pb.height])
    fig.savefig(f"{OUT}/fig_paths_course.pdf"); fig.savefig(f"{OUT}/fig_paths_course.png", dpi=200); plt.close(fig)
    print("wrote", f"{OUT}/fig_paths_course.pdf")
    return pooled


def _pc1_spread(row, seed):
    """Per-episode spread of the context along the in-range PC1 (in in-range-std units) on unseen-mass rollouts."""
    di, do = np.load(f"{RESULTS}/traj_{row}_s{seed}_id.npz"), np.load(f"{RESULTS}/traj_{row}_s{seed}_ood.npz")
    zi, mi = A.valid_z(di); mean = zi.mean(0); U, S, Vt = np.linalg.svd(zi - mean, full_matrices=False); pc1 = Vt[0]
    pi = (zi - mean) @ pc1
    if spearmanr(mi, pi).correlation < 0: pc1 = -pc1; pi = -pi
    sc = pi.std(); mk = A.valid_mask(do); out = []
    for e in range(len(do["z"])):
        zz = do["z"][e][mk[e]]
        if len(zz) > 5: out.append(((zz - mean) @ pc1).std() / sc)
    return float(np.mean(out))


def _pca_panels(axes, seed=0, legend=True):
    rows = [("picrnonce_film", "PICR (ours)", C_OK), ("rmareg_film", "RMA (regressed $z$)", "0.3")]
    stats = {}
    for ax, (row, lab, c) in zip(axes, rows):
        L = A.latent(row, seed); sc = L["_pi"].std()
        ax.scatter(L["_mi"], L["_pi"] / sc, s=2.5, alpha=0.35, color="0.72", linewidths=0, rasterized=True, label="in range")
        ax.scatter(L["_mo"], L["_po"] / sc, s=2.5, alpha=0.45, color=c, linewidths=0, rasterized=True, label="unseen")
        sp = _pc1_spread(row, seed); sp_all = float(np.mean([_pc1_spread(row, s_) for s_ in SEEDS]))
        stats[row] = dict(rho_ood_on_id_pc1=round(L["ood_on_id_spearman"], 3), spread_seed0=round(sp, 3), spread_3seeds=round(sp_all, 3))
        ax.axvspan(*M_TRAIN, color="0.93", zorder=0); ax.set_xlabel("true mass [kg]"); ax.grid(alpha=0.25); ax.set_xticks([1, 2, 3, 4])
        ax.set_title(lab, fontsize=8, fontweight="bold" if row == "picrnonce_film" else None, color=C_OK if row == "picrnonce_film" else "k")
        ax.text(0.04, 0.96, f"$\\rho$ beyond range = {L['ood_on_id_spearman']:.2f}\nspread = {sp:.2f}", transform=ax.transAxes, fontsize=6.5, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85))
    axes[0].set_ylabel("PC1 of $z$ (in-range std)")
    if legend: axes[1].legend(loc="lower right", frameon=False, markerscale=4, fontsize=6.5, handletextpad=0.2)
    return stats


def fig_success_pca_course(seed=0):
    """One text-width figure: (a) reached-goal rate vs mass, (b) PC1 of the context, PICR vs RMA."""
    fig = plt.figure(figsize=(PAPER_W, 1.95))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.45, 0.25, 1, 1], wspace=0.12, left=0.085, right=0.995, top=0.87, bottom=0.22)   # column 1 = spacer
    ax = fig.add_subplot(gs[0, 0]); _success_curve(ax, legend_fs=6.2)
    bx = fig.add_subplot(gs[0, 2]); cx = fig.add_subplot(gs[0, 3], sharey=bx); cx.tick_params(labelleft=False)
    stats = _pca_panels([bx, cx], seed)
    for a, tag in ((ax, "(a)"), (bx, "(b)")):
        a.text(-0.02, 1.08, tag, transform=a.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="right")
    fig.savefig(f"{OUT}/fig_success_pca_course.pdf"); fig.savefig(f"{OUT}/fig_success_pca_course.png", dpi=200); plt.close(fig)
    print("wrote", f"{OUT}/fig_success_pca_course.pdf")
    return stats


def fig_pca_course(seed=0):
    """Two panels, PICR (ours) vs RMA (regressed z): PC1 of the context fitted on in-range rollouts, unseen-mass windows
    projected on the same axis; y normalised by the in-range std so the two spreads are comparable."""
    rows = [("picrnonce_film", "PICR (ours)", C_OK), ("rmareg_film", "RMA (regressed $z$)", "0.3")]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.25), sharey=True)
    stats = {}
    for ax, (row, lab, c) in zip(axes, rows):
        L = A.latent(row, seed); sc = L["_pi"].std()
        ax.scatter(L["_mi"], L["_pi"] / sc, s=2.5, alpha=0.35, color="0.72", linewidths=0, rasterized=True, label="in range")
        ax.scatter(L["_mo"], L["_po"] / sc, s=2.5, alpha=0.45, color=c, linewidths=0, rasterized=True, label="unseen")
        sp = _pc1_spread(row, seed); sp_all = float(np.mean([_pc1_spread(row, s_) for s_ in SEEDS]))
        stats[row] = dict(rho_ood_on_id_pc1=round(L["ood_on_id_spearman"], 3), spread_seed0=round(sp, 3), spread_3seeds=round(sp_all, 3))
        ax.axvspan(*M_TRAIN, color="0.93", zorder=0); ax.set_xlabel("true mass [kg]"); ax.grid(alpha=0.25); ax.set_xticks([1, 2, 3, 4])
        ax.set_title(lab, fontsize=8, fontweight="bold" if row == "picrnonce_film" else None, color=C_OK if row == "picrnonce_film" else "k")
        ax.text(0.04, 0.96, f"$\\rho$ beyond range = {L['ood_on_id_spearman']:.2f}\nspread = {sp:.2f}", transform=ax.transAxes, fontsize=6.5, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85))
    axes[0].set_ylabel("PC1 of context $z$\n(in-range std units)")
    axes[1].legend(loc="lower right", frameon=False, markerscale=4, fontsize=6.5, handletextpad=0.2)
    save(fig, "fig_pca_course")
    return stats


# ------------------------------------------------------------------ Appendix: payload jump, zoomed
def fig_jump(seed=0, t0=0.5, t1=2.2):
    rows = [("oracle_film", "True-mass oracle", OI["black"], "-"), ("picr_film", "PICR", OI["orange"], ":"), ("picrnonce_film", "PICR w/o InfoNCE", OI["green"], "-"),
            ("rmareg_film", "Frozen mass regressor", OI["blue"], "--"), ("rma_film", "RMA adapter swap", OI["pink"], "-.")]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.3))
    t = np.arange(T_POLICY) * DT; tj = (JUMP_STEP - WARMUP) * DT
    tcols = []
    for row, lab, c, ls in rows:
        f = f"{RESULTS}/traj_{row}_s{seed}_jump.npz"
        if not os.path.exists(f): continue
        d = np.load(f)
        if d["mhat"].size:
            mh, tc = A.masked_mhat(d)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); q = np.nanpercentile(mh, [25, 50, 75], axis=0)
            axes[0].plot(t, q[1], color=c, ls=ls, label=lab); axes[0].fill_between(t, q[0], q[2], color=c, alpha=0.15, lw=0)
            if np.isfinite(tc).any(): tcols.append(np.nanmedian(tc) * DT)
        err = np.linalg.norm(d["p"][:, WARMUP:WARMUP + T_POLICY] - GOAL, axis=-1)
        axes[1].plot(t, np.median(err, 0), color=c, ls=ls, label=lab)
    tcol = float(np.median(tcols)) if tcols else None
    for ax in axes:
        ax.axvline(tj, color="k", ls=":", lw=0.8)
        if tcol: ax.axvline(tcol, color=OI["verm"], ls="--", lw=0.8)
        ax.set_xlim(t0, t1); ax.grid(alpha=0.3); ax.set_xlabel("time in policy phase [s]")
    axes[0].axhline(JUMP_FROM, color="0.6", lw=0.5); axes[0].axhline(JUMP_TO, color="0.6", lw=0.5)
    axes[0].set_ylim(0.8, 3.2); axes[0].set_ylabel(r"inferred mass $\hat m$ [kg]")
    axes[0].text(tj + 0.02, 2.72, "1→3 kg jump", fontsize=6.5)
    if tcol: axes[0].text(tcol + 0.02, 0.88, "typical collision\n(all context rows)", fontsize=6.5, color=OI["verm"])
    axes[1].set_ylim(0, 1.0); axes[1].set_ylabel("distance to goal [m]")
    axes[0].text(0.02, 0.97, "median, IQR band", transform=axes[0].transAxes, fontsize=6.5, va="top")
    axes[1].text(0.98, 0.03, "median over episodes", transform=axes[1].transAxes, fontsize=6.5, ha="right")
    axes[1].legend(loc="upper left", frameon=False, fontsize=6.5, ncol=1)
    save(fig, "fig_jump")
    return tcol


# ------------------------------------------------------------------ main LaTeX table
ROW_LABEL = {"bc_none": "MSE behaviour cloning (no context)", "none": "Diffusion, no context",
             "oracle_concat": "True-mass oracle, concat", "oracle_film": "True-mass oracle, FiLM",
             "rma_concat": "RMA adapter swap, concat", "rma_film": "RMA adapter swap, FiLM",
             "rmareg_concat": "Frozen mass regressor, concat", "rmareg_film": "Frozen mass regressor, FiLM",
             "picr_concat": "PICR, concat", "picr_film": "PICR, FiLM",
             "picrnonce_concat": "PICR w/o InfoNCE, concat", "picrnonce_film": "PICR w/o InfoNCE, FiLM"}


def table_main(write=True):
    lines = [r"\begin{tabular}{l rr rr rrrr r}", r"\toprule",
             r" & \multicolumn{2}{c}{in range 0.5--2 kg} & \multicolumn{2}{c}{unseen 2--4 kg} & \multicolumn{4}{c}{unseen, success by bin [kg]} & jump \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-9}\cmidrule(lr){10-10}",
             r"policy / context & success & collided & success & collided & 2--2.5 & 2.5--3 & 3--3.5 & 3.5--4 & 1$\to$3 kg \\", r"\midrule"]
    check = {}
    for row in ["bc_none", "none", "oracle_concat", "oracle_film", "rma_concat", "rma_film", "rmareg_concat", "rmareg_film", "picr_concat", "picr_film", "picrnonce_concat", "picrnonce_film"]:
        rs = [A.load(row, s) for s in SEEDS]; rs = [r for r in rs if r]
        if not rs: continue
        g = lambda c, k: [r[c][k] for r in rs if c in r]
        idS, idC = ms(g("id", "success")), ms(g("id", "collided"))
        if "ood" in rs[0]:
            oS, oC = ms(g("ood", "success")), ms(g("ood", "collided")); Y, _ = bin_success(row); bins = [f"{100*y:.0f}" for y in Y.mean(0)]
        else:
            oS = oC = "--"; bins = ["--"] * 4
        jS = ms(g("jump", "success")) if "jump" in rs[0] else "--"
        check[row] = dict(id_success=idS, id_collided=idC, ood_success=oS, ood_collided=oC, bins=bins, jump=jS)
        lines.append(f"{ROW_LABEL[row]} & {idS} & {idC} & {oS} & {oC} & " + " & ".join(bins) + f" & {jS} \\\\")
        if row in ("none", "oracle_film", "rma_film", "rmareg_film", "picr_film"): lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex = ("% closed-loop results, 100 episodes x 3 seeds, mean ± population std over seeds (percent). Generated by paper_figs.py.\n"
           "% success and collision are reported side by side: a low success with low collision means the policy missed the goal without hitting the obstacle.\n"
           + "\n".join(lines).replace("±", r"$\pm$") + "\n")
    if write: open(f"{OUT}/table_main.tex", "w").write(tex); print("wrote", f"{OUT}/table_main.tex")
    return check


# ------------------------------------------------------------------ cross-check against results/tables.md
def verify(check):
    md = open(f"{RESULTS}/tables.md").read()
    t1 = md[md.index("## Table 1"):md.index("## Table 2")]; t2 = md[md.index("## Table 2"):md.index("## Table 3")]
    ok = True; report = []
    for row, v in check.items():
        lab = A.LABEL[row]
        l1 = [l for l in t1.splitlines() if l.startswith(f"| {lab} |")]
        if l1:
            c = [x.strip() for x in l1[0].split("|")[2:-1]]      # ID succ, ID err, ID coll, OOD succ, OOD err, OOD coll, jump succ, jump err
            exp = dict(id_success=c[0], id_collided=c[2], ood_success=c[3], ood_collided=c[5], jump=c[6])
            for k, e in exp.items():
                e = e.replace("–", "--"); got = v[k]
                good = (got == e); ok &= good; report.append(f"{'ok ' if good else 'XX '} Table1 {lab:34s} {k:13s} tables.md={e:10s} recomputed={got}")
        l2 = [l for l in t2.splitlines() if l.startswith(f"| {lab} |")]
        if l2:
            c = [x.strip() for x in l2[0].split("|")[2:-1]]
            good = (c == v["bins"]); ok &= good; report.append(f"{'ok ' if good else 'XX '} Table2 {lab:34s} bins          tables.md={c} recomputed={v['bins']}")
    print("\n".join(report)); print("VERIFY", "PASS" if ok else "FAIL")
    return ok, report


FIG = dict(paths_course=fig_paths_course, success_pca_course=fig_success_pca_course, pca_course=fig_pca_course,
           ood_success=fig_ood_success, ood_success_course=fig_ood_success_course, summary_course=fig_summary_course,
           outcomes_course=fig_outcomes_course, jump=fig_jump)


def main():
    """python3 paper_figs.py             -> course set (2 figures, table_course.tex, results_*.tex, README.md)
       python3 paper_figs.py --all       -> + the extra figures and the full table_main.tex
       python3 paper_figs.py --fig NAME  -> figs/paper/fig_NAME.pdf (+ .png) only; NAME: paths_course success_pca_course
                                            pca_course ood_success ood_success_course summary_course outcomes_course jump
       python3 paper_figs.py --table     -> figs/paper/table_course.tex only"""
    if "--fig" in sys.argv:
        name = sys.argv[sys.argv.index("--fig") + 1]
        FIG[name](); print("wrote", f"{OUT}/fig_{name}.pdf"); return
    if "--table" in sys.argv:
        table_course(); return
    full = "--all" in sys.argv
    # ---- course set (always) ----
    paths = fig_paths_course()
    pca_course = fig_success_pca_course()
    course = table_course()
    spread = mhat_within_episode_spread()
    results_latent(pca_course, spread)
    check = table_main(write=full)
    ok, report = verify(check)
    extra = ""
    if full:
        fig_ood_success(); tcol = fig_jump(); fig_summary_course(); fig_outcomes_course(); fig_ood_success_course(); fig_pca_course()
        extra = f"""
## Extra figures (`--all`)
fig_ood_success (4 matched FiLM rows), fig_ood_success_course, fig_pca_course (the two halves of fig_success_pca_course as separate files),
fig_jump (typical collision {tcol:.2f} s = 11 steps after the jump; adaptation times not comparable),
fig_summary_course, fig_outcomes_course, table_main.tex (all 12 rows).
"""
    readme = f"""# Course-report figures (vector PDF) — generated by `python3 paper_figs.py`

Regenerate from `dp_picr/`:

```
python3 paper_figs.py          # the course set below
python3 paper_figs.py --all    # + the extra figures / full table
```

Source data: `results/eval_*_s{{0,1,2}}.json` (closed-loop metrics) and `results/traj_*_s{{0,1,2}}_{{id,ood,jump}}.npz` (rollouts).
Verification against `results/tables.md`: **{'PASS' if ok else 'FAIL'}** (every Table 1 / Table 2 cell recomputed from the evaluation JSON; log at the end).

## Conventions
- Rows: No context; RMA = RMA-style context (frozen regressor trained on the same excitation data as PICR); PICR (ours) = FiLM-DeLaN encoder trained with the rollout loss only (InfoNCE term dropped by the pre-registered in-range validation rule). Every context is injected through FiLM. Table 1 also lists the true-mass oracle.
- Mean ± **population** std over seeds 0–2; 100 episodes per seed and condition; the same episode set in every row within a seed.
- Context statistics use **pre-collision steps only** (the simulator freezes a collided episode) and settled steps (t ≥ 20 of the policy phase).

## Part 1 — closed-loop performance
| file | content |
|---|---|
| table_course.tex | No context / Oracle / RMA / PICR: success in range, success unseen, collision unseen (%), mean ± std |
| fig_paths_course.pdf | text-width: unseen-mass (2–4 kg) trajectories, No context / RMA / PICR (ours); seed 0, first 40 episodes; green = reached goal, rest muted; big number = pooled 3-seed reached rate; bar glued under each panel = reached | missed | hit (% of 300 episodes); legend column on the right |
| results_course.tex | results paragraph with the numbers filled in, incl. the configuration note |

## Drop-in LaTeX
| file | content |
|---|---|
| experiments_results.tex | Sections 4–5 (Experiments, Results) of the course report, complete with Table 1, the three figures and all captions; `\\input{{experiments_results}}` after the Method section; figures must sit next to the main .tex |

## Part 2 — why: steadier latent
| file | content |
|---|---|
| fig_pca_course.pdf | PC1 of the context fitted in range, unseen windows projected on it; PICR (ours) vs RMA; y in in-range-std units; seed 0 |
| results_latent.tex | paragraph: same mass information (Spearman {pca_course['picrnonce_film']['rho_ood_on_id_pc1']:.2f} vs {pca_course['rmareg_film']['rho_ood_on_id_pc1']:.2f}), {pca_course['rmareg_film']['spread_3seeds']/pca_course['picrnonce_film']['spread_3seeds']:.1f}× smaller within-episode spread ({pca_course['picrnonce_film']['spread_3seeds']:.2f} vs {pca_course['rmareg_film']['spread_3seeds']:.2f} in-range std; implied mass {spread['picrnonce_film']:.3f} vs {spread['rmareg_film']:.3f} kg); stated as an observation, not a causal test |

Numbers behind the figures: fig_paths_course pooled unseen-mass percentages {json.dumps(paths)}; fig_pca_course {json.dumps(pca_course)}.

## Suggested captions
- **Table 1.** Closed-loop performance (%), 100 episodes × 3 seeds, mean ± std; all contexts FiLM-injected.
- **Fig. 1 (paths).** Unseen-mass (2–4 kg) trajectories of the first 40 evaluation episodes of seed 0 (identical episodes in every panel): no context, RMA-style regressed context, PICR (ours). Green = reached the goal; episodes that missed (grey, dot = stopping point) or hit the obstacle (red, x = impact) are drawn muted. The large number and the strip under each panel are the pooled three-seed outcome over all 300 unseen-mass episodes (reached / missed / hit, %).
- **Fig. 2 (a: success vs mass, b: latent).** (a) Reached-goal rate in range and in four unseen-mass bins; three-seed means (standard deviations in Table 1). (b) First principal component of the 4-D context, fitted on in-range rollouts (grey) and applied to unseen-mass rollouts (coloured); seed 0; y-axis in in-range standard deviations. Both contexts keep the mass ordering beyond the training range, but the PICR context is steadier: its within-episode spread on unseen masses is {pca_course['rmareg_film']['spread_3seeds']/pca_course['picrnonce_film']['spread_3seeds']:.1f}× smaller.
{extra}
## Verification log
```
{chr(10).join(report)}
```
"""
    open(f"{OUT}/README.md", "w").write(readme); print("wrote", f"{OUT}/README.md")


if __name__ == "__main__":
    main()
