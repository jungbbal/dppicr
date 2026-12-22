"""Aggregate every eval json / trajectory dump into tables (results/tables.md) and figures (figs/)."""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from common import *

ROWS = ["none", "oracle_concat", "oracle_film", "rma_concat", "rma_film", "rmareg_concat", "rmareg_film", "picr_concat", "picr_film", "picrnonce_concat", "picrnonce_film"]
LABEL = {"none": "None (state only)", "oracle_concat": "Oracle m, concat", "oracle_film": "Oracle m, FiLM",
         "rma_concat": "RMA z, concat", "rma_film": "RMA z, FiLM", "picr_concat": "PICR z, concat", "picr_film": "PICR z, FiLM", "picrnonce_concat": "PICR z (InfoNCE off), concat", "picrnonce_film": "PICR z (InfoNCE off), FiLM",
         "rmareg_concat": "RMA-z frozen regressor, concat", "rmareg_film": "RMA-z frozen regressor, FiLM",
         "bc_none": "MSE-BC (state only)"}
SEEDS = [0, 1, 2]
COL = {"none": "#7f7f7f", "oracle_concat": "#9ecae1", "oracle_film": "#08519c", "rma_concat": "#fdae6b", "rma_film": "#d94801",
       "picr_concat": "#a1d99b", "picr_film": "#006d2c", "bc_none": "#bcbddc", "picrnonce_concat": "#c7e9c0", "picrnonce_film": "#00441b", "rmareg_concat": "#fdd0a2", "rmareg_film": "#8c2d04"}


def load(row, seed, suffix=""):
    f = f"{RESULTS}/eval_{row}{suffix}_s{seed}.json"
    return json.load(open(f)) if os.path.exists(f) else None


def ms(vals, pct=False, nd=2):
    v = [x for x in vals if x is not None]
    if not v: return "–"
    v = np.array(v, float) * (100 if pct else 1)
    return f"{v.mean():.{0 if pct else nd}f} ± {v.std():.{0 if pct else nd}f}" if len(v) > 1 else f"{v[0]:.{0 if pct else nd}f}"


def table_main(out):
    out.append("## Table 1 — closed-loop results (100 episodes × 3 seeds, mean ± std over seeds)\n")
    out.append("| row | ID success % | ID final err [m] | ID collided % | OOD 2–4 kg success % | OOD final err [m] | OOD collided % | jump 1→3 kg success % | jump final err [m] |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for row in ["bc_none"] + ROWS:
        rs = [load(row, s) for s in SEEDS]; rs = [r for r in rs if r]
        if not rs: continue
        g = lambda c, k: [r[c][k] for r in rs if c in r]
        out.append(f"| {LABEL[row]} | {ms(g('id','success'),1)} | {ms(g('id','final_err_mean'))} | {ms(g('id','collided'),1)} | "
                   f"{ms(g('ood','success'),1)} | {ms(g('ood','final_err_mean'))} | {ms(g('ood','collided'),1)} | {ms(g('jump','success'),1)} | {ms(g('jump','final_err_mean'))} |")
    out.append("")


def table_bins(out):
    out.append("## Table 2 — OOD success by mass bin (%, mean over seeds)\n")
    bins = None
    lines = []
    for row in ROWS:
        rs = [load(row, s) for s in SEEDS]; rs = [r for r in rs if r and "ood" in r and "by_bin" in r["ood"]]
        if not rs: continue
        bins = list(rs[0]["ood"]["by_bin"].keys())
        lines.append(f"| {LABEL[row]} | " + " | ".join(f"{100*np.mean([r['ood']['by_bin'][b]['success'] for r in rs]):.0f}" for b in bins) + " |")
    if bins:
        out.append("| row | " + " | ".join(f"{b} kg" for b in bins) + " |"); out.append("|---|" + "---|" * len(bins)); out += lines
    out.append("")


def collision_step(d):
    """Per-episode policy-phase step at which the state froze (collision); NaN if the episode never collided."""
    p = d["p"]; col = d["collided"].astype(bool)
    dp = np.linalg.norm(np.diff(p, axis=1), axis=2) < 1e-9          # (N, T-1) frozen transitions
    out = np.full(len(p), np.nan)
    for i in np.where(col)[0]:
        fro = dp[i]
        k = len(fro)
        for j in range(len(fro)):
            if fro[j:].all(): k = j; break
        out[i] = k - WARMUP
    return out


def masked_mhat(d):
    """m̂ trace with everything after the collision set to NaN (a frozen state gives a meaningless window)."""
    mh = d["mhat"].astype(float).copy()
    tc = collision_step(d)
    for i in range(len(mh)):
        if np.isfinite(tc[i]): mh[i, int(tc[i]):] = np.nan
    return mh, tc


def jump_stats(row, seed):
    f = f"{RESULTS}/traj_{row}_s{seed}_jump.npz"
    if not os.path.exists(f): return None
    d = np.load(f)
    if d["mhat"].size == 0: return dict(collided=float(d["collided"].mean()), t_col=np.nan)
    mh, tc = masked_mhat(d); j0 = JUMP_STEP - WARMUP
    seg = mh[:, j0:]
    ok = np.abs(seg - JUMP_TO) < 0.3
    ta = np.full(len(seg), np.nan)
    for i in range(len(seg)):
        c = 0
        for k in range(seg.shape[1]):
            if not np.isfinite(seg[i, k]): break
            c = c + 1 if ok[i, k] else 0
            if c >= 5: ta[i] = k - 4; break
    # last valid m̂ of each episode: the step before its collision, or +11 steps after the jump if it never collided
    last = []
    for i in range(len(mh)):
        if np.isfinite(tc[i]) and tc[i] > j0: last.append(mh[i, int(tc[i]) - 1])
        elif not np.isfinite(tc[i]): last.append(seg[i, min(11, seg.shape[1] - 1)])
    post = tc[np.isfinite(tc) & (tc > j0)] - j0
    return dict(collided=float(d["collided"].mean()), t_col=float(np.median(post)) if len(post) >= 0.5 * len(tc) else np.nan,
                mh_before=float(np.nanmean(mh[:, :j0])), mh_last=float(np.nanmedian(last)) if last else np.nan,
                t_adapt=float(np.nanmedian(ta)) if np.isfinite(ta).any() else np.nan, never=float(np.isnan(ta).mean()))


def table_jump(out):
    out.append("## Table 3 — payload jump 1→3 kg at t = 1.0 s: live z vs stale z (frozen at the jump)\n")
    out.append("Context columns are computed from the trajectory dumps with every post-collision step masked out "
               "(a frozen state gives a meaningless window). 'm̂ at +11' = median m̂ 11 steps (0.55 s) after the jump, "
               "the step at which the z rows hit the obstacle; adaptation = |m̂ − 3| < 0.3 kg for 5 consecutive steps before any collision.\n")
    out.append("| row | success live % | success stale % | final err live [m] | final err stale [m] | collided % | time to collision after jump [steps] | m̂ before jump | m̂ last valid | latent adaptation time [steps, median] | never adapted (before collision) % |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in ROWS:
        live = [load(row, s) for s in SEEDS]; live = [r for r in live if r and "jump" in r]
        stale = [load(row, s, "_stale") for s in SEEDS]; stale = [r for r in stale if r and "jump" in r]
        js = [jump_stats(row, s) for s in SEEDS]; js = [x for x in js if x]
        if not live: continue
        j = [r["jump"] for r in live]
        g = lambda k: [x[k] for x in js if k in x and np.isfinite(x[k])]
        out.append(f"| {LABEL[row]} | {ms([x['success'] for x in j],1)} | {ms([r['jump']['success'] for r in stale],1)} | {ms([x['final_err_mean'] for x in j])} | "
                   f"{ms([r['jump']['final_err_mean'] for r in stale])} | {ms(g('collided'),1)} | {ms(g('t_col'),nd=1)} | {ms(g('mh_before'))} | {ms(g('mh_last'))} | {ms(g('t_adapt'),nd=1)} | {ms(g('never'),1)} |")
    out.append("")


def table_repro(out):
    out.append("## Table 4 — reproduction: diffusion policy vs MSE behaviour cloning (ID masses)\n")
    out.append("| row | success % | collided % | left % | right % | final err [m] |")
    out.append("|---|---|---|---|---|---|")
    for row in ["bc_none", "none", "oracle_film"]:
        rs = [load(row, s) for s in SEEDS]; rs = [r["id"] for r in rs if r and "id" in r]
        if not rs: continue
        out.append(f"| {LABEL[row]} | {ms([r['success'] for r in rs],1)} | {ms([r['collided'] for r in rs],1)} | {ms([r['side_left'] for r in rs],1)} | {ms([r['side_right'] for r in rs],1)} | {ms([r['final_err_mean'] for r in rs])} |")
    out.append("")


def auroc(pos, neg):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg])); n1, n0 = len(pos), len(neg)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def valid_mask(d, start=20):
    """(N, T_POLICY) bool: steps >= start that precede the episode's collision (all of them if it never collided)."""
    tc = collision_step(d); T = d["mhat"].shape[1] if d["mhat"].size else d["z"].shape[1]
    t = np.arange(T)[None, :]
    lim = np.where(np.isfinite(tc), tc, np.inf)[:, None]
    return (t >= start) & (t < lim)


def valid_z(d, start=20):
    mk = valid_mask(d, start); z = d["z"]
    m = np.repeat(d["m0"][:, None], z.shape[1], 1)
    return z[mk], m[mk]


def mhat_episode(d, start=20):
    """Per-episode mean m̂ over valid (pre-collision, settled) steps; episodes without a valid step are dropped."""
    mk = valid_mask(d, start); mh = np.where(mk, d["mhat"], np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); v = np.nanmean(mh, 1)
    ok = np.isfinite(v)
    return d["m0"][ok], v[ok]


def mhat_stats(row, seed, cond):
    f = f"{RESULTS}/traj_{row}_s{seed}_{cond}.npz"
    if not os.path.exists(f): return None
    d = np.load(f)
    if d["mhat"].size == 0: return None
    m, v = mhat_episode(d)
    if len(m) < 5: return None
    return dict(spearman=float(spearmanr(m, v).correlation), slope=float(np.polyfit(m, v, 1)[0]), mae=float(np.abs(v - m).mean()), n=int(len(m)))


def latent(row, seed):
    """z clouds from the ID / OOD evaluation rollouts -> PCA statistics (the z_pca_mass / z_ood_sep protocol)."""
    fi, fo = f"{RESULTS}/traj_{row}_s{seed}_id.npz", f"{RESULTS}/traj_{row}_s{seed}_ood.npz"
    if not (os.path.exists(fi) and os.path.exists(fo)): return None
    di, do = np.load(fi), np.load(fo)
    if di["z"].size == 0: return None
    (zi, mi), (zo, mo) = valid_z(di), valid_z(do)                  # settled steps, post-collision steps dropped
    mean = zi.mean(0); U, S, Vt = np.linalg.svd(zi - mean, full_matrices=False)
    evr = S ** 2 / (S ** 2).sum(); pc1 = Vt[0]
    pi = (zi - mean) @ pc1; po = (zo - mean) @ pc1
    if spearmanr(mi, pi).correlation < 0: pi, po = -pi, -po
    light, heavy = pi[mi < 0.8], pi[mi > 1.7]
    res = dict(evr_pc1=float(evr[0]), id_spearman=float(spearmanr(mi, pi).correlation), id_auc=float(auroc(heavy, light)),
               ood_on_id_spearman=float(spearmanr(mo, po).correlation),
               ood_auc_3_vs_2=float(auroc(po[(mo > 2.75) & (mo < 3.25)], pi[(mi > 1.75)])),
               ood_beyond_heaviest=float((po > np.percentile(heavy, 50)).mean()))
    mo_s = mean; Uo, So, Vto = np.linalg.svd(zo - zo.mean(0), full_matrices=False); poo = (zo - zo.mean(0)) @ Vto[0]
    res["ood_own_spearman"] = float(abs(spearmanr(mo, poo).correlation))
    res["_pi"], res["_mi"], res["_po"], res["_mo"] = pi, mi, po, mo
    return res


def table_latent(out):
    out.append("## Table 5 — what z carries (from the evaluation rollouts, i.e. the policy's own actions in the window)\n")
    out.append("m̂: PICR reads m off its generated inertia (tr H / 2); RMA/Oracle decode the nearest μ_ψ(m). Steps after an episode's collision are dropped "
               "(a frozen state gives a meaningless window); m̂ is the per-episode mean over settled steps (t ≥ 20). PCA fitted on the ID cloud; "
               "'OOD on ID-PC1' asks whether the mass order continues past the trained range (the z_ood_sep protocol).\n")
    out.append("| row | m̂ Spearman ID | m̂ slope ID | m̂ MAE ID [kg] | m̂ Spearman OOD | m̂ slope OOD | m̂ MAE OOD [kg] | PC1 var % | Spearman(PC1, m) ID | AUC light/heavy ID | Spearman OOD on ID-PC1 | AUC 3 kg vs ≥1.75 kg | OOD beyond heaviest ID % |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in ROWS:
        if row == "none": continue
        rs = [load(row, s) for s in SEEDS]; rs = [r for r in rs if r]
        if not rs: continue
        M = {c: [x for x in (mhat_stats(row, s, c) for s in SEEDS) if x] for c in ("id", "ood")}
        g = lambda c, k: [x[k] for x in M[c]]
        L = [latent(row, s) for s in SEEDS]; L = [l for l in L if l]
        gl = lambda k: [l[k] for l in L]
        out.append(f"| {LABEL[row]} | {ms(g('id','spearman'),nd=3)} | {ms(g('id','slope'))} | {ms(g('id','mae'))} | {ms(g('ood','spearman'),nd=3)} | {ms(g('ood','slope'))} | {ms(g('ood','mae'))} | "
                   f"{ms(gl('evr_pc1'),1)} | {ms(gl('id_spearman'),nd=3)} | {ms(gl('id_auc'),nd=3)} | {ms(gl('ood_on_id_spearman'),nd=3)} | {ms(gl('ood_auc_3_vs_2'),nd=3)} | {ms(gl('ood_beyond_heaviest'),1)} |")
    out.append("")


def table_pretrain(out):
    out.append("## Table 0 — context estimators before any policy (held-out excitation windows / on-policy windows)\n")
    out.append("| estimator | 8-step rollout err [cm] | m̂ Spearman ID | m̂ slope ID | m̂ MAE ID | m̂ Spearman OOD 2–4.5 kg | m̂ slope OOD | m̂ MAE OOD |")
    out.append("|---|---|---|---|---|---|---|---|")
    for name, lab in [("picr", "PICR (FiLM-DeLaN + InfoNCE), m̂ = tr H/2"), ("picr_nonce", "PICR, InfoNCE off (selected by the pre-registered rule), m̂ = tr H/2"), ("picr_noz", "DeLaN without z (fixed core)")]:
        fs = sorted(glob.glob(f"{RESULTS}/{name}_s*.json"))
        rs = [json.load(open(f)) for f in fs]
        if not rs: continue
        if name in ("picr", "picr_nonce"):
            out.append(f"| {lab} | {ms([r['val']['h8_cm'] for r in rs])} | {ms([r['val']['mH']['spearman'] for r in rs],nd=3)} | {ms([r['val']['mH']['slope'] for r in rs])} | {ms([r['val']['mH']['mae'] for r in rs])} | "
                       f"{ms([r['ood']['mH']['spearman'] for r in rs],nd=3)} | {ms([r['ood']['mH']['slope'] for r in rs])} | {ms([r['ood']['mH']['mae'] for r in rs])} |")
            out.append(f"| PICR, m̂ = g_y / g (gravity branch) | – | {ms([r['val']['mg']['spearman'] for r in rs],nd=3)} | {ms([r['val']['mg']['slope'] for r in rs])} | {ms([r['val']['mg']['mae'] for r in rs])} | "
                       f"{ms([r['ood']['mg']['spearman'] for r in rs],nd=3)} | {ms([r['ood']['mg']['slope'] for r in rs])} | {ms([r['ood']['mg']['mae'] for r in rs])} |")
        else:
            out.append(f"| {lab} | {ms([r['val']['h8_cm'] for r in rs])} | – | – | – | – | – | – |")
    fs = sorted(glob.glob(f"{RESULTS}/rmareg_s*.json")); rs = [json.load(open(f)) for f in fs]
    if rs:
        out.append(f"| RMA-z frozen regressor (excite windows → m), its own head | – | {ms([r['val']['spearman'] for r in rs],nd=3)} | {ms([r['val']['slope'] for r in rs])} | {ms([r['val']['mae'] for r in rs])} | {ms([r['ood']['spearman'] for r in rs],nd=3)} | {ms([r['ood']['slope'] for r in rs])} | {ms([r['ood']['mae'] for r in rs])} |")
    for inj in ("concat", "film"):
        fs = sorted(glob.glob(f"{RESULTS}/rma_{inj}_s*.json")); rs = [json.load(open(f)) for f in fs]
        if not rs: continue
        out.append(f"| RMA adapter → μ_ψ ({inj} policy), decoded m | – | {ms([r['val']['decoded_spearman'] for r in rs],nd=3)} | {ms([r['val']['decoded_slope'] for r in rs])} | {ms([r['val']['decoded_mae'] for r in rs])} | "
                   f"{ms([r['ood']['decoded_spearman'] for r in rs],nd=3)} | {ms([r['ood']['decoded_slope'] for r in rs])} | {ms([r['ood']['decoded_mae'] for r in rs])} |")
    out.append("")


def table_gates(out):
    out.append("## Gates\n")
    for f, title in [("gates_G0_G1.json", "G0 expert / G1 mass matters (expert with the wrong mass belief)"), ("gates_G2.json", "G2 least-squares identifiability from one 12-transition window")]:
        p = f"{RESULTS}/{f}"
        if os.path.exists(p):
            out.append(f"**{title}**\n"); out.append("```"); out.append(json.dumps(json.load(open(p)), indent=1)); out.append("```\n")


# ------------------------------------------------------------------------------------------------- figures
def fig_mhat():
    fig, axes = plt.subplots(1, 5, figsize=(19, 3.8), sharey=True)
    for ax, row in zip(axes, ["picr_film", "picrnonce_film", "rma_film", "rmareg_film", "oracle_film"]):
        for cond, mk in (("id", "o"), ("ood", "s")):
            f = f"{RESULTS}/traj_{row}_s0_{cond}.npz"
            if not os.path.exists(f): continue
            d = np.load(f)
            if d["mhat"].size == 0: continue
            m0, mh = mhat_episode(d)
            ax.scatter(m0, mh, s=12, marker=mk, alpha=0.7, color=COL[row], label=f"{cond.upper()}")
        ax.plot([0.4, 4.1], [0.4, 4.1], "k--", lw=0.8); ax.axvspan(*M_TRAIN, color="0.92", zorder=0)
        ax.set_title(LABEL[row]); ax.set_xlabel("true m [kg]"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("m̂ from z [kg]"); axes[0].legend()
    fig.suptitle("Mass read from the context, on the policy's own rollouts, pre-collision steps only (shaded: training range)")
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_mhat.png", dpi=150); plt.close(fig)


def fig_success_mass():
    fig, ax = plt.subplots(figsize=(8, 4))
    edges = np.arange(0.5, 4.01, 0.5)
    for row in ROWS:
        ys = []
        for s in SEEDS:
            fi, fo = f"{RESULTS}/traj_{row}_s{s}_id.npz", f"{RESULTS}/traj_{row}_s{s}_ood.npz"
            if not (os.path.exists(fi) and os.path.exists(fo)): continue
            di, do = np.load(fi), np.load(fo)
            m = np.concatenate([di["m0"], do["m0"]]); su = np.concatenate([di["success"], do["success"]])
            ys.append([su[(m >= a) & (m < b)].mean() * 100 for a, b in zip(edges[:-1], edges[1:])])
        if ys:
            ys = np.array(ys); x = 0.5 * (edges[:-1] + edges[1:])
            ax.errorbar(x, ys.mean(0), yerr=ys.std(0), marker="o", ms=4, capsize=2, label=LABEL[row], color=COL[row])
    ax.axvspan(*M_TRAIN, color="0.92", zorder=0); ax.set_xlabel("payload mass [kg]"); ax.set_ylabel("success [%]")
    ax.set_title("Success rate by mass (shaded: training range); mean ± std over 3 seeds"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_success_mass.png", dpi=150); plt.close(fig)


def fig_jump():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    t = (np.arange(T_POLICY) * DT)
    for row in ["picr_film", "picrnonce_film", "rma_film", "rmareg_film", "oracle_film"]:
        f = f"{RESULTS}/traj_{row}_s0_jump.npz"
        if not os.path.exists(f): continue
        d = np.load(f)
        if d["mhat"].size:
            mh, tc = masked_mhat(d)
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    q = np.nanpercentile(mh, [25, 50, 75], axis=0)
            axes[0].plot(t, q[1], color=COL[row], label=LABEL[row]); axes[0].fill_between(t, q[0], q[2], color=COL[row], alpha=0.15)
            if np.isfinite(tc).any() and row == "picrnonce_film":
                axes[0].axvline(np.nanmedian(tc) * DT, color="r", ls="--", lw=0.8)
                axes[0].text(np.nanmedian(tc) * DT + 0.05, 1.1, "collision\n(median)", color="r", fontsize=7)
    for row in ROWS:
        f = f"{RESULTS}/traj_{row}_s0_jump.npz"
        if not os.path.exists(f): continue
        d = np.load(f); err = np.linalg.norm(d["p"][:, WARMUP:WARMUP + T_POLICY] - GOAL, axis=-1)
        axes[1].plot(t, np.median(err, 0), color=COL[row], label=LABEL[row])
    for ax in axes:
        ax.axvline((JUMP_STEP - WARMUP) * DT, color="k", ls=":", lw=1); ax.grid(alpha=0.3); ax.set_xlabel("time in policy phase [s]")
    axes[0].axhline(JUMP_FROM, color="0.5", lw=0.6); axes[0].axhline(JUMP_TO, color="0.5", lw=0.6)
    axes[0].set_ylabel("m̂ [kg] (median, IQR)"); axes[0].set_title("Context after the 1→3 kg jump (masked after collision)"); axes[0].legend(fontsize=7)
    axes[1].set_ylabel("distance to goal [m] (median)"); axes[1].set_title("Behaviour after the jump"); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_jump.png", dpi=150); plt.close(fig)


def fig_modes():
    rows = [("bc_none", "MSE-BC"), ("none", "Diffusion policy (state only)"), ("oracle_film", "Diffusion policy + Oracle m (FiLM)")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True)
    for ax, (row, title) in zip(axes, rows):
        f = f"{RESULTS}/traj_{row}_s0_id.npz"
        if not os.path.exists(f): ax.set_title(title + " (missing)"); continue
        d = np.load(f)
        for i in range(min(60, len(d["p"]))):
            ax.plot(d["p"][i, :, 0], d["p"][i, :, 1], lw=0.6, alpha=0.6, color=("#d62728" if d["collided"][i] else ("#2ca02c" if d["success"][i] else "#1f77b4")))
        ax.add_patch(plt.Circle(OBS_C, OBS_R, color="k", alpha=0.3)); ax.plot(*GOAL, "k*", ms=10)
        ax.set_title(f"{title}\nsuccess {100*d['success'].mean():.0f} %, collided {100*d['collided'].mean():.0f} %, L/R {100*(d['side']==-1).mean():.0f}/{100*(d['side']==1).mean():.0f}", fontsize=9)
        ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.8, 2.6); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    fig.suptitle("ID masses, 60 episodes each (green success, blue miss, red collision)")
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_modes.png", dpi=150); plt.close(fig)


def fig_pca():
    fig, axes = plt.subplots(1, 4, figsize=(19, 3.8))
    for ax, row in zip(axes, ["picr_film", "picrnonce_film", "rma_film", "rmareg_film"]):
        L = latent(row, 0)
        if not L: ax.set_title(LABEL[row] + " (missing)"); continue
        ax.scatter(L["_mi"], L["_pi"], s=3, alpha=0.3, color=COL[row], label="ID windows")
        ax.scatter(L["_mo"], L["_po"], s=3, alpha=0.3, color="#E6550D", label="OOD windows on ID-PC1")
        ax.axvspan(*M_TRAIN, color="0.92", zorder=0); ax.set_xlabel("true m [kg]"); ax.set_ylabel("PC1 of z (ID fit)")
        ax.set_title(f"{LABEL[row]}: ρ_ID {L['id_spearman']:.2f}, ρ_OOD on ID-PC1 {L['ood_on_id_spearman']:.2f}", fontsize=9); ax.legend(fontsize=7, markerscale=4); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_pca.png", dpi=150); plt.close(fig)


FIG = dict(mhat=fig_mhat, success_mass=fig_success_mass, jump=fig_jump, modes=fig_modes, pca=fig_pca)


def main(argv=None):
    """python3 analysis.py              -> results/tables.md + every figure in figs/
       python3 analysis.py --tables     -> results/tables.md only
       python3 analysis.py --fig NAME   -> figs/fig_NAME.png only (NAME: mhat success_mass jump modes pca)"""
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if "--fig" in argv:
        name = argv[argv.index("--fig") + 1]
        FIG[name](); print(f"wrote {FIGS}/fig_{name}.png"); return
    out = [f"# Results — Physics-grounded context for diffusion policies under unseen payload mass\n", f"Generated by analysis.py.\n"]
    table_gates(out); table_pretrain(out); table_main(out); table_bins(out); table_jump(out); table_repro(out); table_latent(out)
    open(f"{RESULTS}/tables.md", "w").write("\n".join(out))
    if "--tables" not in argv:
        for f in FIG.values():
            try: f()
            except Exception as e: print("figure failed:", f.__name__, repr(e))
    print("\n".join(out))


if __name__ == "__main__":
    main()
