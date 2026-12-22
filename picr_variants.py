"""Table of every PICR pretraining variant + the pre-registered choice (mean ID val 8-step error, 5 % tie -> default)."""
import glob, json, re
import numpy as np
from common import *

VARS = {"": "default: FiLM limit 1.0, T 1.0, InfoNCE 0.1", "_l03T3": "FiLM limit 0.3, T 3.0 (Franka paper gate)", "_l1T3": "FiLM limit 1.0, T 3.0", "_nonce": "InfoNCE off (rollout + KL only)"}


def main():
    rows, means = [], {}
    for tag, lab in VARS.items():
        fs = sorted(glob.glob(f"{RESULTS}/picr{tag}_s[0-9].json"))
        if not fs: continue
        rs = [json.load(open(f)) for f in fs]
        h8 = [r["val"]["h8_cm"] for r in rs]; means[tag] = float(np.mean(h8))
        f = lambda k, sub, key: [r[k][sub][key] for r in rs]
        rows.append(f"| {lab} | {len(rs)} | {np.mean(h8):.3f} ± {np.std(h8):.3f} | {np.mean(f('val','mH','spearman')):.3f} | {np.mean(f('val','mH','mae')):.3f} | "
                    + " / ".join(f"{x:+.2f}" for x in f('ood','mH','slope')) + " | " + " / ".join(f"{x:+.2f}" for x in f('ood','mH','spearman')) + f" | {np.mean(f('ood','mH','mae')):.2f} | "
                    + " / ".join(f"{x:+.2f}" for x in f('ood','mg','slope')) + " |")
    out = ["## PICR pretraining variants (excite.npz; val = held-out ID windows; OOD = excite_ood 2–4.5 kg). Per-seed OOD values are listed s0 / s1 / s2.\n",
           "| variant | seeds | val 8-step err [cm] | m̂_H Spearman ID | m̂_H MAE ID [kg] | m̂_H slope OOD (per seed) | m̂_H Spearman OOD (per seed) | m̂_H MAE OOD [kg] | m̂_g slope OOD (per seed) |",
           "|---|---|---|---|---|---|---|---|---|"] + rows
    if means:
        best = min(means, key=means.get); d = means.get("", np.inf)
        choice = "" if (best == "" or (d - means[best]) / d < 0.05) else best
        out.append(f"\n**Selection (pre-registered rule):** best mean ID error = `{VARS[best]}` ({means[best]:.3f} cm) vs default {d:.3f} cm → "
                   + ("tie within 5 %, **default kept**." if choice == "" else f"**{VARS[choice]} selected**."))
        json.dump(dict(choice_tag=choice, means=means), open(f"{RESULTS}/picr_variant_choice.json", "w"), indent=1)
    s = "\n".join(out); open(f"{RESULTS}/picr_variants.md", "w").write(s); print(s)


if __name__ == "__main__":
    main()
