"""Gates G0/G1 and the 1,000 expert demonstrations, all through expert.run_episode in a pool."""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from common import *
import expert


def run(jobs, procs=28):
    with Pool(procs) as pool:
        return pool.map(expert.run_episode, jobs, chunksize=4)


def summarize(rs):
    return dict(n=len(rs), success=float(np.mean([r["success"] for r in rs])),
                success_loose=float(np.mean([r["success_loose"] for r in rs])),
                final_err_mean=float(np.mean([r["final_err"] for r in rs])),
                final_err_median=float(np.median([r["final_err"] for r in rs])),
                collided=float(np.mean([r["collided"] for r in rs])),
                side_left=float(np.mean([r["side"] == -1 for r in rs])),
                side_match=float(np.mean([r["side"] == r["side_req"] for r in rs])),
                fails=int(np.sum([r["fails"] for r in rs])),
                u_sat=float(np.mean([r["u_sat"] for r in rs])))


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(123)
    gates = {}
    # G0: expert on ID and OOD masses
    for name, lo, hi in [("G0_id", *M_TRAIN), ("G0_ood", *M_OOD)]:
        jobs = [(10_000 + i, float(rng.uniform(lo, hi)), None, int(rng.choice([-1, 1]))) for i in range(100)]
        jobs = [(s, m, m, sd) for s, m, _, sd in jobs]
        gates[name] = summarize(run(jobs)); print(name, gates[name], f"{time.time()-t0:.0f}s", flush=True)
    # G1: the expert believes the wrong mass
    for name, m_true, m_bel in [("G1_true3_believe1", 3.0, 1.0), ("G1_true0.5_believe2", 0.5, 2.0),
                                ("G1_true2_believe1.25", 2.0, 1.25), ("G1_true0.5_believe1.25", 0.5, 1.25)]:
        jobs = [(20_000 + i, m_true, m_bel, int(rng.choice([-1, 1]))) for i in range(100)]
        gates[name] = summarize(run(jobs)); print(name, gates[name], f"{time.time()-t0:.0f}s", flush=True)
    sfx = os.environ.get("DEMOS_SUFFIX", "")
    json.dump(gates, open(f"{RESULTS}/gates_G0_G1{sfx}.json", "w"), indent=1)
    # demonstrations
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    jobs = [(i, float(rng.uniform(*M_TRAIN)), None, int(rng.choice([-1, 1]))) for i in range(n)]
    jobs = [(s, m, m, sd) for s, m, _, sd in jobs]
    rs = run(jobs)
    summ = summarize(rs); print("demos", summ, f"{time.time()-t0:.0f}s", flush=True)
    suffix = os.environ.get("DEMOS_SUFFIX", "")
    np.savez_compressed(f"{DATA}/demos{suffix}.npz",
                        p=np.stack([r["p"] for r in rs]), v=np.stack([r["v"] for r in rs]),
                        u=np.stack([r["u"] for r in rs]), obs=np.stack([r["obs"] for r in rs]),
                        m=np.array([r["m"] for r in rs], np.float32), side=np.array([r["side"] for r in rs]),
                        success=np.array([r["success"] for r in rs]), seed=np.array([r["seed"] for r in rs]))
    json.dump(summ, open(f"{RESULTS}/demos{suffix}_summary.json", "w"), indent=1)
