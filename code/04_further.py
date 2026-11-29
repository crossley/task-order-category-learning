"""Further analyses: errors near the category boundary, carryover of responses
between tasks, and the difference in difficulty between the 2RB and II tasks.

Outputs (results/):
  boundary_errors.csv       errors on boundary vs other II stimuli before criterion:
                            participants, simulated learners, and the same labels
                            applied to the 1RB and 2RB tasks (Generalisation Within a Task)
  boundary_calibration.csv  calibration of the simulated learners
  carryover_first_cycle.csv proportion of responses in the first 16 trials of a task
                            that matched the previous task's correct key (Carryover)
  key_agreement.csv         proportion of stimuli keeping their correct key, by task pair
  task_difficulty.csv       predicted median trials to criterion, 2RB vs II (Results)
"""

import logging
import re

import common as c  # first: sets the PyTensor flags before PyMC is imported  # noqa: I001

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

SEED_BOUNDARY = 20261117
SEED_CARRYOVER = 20261115
LOGIT_SD = 1.5
N_SIM = 200
SLIP = 0.02
SIM_RULE = "3d_majority_f01_f11_f21"


# ------------------------------------------------------------------ errors near the boundary
def boundary_items(rule):
    """1 for the 12 II stimuli on which only two of the three relevant features favour their category."""
    terms = re.findall(r"f(\d)(\d)", rule.replace("3d_majority_", ""))
    agree = sum((c.STIM[:, int(f)] == int(v)).astype(int) for f, v in terms)
    return np.isin(agree, [1, 2]).astype(int)


def real_records(long, recs):
    ii_rule = {r["participant"]: r["rule"] for r in recs if r["task"] == "II"}
    out = []
    for r, rec in zip(long.itertuples(), recs):
        truth = c.PRED[c.IDX[rec["rule"]]]
        out.append({"source": "participants", "participant": r.participant, "task": r.task, "learner": r.event,
                    "stims": rec["stims"], "err": (rec["resps"] != truth[rec["stims"]]).astype(int),
                    "boundary": boundary_items(ii_rule[r.participant])})
    return out


def memoriser_policy(rng, truth, p):
    """Learns each stimulus separately: guesses until its K-th presentation, K ~ Geometric(p)."""
    p = min(1.0, p * np.exp(rng.normal(0, 1)))
    K = rng.geometric(p, size=16)
    seen = np.zeros(16, int)

    def pol(t, s):
        seen[s] += 1
        if seen[s] > K[s]:
            return int(truth[s]) ^ int(rng.random() < SLIP)
        return int(rng.random() < 0.5)
    return pol


def graded_policy(rng, truth, tau_med, ev_abs):
    """Accuracy grows with distance from the boundary (|evidence| 1 or 3) and with practice."""
    tau = tau_med * np.exp(rng.normal(0, 1))

    def pol(t, s):
        beta = 4.0 * (1 - np.exp(-t / tau))
        pc = SLIP / 2 + (1 - SLIP) / (1 + np.exp(-beta * ev_abs[s]))
        return int(truth[s]) ^ int(rng.random() > pc)
    return pol


def simulated(kind, par, n, rng):
    truth = c.PRED[c.IDX[SIM_RULE]]
    boundary = boundary_items(SIM_RULE)
    ev_abs = np.where(boundary == 1, 1, 3)
    out = []
    for i in range(n):
        pol = memoriser_policy(rng, truth, par) if kind == "memoriser" else graded_policy(rng, truth, par, ev_abs)
        stims, resps, learned = c.simulate(rng, truth, pol)
        out.append({"source": f"simulated {kind}", "participant": f"{kind}{i}", "task": "II", "learner": int(learned),
                    "stims": stims, "err": (resps != truth[stims]).astype(int), "boundary": boundary})
    return out


def calibrate(real, rng):
    """Learning rate of each simulated learner matched to the II proportion of learners and mean trials."""
    ii = [r for r in real if r["task"] == "II"]
    target = np.array([np.mean([r["learner"] for r in ii]), np.mean([len(r["err"]) for r in ii]) / 160])
    rows = []
    for kind, grid in (("memoriser", [0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25]),
                       ("graded", [40, 80, 120, 160, 200, 250, 300, 400, 500, 650, 800])):
        for par in grid:
            ag = simulated(kind, par, 300, rng)
            s = np.array([np.mean([a["learner"] for a in ag]), np.mean([len(a["err"]) for a in ag]) / 160])
            rows.append({"kind": kind, "par": par, "p_learner": s[0], "mean_trials": s[1] * 160,
                         "loss": float(((s - target) ** 2).sum())})
    cal = pd.DataFrame(rows)
    return cal, cal.loc[cal.groupby("kind").loss.idxmin()].set_index("kind").par.to_dict()


def by_item_type(recs):
    """Errors on boundary and other stimuli, before the final 12-trial criterion run."""
    rows = []
    for r in recs:
        n = len(r["err"])
        m = np.arange(n) < n - 12 if r["learner"] else np.ones(n, bool)
        typ = r["boundary"][r["stims"][m]]
        for t, lab in ((0, "prototype"), (1, "boundary")):
            rows.append({"source": r["source"], "participant": r["participant"], "task": r["task"],
                         "item_type": lab, "n_trials": int((typ == t).sum()), "n_errors": int(r["err"][m][typ == t].sum())})
    return pd.DataFrame(rows)


def fit_boundary(df, seed):
    """Hierarchical logistic regression of errors on boundary (random intercepts and slopes;
    intercepts only if the slopes model samples poorly)."""
    df = df[df.n_trials > 0]
    pid = pd.factorize(df.participant)[0]
    P = int(pid.max() + 1)
    x = (df.item_type == "boundary").to_numpy(float)
    for slopes in (True, False):
        with pm.Model():
            a = pm.Normal("a", 0, LOGIT_SD)
            b = pm.Normal("b", 0, LOGIT_SD)
            su = pm.HalfNormal("sd_u", 1.0)
            eta = a + b * x + su * pm.Normal("zu", 0, 1, shape=P)[pid]
            if slopes:
                sv = pm.HalfNormal("sd_v", 1.0)
                eta = eta + sv * pm.Normal("zv", 0, 1, shape=P)[pid] * x
            pm.Binomial("y", n=df.n_trials.to_numpy(), logit_p=eta, observed=df.n_errors.to_numpy())
            idata = pm.sample(1000, tune=1500, chains=4, cores=4, target_accept=0.95, random_seed=seed,
                              progressbar=False)
        s = az.summary(idata, var_names=["a", "b", "sd_u"] + (["sd_v"] if slopes else []), kind="diagnostics")
        div = int(idata.sample_stats.diverging.values.sum())
        if (div == 0 and s.r_hat.max() <= 1.01 and s.ess_bulk.min() >= 400) or not slopes:
            break
    bd, ad = idata.posterior.b.values.ravel(), idata.posterior.a.values.ravel()
    inv = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    q = lambda v: np.quantile(v, [0.5, 0.025, 0.975])  # noqa: E731
    o, ep, eb = np.exp(q(bd)), q(inv(ad)), q(inv(ad + bd))
    return {"n_participants": P, "random_slopes": slopes, "odds_ratio": o[0], "or_2.5": o[1], "or_97.5": o[2],
            "p_or_gt_1": float((bd > 0).mean()), "error_rate_other": ep[0], "error_rate_boundary": eb[0],
            "divergences": div, "max_r_hat": float(s.r_hat.max())}


def boundary_errors(long, recs):
    rng = np.random.default_rng(SEED_BOUNDARY)
    real = real_records(long, recs)
    cal, best = calibrate(real, rng)
    cal.to_csv(c.RESULTS / "boundary_calibration.csv", index=False)
    tab = by_item_type(real + simulated("memoriser", best["memoriser"], N_SIM, rng)
                       + simulated("graded", best["graded"], N_SIM, rng))
    jobs = [("participants", "II", SEED_BOUNDARY + 1), ("simulated memoriser", "II", SEED_BOUNDARY + 3),
            ("simulated graded", "II", SEED_BOUNDARY + 5), ("participants", "2RB", SEED_BOUNDARY + 11),
            ("participants", "1RB", SEED_BOUNDARY + 13)]
    rows = []
    for source, task, seed in jobs:
        res = fit_boundary(tab[(tab.source == source) & (tab.task == task)], seed)
        rows.append({"source": source, "task": task, **res})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ carryover
def carryover(long, recs):
    keys = {(r["participant"], r["task"]): c.PRED[c.IDX[r["rule"]]].astype(int) for r in recs}
    stims = {(r["participant"], r["task"]): (r["stims"], r["resps"]) for r in recs}
    agree, fc = [], []
    for r in long[long.position >= 2].itertuples():
        prev_task = c.seq(r.order)[r.position - 2]
        prev, cur = keys[(r.participant, prev_task)], keys[(r.participant, r.task)]
        agree.append({"pair": f"{prev_task}->{r.task}", "agreement": float(np.mean(cur == prev))})
        s, resp = stims[(r.participant, r.task)]
        for st, rp in zip(s[:16], resp[:16]):
            fc.append({"participant": r.participant, "match_prev": int(rp == prev[st])})
    agree = pd.DataFrame(agree).groupby("pair").agreement.agg(["size", "mean", "min", "max"]).reset_index()
    agree.to_csv(c.RESULTS / "key_agreement.csv", index=False)
    print(agree.round(3).to_string(index=False))

    fc = pd.DataFrame(fc)
    pids = sorted(fc.participant.unique())
    pidx = fc.participant.map({p: i for i, p in enumerate(pids)}).to_numpy()
    with pm.Model(coords={"participant": pids}):
        mu = pm.Normal("mu", 0, 1.5)
        sd = pm.HalfNormal("sigma_participant", 1.0)
        z = pm.Normal("z", 0, 1, dims="participant")
        pm.Bernoulli("y", logit_p=mu + sd * z[pidx], observed=fc.match_prev.to_numpy())
        idata = pm.sample(2000, tune=2000, chains=4, cores=4, target_accept=0.95, random_seed=SEED_CARRYOVER,
                          progressbar=False)
    p = 1 / (1 + np.exp(-idata.posterior["mu"].values.ravel()))
    s = az.summary(idata, var_names=["mu", "sigma_participant"], kind="diagnostics")
    out = pd.DataFrame([{"n_trials": len(fc), "p_match_typical_participant": np.median(p),
                         "lo": np.quantile(p, .025), "hi": np.quantile(p, .975), "p_gt_0.5": np.mean(p > .5),
                         "max_r_hat": s.r_hat.max(), "divergences": int(idata.sample_stats.diverging.values.sum())}])
    out.to_csv(c.RESULTS / "carryover_first_cycle.csv", index=False)
    print(out.round(3).to_string(index=False))


# ------------------------------------------------------------------ task difficulty
def task_difficulty():
    """Predicted median trials to criterion for a typical participant (u = 0), per order and
    draw: 11 + (ln 2 exp(-gamma))^(1/k) / lambda, counted as 160 if it exceeds 160, then
    averaged over orders (all six, or the two in which the task came first)."""
    idata = az.from_netcdf(c.RESULTS / "fits" / "main.nc")
    post = idata.posterior
    S = post.sizes["chain"] * post.sizes["draw"]
    log_lam, k = post["log_lam"].values.reshape(S, 3), post["k"].values.reshape(S, 3)
    med = {}
    for ti, t in enumerate(c.TASKS):
        for o, gam in c.order_effects(idata, t).items():
            med[t, o] = np.minimum(11 + (np.log(2) * np.exp(-gam)) ** (1 / k[:, ti]) / np.exp(log_lam[:, ti]), 160.0)
    rows = []
    for subset in ("all orders", "task first"):
        m = {t: np.mean([med[t, o] for o in c.ORDERS if subset == "all orders" or c.seq(o)[0] == t], axis=0)
             for t in c.TASKS}
        for t, x in list(m.items()) + [("2RB - II", m["2RB"] - m["II"])]:
            rows.append({"orders": subset, "task": t, "median_trials": np.median(x), "lo": np.quantile(x, .025),
                         "hi": np.quantile(x, .975),
                         "p_2RB_faster": float(np.mean(m["2RB"] < m["II"])) if t == "2RB - II" else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(c.RESULTS / "task_difficulty.csv", index=False)
    print(out.round(3).to_string(index=False))


def main():
    logging.getLogger("pymc").setLevel(logging.ERROR)
    pd.set_option("display.width", 200)
    long = c.load_long()
    recs = c.trial_records(long)
    task_difficulty()
    carryover(long, recs)
    boundary_errors(long, recs).to_csv(c.RESULTS / "boundary_errors.csv", index=False)


if __name__ == "__main__":
    main()
