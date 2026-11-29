"""Shared settings, data loading and model code for the analysis scripts.

Survival time: the learning criterion (12 consecutive correct responses)
cannot be met before trial 12, so every survival model uses t* = trial - 11.
Criterion at trial 12 is t* = 1 and the 160-trial limit is t* = 149. The one
record with no time at risk (a 1RB task that stopped after 7 trials) is
dropped from the survival models.
"""

import math
import os
import re
from itertools import combinations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
STIM_DIR = FIGURES / "stimuli"
SUPP_DIR = RESULTS / "supplement_tables"
CACHE = RESULTS / ".cache"
for _d in (RESULTS, FIGURES, SUPP_DIR, CACHE):
    _d.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE))
# PyTensor compiles the model graphs with Numba (no C compiler needed). The
# reported fits were run with this backend.
os.environ["PYTENSOR_FLAGS"] = f"base_compiledir={CACHE / 'pytensor'},cxx=,mode=NUMBA"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# ------------------------------------------------------------------ design
TASKS = ["1RB", "2RB", "II"]
ORDERS = ["1RB-2RB-II", "1RB-II-2RB", "2RB-1RB-II", "2RB-II-1RB", "II-1RB-2RB", "II-2RB-1RB"]
CRITERION = 12
MAX_TRIALS = 160
TIME_OFFSET = CRITERION - 1


def seq(order):
    return order.split("-")


def label(order):
    """Display label of an order, e.g. 1RB–2RB–II."""
    return order.replace("-", "–")


# ------------------------------------------------------------------ settings
SAMPLER = dict(draws=2000, tune=2000, chains=4, target_accept=0.95)
SEED_MAIN = 20261105          # main model; the wider-prior refit uses the same seed
SEED_NOFRAILTY = 20261107
SEED_NO1D = 20261205
SEED_AGREE, SEED_EXPO_TOTAL, SEED_EXPO_PREV = 20261504, 20261505, 20261506
PRIOR_BETA_SD = 1.0
PRIOR_BETA_SD_WIDE = 2.5
PRIOR_K = (0.0, 0.5)                                   # LogNormal
PRIOR_LOG_LAM = (math.log(1 / (80 - TIME_OFFSET)), 1.5)  # Normal, log(1/69)
PRIOR_FRAILTY_SD = 1.0                                 # HalfNormal

# Colours: one hue family per task (dark, light); dark grey for "No prior task".
FAMILY = {"1RB": ("#B2182B", "#E8606E"), "2RB": ("#2166AC", "#67A9CF"), "II": ("#1B7837", "#7FBF7B")}
DARK_GREY = "#333333"
BELOW_COLOR, ABOVE_COLOR, INK, REF_LINE = "#BDBDBD", "#555555", "#202020", "#000000"
CM = 1 / 2.54
FULL_WIDTH = 17 * CM


# ------------------------------------------------------------------ data
def raw_files():
    return sorted(RAW_DIR.glob("*.csv"))


def load_long():
    """Analysis dataset: one row per participant x task (trials on the original scale)."""
    return pd.read_csv(RESULTS / "analysis_data.csv")


def to_model_time(long):
    """Shift to t* = trial - 11 and drop records with no time at risk."""
    out = long.copy()
    out["trials_to_criterion"] = out["trials_to_criterion"] - TIME_OFFSET
    return out[out.trials_to_criterion > 0].reset_index(drop=True)


def load_survival():
    return to_model_time(load_long())


# ------------------------------------------------------------------ rules
STIM = np.array(list(product([0, 1], repeat=4)))  # 16 stimuli x 4 binary features (f0..f3)


def _rules():
    """The 100 deterministic rules: (name, kind, response 1 = key f for each stimulus)."""
    F = [STIM[:, i] for i in range(4)]
    m = []
    for f in range(4):
        for v in (0, 1):
            m.append((f"1d_f{f}_eq_{v}", "1d_rule", F[f] == v))
    for f1, f2 in combinations(range(4), 2):
        for v1, v2 in product((0, 1), repeat=2):
            m.append((f"2d_conjunction_f{f1}{v1}_f{f2}{v2}", "2d_conjunction", (F[f1] == v1) & (F[f2] == v2)))
            m.append((f"2d_disjunction_f{f1}{v1}_f{f2}{v2}", "2d_disjunction", (F[f1] == v1) | (F[f2] == v2)))
        m.append((f"2d_biconditional_equal_f{f1}_f{f2}", "2d_biconditional", F[f1] == F[f2]))
        m.append((f"2d_biconditional_unequal_f{f1}_f{f2}", "2d_biconditional", F[f1] != F[f2]))
    for trip in combinations(range(4), 3):
        for vals in product((0, 1), repeat=3):
            name = "3d_majority_" + "_".join(f"f{f}{v}" for f, v in zip(trip, vals))
            m.append((name, "3d_majority", sum((F[f] == v).astype(int) for f, v in zip(trip, vals)) >= 2))
    return [x[0] for x in m], [x[1] for x in m], np.array([x[2] for x in m], dtype=np.int8)


RULE_NAMES, RULE_KINDS, PRED = _rules()
IDX = {n: i for i, n in enumerate(RULE_NAMES)}
TASK_KIND = {"1RB": "1d_rule", "2RB": "2d_biconditional", "II": "3d_majority"}


def rule_features(rule):
    return sorted({int(x) for x in re.findall(r"f(\d)", rule)})


def stimulus_index(image):
    """Image file 'n.bmp' -> stimulus index n - 1 (its bits are the four features)."""
    n = int(str(image).split(".")[0])
    assert 1 <= n <= 16, image
    return n - 1


def task_trials(raw, task):
    return raw[raw["experiment.condition"] == task].sort_values("trialscondition.thisN")


def trial_records(long):
    """Per participant x task (in the order of `long`): stimuli, responses (1 = 'f'), category rule.

    The category rule is the one rule of the task's kind that agrees with the key
    scored correct on every trial."""
    raws, recs = {}, []
    for r in long.itertuples():
        if r.participant not in raws:
            raws[r.participant] = pd.read_csv(RAW_DIR / f"{r.participant}.csv")
        tdf = task_trials(raws[r.participant], r.task)
        stims = np.array([stimulus_index(im) for im in tdf.image])
        keys = tdf["response.keys"].astype(str).to_numpy()
        assert np.isin(keys, ["f", "j"]).all()
        resps = (keys == "f").astype(np.int8)
        correct_f = np.where(tdf.correct.to_numpy().astype(int) == 1, resps, 1 - resps)
        ok = [i for i, n in enumerate(RULE_NAMES) if RULE_KINDS[i] == TASK_KIND[r.task]
              and np.array_equal(PRED[i, stims], correct_f)]
        assert len(ok) == 1, (r.participant, r.task)
        recs.append({"participant": r.participant, "task": r.task, "stims": stims, "resps": resps,
                     "rule": RULE_NAMES[ok[0]]})
    return recs


def simulate(rng, truth, policy):
    """Shuffled blocks of the 16 stimuli until 12 consecutive correct or 160 trials.

    policy(t, s) -> response (0/1) on trial t (1-based) to stimulus s."""
    stims, resps = [], []
    streak = t = 0
    while t < MAX_TRIALS:
        for s in rng.permutation(16):
            t += 1
            r = policy(t, s)
            stims.append(s)
            resps.append(r)
            streak = streak + 1 if r == truth[s] else 0
            if streak >= CRITERION:
                return np.array(stims), np.array(resps), True
            if t >= MAX_TRIALS:
                break
    return np.array(stims), np.array(resps), False


# ------------------------------------------------------------------ survival model
def weibull_ph_loglik(m, time, event, log_lam, k, lin):
    """Weibull PH log-likelihood per record: S(t) = exp(-(lam t)^k exp(lin)). m = numpy or pm.math."""
    log_t = m.log(time)
    log_cum = k * (log_lam + log_t) + lin
    log_haz = m.log(k) + k * log_lam + (k - 1) * log_t + lin
    return event * log_haz - m.exp(log_cum)


def reference_order(task):
    """Reference order for a task: the first order that begins with it."""
    return next(o for o in ORDERS if seq(o)[0] == task)


def prepare(data):
    """Model inputs; one order effect per task and non-reference order (15 columns)."""
    pids = sorted(data.participant.astype(str).unique())
    task = data.task.map({t: i for i, t in enumerate(TASKS)}).to_numpy(int)
    cols, names = [], []
    for ti, t in enumerate(TASKS):
        for o in ORDERS:
            if o != reference_order(t):
                cols.append((task == ti) & (data.order.to_numpy() == o))
                names.append(f"{t}:{o}")
    return {"time": data.trials_to_criterion.to_numpy(float), "event": data.event.to_numpy(float),
            "task": task, "pids": pids,
            "participant": data.participant.astype(str).map({p: i for i, p in enumerate(pids)}).to_numpy(int),
            "X": np.column_stack(cols).astype(float), "names": names}


def add_columns(d, extra):
    """Model inputs with extra covariate columns {name: values}."""
    return {**d, "X": np.column_stack([d["X"]] + list(extra.values())), "names": d["names"] + list(extra)}


def build_model(d, frailty=True, beta_sd=PRIOR_BETA_SD):
    import pymc as pm
    with pm.Model(coords={"task": TASKS, "coef": d["names"], "participant": d["pids"]}) as model:
        t_data = pm.Data("time", d["time"])
        e_data = pm.Data("event", d["event"])
        log_lam = pm.Normal("log_lam", *PRIOR_LOG_LAM, dims="task")
        k = pm.LogNormal("k", *PRIOR_K, dims="task")
        beta = pm.Normal("beta", 0.0, beta_sd, dims="coef")
        lin = pm.math.dot(d["X"], beta)
        if frailty:
            sigma = pm.HalfNormal("sigma_frailty", PRIOR_FRAILTY_SD)
            z = pm.Normal("z", 0.0, 1.0, dims="participant")
            lin = lin + sigma * z[d["participant"]]
        ll = weibull_ph_loglik(pm.math, t_data, e_data, log_lam[d["task"]], k[d["task"]], lin)
        pm.Potential("likelihood", ll.sum())
    return model


def sample(model, seed):
    import pymc as pm
    with model:
        return pm.sample(draws=SAMPLER["draws"], tune=SAMPLER["tune"], chains=SAMPLER["chains"],
                         cores=SAMPLER["chains"], target_accept=SAMPLER["target_accept"], random_seed=seed,
                         progressbar=False, init="jitter+adapt_diag")


def add_loglik(idata, d, frailty, n_quad=30):
    """Participant-level log-likelihood for LOO; the participant effect is integrated out
    by Gauss-Hermite quadrature."""
    import xarray as xr
    from scipy.special import logsumexp, roots_hermitenorm
    post = idata.posterior
    C, D = post.sizes["chain"], post.sizes["draw"]
    S = C * D
    log_lam = post["log_lam"].values.reshape(S, 3)
    k = post["k"].values.reshape(S, 3)
    eta = post["beta"].values.reshape(S, -1) @ d["X"].T
    ti, t, e = d["task"], d["time"], d["event"]
    log_cum = k[:, ti] * (log_lam[:, ti] + np.log(t)) + eta
    log_haz = np.log(k[:, ti]) + k[:, ti] * log_lam[:, ti] + (k[:, ti] - 1) * np.log(t) + eta
    P = len(d["pids"])
    out = np.empty((S, P))
    if frailty:
        nodes, weights = roots_hermitenorm(n_quad)
        log_w = np.log(weights) - 0.5 * math.log(2 * math.pi)
        sigma = post["sigma_frailty"].values.reshape(S)
    for p in range(P):
        idx = np.flatnonzero(d["participant"] == p)
        ev = (e[idx] * log_haz[:, idx]).sum(1)
        cum = np.exp(log_cum[:, idx]).sum(1)
        if frailty:
            u = sigma[:, None] * nodes[None, :]
            out[:, p] = logsumexp(ev[:, None] + e[idx].sum() * u - cum[:, None] * np.exp(u) + log_w[None, :], axis=1)
        else:
            out[:, p] = ev - cum
    idata.add_groups({"log_likelihood": xr.Dataset({"survival": xr.DataArray(
        out.reshape(C, D, P), dims=("chain", "draw", "participant_loo"),
        coords={"chain": post.chain.values, "draw": post.draw.values, "participant_loo": d["pids"]})})})


def diagnostics(idata, frailty=True):
    import arviz as az
    s = az.summary(idata, var_names=["log_lam", "k", "beta"] + (["sigma_frailty"] if frailty else []),
                   kind="diagnostics")
    return {"max_r_hat": float(s.r_hat.max()), "min_ess_bulk": float(s.ess_bulk.min()),
            "min_ess_tail": float(s.ess_tail.min()), "divergences": int(idata.sample_stats.diverging.values.sum())}


# ------------------------------------------------------------------ comparisons between orders
def groups(task):
    """The five groups for a task, in table and figure order: [(label, colour, orders)].

    The two orders that begin with the task are combined as "No prior task". The
    others follow: Y-T-Z, Z-T-Y, Z-Y-T, Y-Z-T for other tasks Y, Z (in the order 1RB, 2RB, II)."""
    y, z = [t for t in TASKS if t != task]
    by_history = {}
    for o in ORDERS:
        s = seq(o)
        by_history.setdefault(tuple(s[:s.index(task)]), []).append(o)
    spec = [((), DARK_GREY), ((y,), FAMILY[y][0]), ((z,), FAMILY[z][0]), ((z, y), FAMILY[y][1]),
            ((y, z), FAMILY[z][1])]
    return [("No prior task" if not h else label(by_history[h][0]), col, by_history[h]) for h, col in spec]


def order_effects(idata, task):
    """{order: posterior draws of its effect on the task} (reference order = 0)."""
    beta = idata.posterior["beta"]
    coefs = [str(c) for c in beta.coef.values]
    n = beta.sizes["chain"] * beta.sizes["draw"]
    return {o: (beta.sel(coef=f"{task}:{o}").values.ravel() if f"{task}:{o}" in coefs else np.zeros(n))
            for o in ORDERS}


def group_contrasts(idata, task):
    """Ten pairwise contrasts among the five groups: (table, {(i, j): log-HR draws}).

    A group's effect is the mean of its orders' effects; row i is compared with
    column j < i, and HR > 1 means faster learning in the row group."""
    gamma = order_effects(idata, task)
    grp = groups(task)
    eff = [np.mean([gamma[o] for o in orders], axis=0) for _, _, orders in grp]
    rows, draws = [], {}
    for i in range(len(grp)):
        for j in range(i):
            d = eff[i] - eff[j]
            draws[(i, j)] = d
            lo, med, hi = np.exp(np.quantile(d, (0.025, 0.5, 0.975)))
            rows.append({"task": task, "first": grp[i][0], "second": grp[j][0], "hr": med, "lo": lo, "hi": hi,
                         "p": float((d > 0).mean())})
    return pd.DataFrame(rows), draws


def all_group_contrasts(idata):
    return pd.concat([group_contrasts(idata, t)[0] for t in TASKS], ignore_index=True)
