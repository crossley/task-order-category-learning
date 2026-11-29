"""Change-point strategy model, its validation, the learning-criterion simulation,
and strategy proportions compared between task orders.

Change-point model (per participant x task). Either one strategy on every trial,
or strategy A up to trial tau and a different strategy B after it (prior 1/2
each), with tau uniform on {8, ..., T - 8}. Strategies: the 100 deterministic
rules plus fair and biased guessing, in five kinds (single feature, two-feature
conjunction, biconditional, majority of three, guessing) with equal prior
probability. Each rule segment has its own error rate, eps ~ Uniform(0, .5),
integrated out exactly. Posterior probabilities are exact sums over strategy
pairs and change points. The final strategy is the kind with the highest
posterior probability after the switch.

Outputs (results/):
  strategies.csv            final strategy of every participant x task (Figure 5,
                            Strategies section, and the single-feature refit in 03)
  strategy_summary.csv      proportions quoted in the Method and Results
  strategy_counts.csv       counts by task and order (Figure 5)
  strategy_recovery.csv     recovery of simulated strategies (Method; Supplementary Table S8)
  criterion_simulation.csv  chance of meeting the criterion without learning (Method;
                            Supplementary Table S1)
  strategy_contrasts.csv    proportions and differences between orders (Results;
                            Supplementary Tables S9, S10)
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import betainc, betaln, logsumexp

import common as c

L_MIN = 8  # minimum number of trials on each side of the change point
N_PER_CELL = 500
SEED_RECOVERY = 20261117
SEED_CRITERION = 20261110
SEED_PROPORTIONS = 20261109
N_IMP, N_BETA = 200, 200
N_CRITERION_SIM = 20000

NAMES = c.RULE_NAMES + ["guess_fair", "guess_biased"]
KIND_OF = {"1d_rule": "1D", "2d_conjunction": "2D-1v3", "2d_disjunction": "2D-1v3",
           "2d_biconditional": "2D-bicond", "3d_majority": "3D"}
KINDS = ["1D", "2D-1v3", "2D-bicond", "3D", "guess"]
KIND = np.array([KIND_OF[k] for k in c.RULE_KINDS] + ["guess", "guess"])
KIND_ID = np.array([KINDS.index(k) for k in KIND])
NR = len(NAMES)
IS_1D = KIND == "1D"
ONED_FEAT = np.array([int(m[4]) if m.startswith("1d_") else -1 for m in NAMES])
PRIOR = np.array([1 / len(KINDS) / (KIND == k).sum() for k in KIND])
LOGP = np.log(PRIOR)
LOG_Z_PAIR = np.log1p(-np.sum(PRIOR ** 2))  # P(A != B)

# Log marginal likelihoods: LT[n, e] for a rule with e errors in n trials (eps ~ U(0, .5)),
# LB[n, k] for biased guessing with k 'f' responses (P(f) ~ Beta(1, 1)).
_n = np.arange(c.MAX_TRIALS + 1)[:, None]
_e = np.arange(c.MAX_TRIALS + 1)[None, :]
with np.errstate(all="ignore"):
    LT = np.log(2) + betaln(_e + 1, _n - _e + 1) + np.log(betainc(_e + 1, _n - _e + 1, 0.5))
    LB = betaln(_e + 1, _n - _e + 1)
LT = np.where(_e <= _n, LT, -np.inf)
LB = np.where(_e <= _n, LB, -np.inf)


def seg_logml(n, e, k):
    out = np.empty((NR, len(n)))
    out[:100] = LT[n[None, :], e]
    out[100] = n * np.log(0.5)
    out[101] = LB[n, k]
    return out


def log_diff_exp(a, b):
    """log(exp(a) - exp(b)) for a >= b; -inf where equal."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return a + np.log(-np.expm1(np.clip(b - a, None, 0.0)))


def final_strategy(stims, resps, L=L_MIN):
    """Posterior probability of each strategy after the change point (102 values)."""
    T = len(resps)
    corr = (c.PRED[:, stims] == resps).astype(np.int16)
    C = np.concatenate([np.zeros((100, 1), np.int16), np.cumsum(corr, 1)], 1)
    K = np.concatenate([[0], np.cumsum(resps)])
    tt = np.arange(T + 1)
    pre = seg_logml(tt, tt[None, :] - C, K)
    nb = T - tt
    post = seg_logml(nb, nb[None, :] - (C[:, [T]] - C), K[T] - K)
    m0 = LOGP + pre[:, T]
    logM0 = logsumexp(m0)
    taus = np.arange(L, T - L + 1)
    if len(taus) == 0:
        return np.exp(m0 - logM0)
    a = LOGP[:, None] + pre[:, taus]
    b = LOGP[:, None] + post[:, taus]
    la = logsumexp(a, 0)
    lprior_tau = -np.log(len(taus)) - LOG_Z_PAIR
    jb = b + log_diff_exp(la[None, :], a) + lprior_tau   # joint (B, tau)
    jb = np.where(np.isnan(jb), -np.inf, jb)
    logM1 = logsumexp(jb)
    pc = 1 / (1 + np.exp(logM0 - logM1))
    return pc * np.exp(logsumexp(jb, 1) - logM1) + (1 - pc) * np.exp(m0 - logM0)


def kind_post(rule_post):
    return np.bincount(KIND_ID, weights=rule_post, minlength=len(KINDS))


# ------------------------------------------------------------------ real data
def classify(long):
    rows = []
    for r, rec in zip(long.itertuples(), c.trial_records(long)):
        fr = final_strategy(rec["stims"], rec["resps"])
        kp = kind_post(fr)
        kind = KINDS[int(np.argmax(kp))]
        feat = int(np.argmax(np.bincount(ONED_FEAT[IS_1D], weights=fr[IS_1D], minlength=4)))
        rows.append({"participant": r.participant, "order": r.order, "task": r.task, "position": r.position,
                     "event": r.event, "n_trials": len(rec["resps"]), "rule": rec["rule"], "final_kind": kind,
                     "final_rule": NAMES[int(np.argmax(fr))],
                     "single_feature_relevant": int(feat in c.rule_features(rec["rule"])) if kind == "1D" else np.nan,
                     **{f"p_final_{k}": v for k, v in zip(KINDS, kp)}})
    return pd.DataFrame(rows)


def summary(st):
    rows = []

    def add(what, x):
        rows.append({"quantity": what, "n": len(x), "count": int(x.sum()), "proportion": float(x.mean())})

    one = st[st.task == "1RB"]
    add("1RB, all: final rule is the relevant single-feature rule",
        (one.final_kind == "1D") & (one.single_feature_relevant == 1))
    add("1RB, learners: single-feature", one[one.event == 1].final_kind == "1D")
    two = st[(st.task == "2RB") & (st.event == 1)]
    add("2RB, learners: correct biconditional rule", two.final_rule == two.rule)
    ii = st[(st.task == "II") & (st.event == 1)]
    add("II, learners: majority of three", ii.final_kind == "3D")
    add("II, learners: single-feature", ii.final_kind == "1D")
    add("II, learners: single-feature on a relevant feature", ii.single_feature_relevant == 1)
    g = st[(st.task == "2RB") & (st.final_kind == "guess")]
    add("2RB, classified as guessing: reached criterion", g.event == 1)
    return pd.DataFrame(rows)


def largest_remainder(counts):
    raw = 100 * counts / counts.sum()
    out = np.floor(raw).astype(int)
    out[np.argsort(-(raw - out), kind="stable")[:100 - out.sum()]] += 1
    return out


def counts(st):
    st = st[st.n_trials >= c.CRITERION]  # the 1RB record that stopped after seven trials
    rows = []
    for task in c.TASKS:
        d = st[st.task == task]
        for name, sub in [(c.label(o), d[d.order == o]) for o in c.ORDERS] + [("learners", d[d.event == 1]),
                                                                              ("all", d)]:
            n = sub.final_kind.value_counts().reindex(KINDS, fill_value=0).to_numpy()
            rows.append({"task": task, "group": name, "n": int(n.sum()), **{f"n_{k}": v for k, v in zip(KINDS, n)},
                         **{f"pct_{k}": v for k, v in zip(KINDS, largest_remainder(n))}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ comparisons between orders
EXTRA = {"2RB": [("2RB last", ["1RB-II-2RB", "II-1RB-2RB"]), ("2RB second", ["1RB-2RB-II", "II-2RB-1RB"]),
                 ("Other four", ["1RB-2RB-II", "II-2RB-1RB", "2RB-1RB-II", "2RB-II-1RB"])],
         "II": [("II last", ["1RB-2RB-II", "2RB-1RB-II"]), ("II second", ["1RB-II-2RB", "2RB-II-1RB"]),
                ("Other four", ["1RB-II-2RB", "2RB-II-1RB", "II-1RB-2RB", "II-2RB-1RB"])]}
PAIRS_EXTRA = {"2RB": [("2RB last", "No prior task"), ("2RB last", "2RB second"), ("2RB second", "No prior task"),
                       ("2RB last", "Other four")],
               "II": [("II last", "No prior task"), ("II last", "II second"), ("II second", "No prior task"),
                      ("II last", "Other four")]}
FOCUS = {"2RB": "guess", "II": "1D"}


def proportion_contrasts(st):
    """Proportion of an order whose final strategy is of a kind: Beta(1 + k, 1 + n - k), with each
    participant's kind drawn from its posterior (N_IMP imputations of N_BETA draws, pooled)."""
    rng = np.random.default_rng(SEED_PROPORTIONS)

    def draws(df, kind):
        p = df[[f"p_final_{k}" for k in KINDS]].to_numpy()
        p = (p / p.sum(1, keepdims=True))[:, KINDS.index(kind)]
        out = []
        for _ in range(N_IMP):
            k = int((rng.random(len(df)) < p).sum())
            out.append(rng.beta(1 + k, 1 + len(df) - k, N_BETA))
        return np.concatenate(out)

    def diff(task, kind, subset, row, col, a, b, what):
        d = a - b
        return dict(task=task, kind_of_strategy=kind, subset=subset, comparison=what, row=row, column=col,
                    estimate=np.median(d), lo=np.quantile(d, .025), hi=np.quantile(d, .975), p=np.mean(d > 0))

    rows = []
    for subset in ("all", "learners"):
        for task, kind in FOCUS.items():
            d = st[st.task == task]
            if subset == "learners":
                d = d[d.event == 1]
            pr = {o: draws(d[d.order == o], kind) for o in c.ORDERS}
            first = [o for o in c.ORDERS if c.seq(o)[0] == task]
            grp = {"No prior task": np.mean([pr[o] for o in first], axis=0)}
            grp.update({c.label(o): pr[o] for o in c.ORDERS if o not in first})
            for name, members in EXTRA[task]:
                grp[name] = np.mean([pr[o] for o in members], axis=0)
            five = ["No prior task"] + [c.label(o) for o in c.ORDERS if o not in first]
            for g in five + [n for n, _ in EXTRA[task]]:
                rows.append(dict(task=task, kind_of_strategy=kind, subset=subset, comparison="level", row=g,
                                 estimate=np.median(grp[g]), lo=np.quantile(grp[g], .025),
                                 hi=np.quantile(grp[g], .975)))
            for j, i in combinations(range(5), 2):
                rows.append(diff(task, kind, subset, five[i], five[j], grp[five[i]], grp[five[j]], "pairwise"))
            for r, col in PAIRS_EXTRA[task]:
                rows.append(diff(task, kind, subset, r, col, grp[r], grp[col], "combined"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ simulated participants
SIM_TASKS = {  # category rule, other rules used by simulated participants, rule used before a switch
    "1RB": ("1d_f0_eq_1", {"1d_wrong_feature": "1d_f1_eq_1", "2d_conjunction": "2d_conjunction_f01_f11"},
            "1d_f1_eq_1"),
    "2RB": ("2d_biconditional_unequal_f0_f1", {"1d_relevant": "1d_f0_eq_1",
                                                "2d_conjunction": "2d_conjunction_f01_f11"}, "1d_f0_eq_1"),
    "II": ("3d_majority_f01_f11_f21", {"1d_relevant": "1d_f0_eq_1", "2d_conjunction": "2d_conjunction_f01_f11"},
           "1d_f0_eq_1"),
}


def rule_policy(rng, pred, slip):
    return lambda t, s: int(pred[s]) ^ int(rng.random() < slip)


def simulated_participant(rng, task, scenario, generator, slip):
    """(policy, rule that generated the final responses)."""
    correct, others, pre_rule = SIM_TASKS[task]
    if scenario == "stationary":
        if generator == "guess":
            return (lambda t, s: int(rng.random() < 0.5)), "guess_fair"
        name = correct if generator == "correct" else others[generator]
        return rule_policy(rng, c.PRED[c.IDX[name]], slip), name
    T = int(rng.integers(1, 101))
    post = rule_policy(rng, c.PRED[c.IDX[correct]], slip)
    if generator == "guess_then_correct":
        pre = lambda t, s: int(rng.random() < 0.5)  # noqa: E731
    else:
        pre = rule_policy(rng, c.PRED[c.IDX[pre_rule]], slip)
    return (lambda t, s: post(t, s) if t >= T else pre(t, s)), correct


def recovery_cells():
    """All cells of the recovery simulation; the seed of each cell depends on its position here."""
    out = []
    for task, (_, others, _) in SIM_TASKS.items():
        for slip in (0.05, 0.15):
            for gen in ["correct", *others]:
                out.append((task, "stationary", gen, slip))
        out.append((task, "stationary", "guess", np.nan))
        for slip in (0.05, 0.15):
            for gen in ("guess_then_correct", "single_then_correct"):
                out.append((task, "switching", gen, slip))
        out.append((task, "incremental", None, np.nan))  # not simulated here; keeps the seed order
    return out


def recovery():
    cells = recovery_cells()
    rows = []
    for (task, scenario, gen, slip), ss in zip(cells, np.random.SeedSequence(SEED_RECOVERY).spawn(len(cells))):
        if scenario == "incremental":
            continue
        rng = np.random.default_rng(ss)
        truth = c.PRED[c.IDX[SIM_TASKS[task][0]]]
        hits = 0
        for _ in range(N_PER_CELL):
            pol, rule = simulated_participant(rng, task, scenario, gen, slip)
            stims, resps, _ = c.simulate(rng, truth, pol)
            true_kind = "guess" if rule.startswith("guess") else KIND_OF[c.RULE_KINDS[c.IDX[rule]]]
            hits += KINDS[int(np.argmax(kind_post(final_strategy(stims, resps))))] == true_kind
        rows.append({"task": task, "scenario": scenario, "generator": gen, "slip": slip, "n": N_PER_CELL,
                     "recovered": hits / N_PER_CELL})
    return pd.DataFrame(rows)


def criterion_simulation():
    """Chance of meeting the criterion within 160 trials for a responder who has not learned the
    structure: guessing before trial `start`, then a single-feature rule with slips."""
    truth = {"II": c.PRED[c.IDX["3d_majority_f01_f11_f21"]], "2RB": c.PRED[c.IDX["2d_biconditional_unequal_f0_f1"]]}
    rules = {"relevant": c.PRED[c.IDX["1d_f0_eq_1"]], "irrelevant": c.PRED[c.IDX["1d_f3_eq_1"]]}
    cells = [("II", "relevant", s, sl) for s, sl in [(1, 0.0), (1, 0.05), (1, 0.15), (40, 0.0), (80, 0.0), (120, 0.0)]]
    cells += [("II", "irrelevant", 1, 0.0), ("2RB", "relevant", 1, 0.0), ("II", None, 10 ** 9, 0.0)]
    rows = []
    for (task, rule_name, start, slip), ss in zip(cells, np.random.SeedSequence(SEED_CRITERION).spawn(len(cells))):
        rng = np.random.default_rng(ss)
        rule = rules[rule_name] if rule_name else None

        def policy(t, s):
            if rule is None or t < start:
                return int(rng.random() < 0.5)
            return int(rule[s]) ^ int(rng.random() < slip)

        met = [len(st) for st, _, reached in (c.simulate(rng, truth[task], policy) for _ in range(N_CRITERION_SIM))
               if reached]
        rows.append({"task": task, "rule": rule_name or "random", "start_trial": start, "slip": slip,
                     "p_criterion": len(met) / N_CRITERION_SIM,
                     "median_trial_if_met": float(np.median(met)) if met else np.nan})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 200)
    long = c.load_long()
    st = classify(long)
    st.to_csv(c.RESULTS / "strategies.csv", index=False)
    summ = summary(st)
    summ.to_csv(c.RESULTS / "strategy_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))
    cnt = counts(st)
    cnt.to_csv(c.RESULTS / "strategy_counts.csv", index=False)
    print(cnt.to_string(index=False))
    con = proportion_contrasts(st)
    con.to_csv(c.RESULTS / "strategy_contrasts.csv", index=False)
    print(con[con.subset == "all"].round(3).to_string(index=False))

    crit = criterion_simulation()
    crit.to_csv(c.RESULTS / "criterion_simulation.csv", index=False)
    print(crit.round(4).to_string(index=False))
    rec = recovery()
    rec.to_csv(c.RESULTS / "strategy_recovery.csv", index=False)
    print(rec.round(3).to_string(index=False))
    print(f"Overall recovery: {rec.recovered.mean():.3f} of {rec.n.sum()} simulated participants")


if __name__ == "__main__":
    main()
