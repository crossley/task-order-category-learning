"""Supplementary Tables S1-S11 as LaTeX (results/supplement_tables/).

  S1   s1_criterion.tex        meeting the criterion without learning
  S2   s2_diagnostics.tex      convergence and ELPD_LOO of the survival model
  S3   s2_prior.tex            comparisons under the main and a wider prior
  S4   s4_terms.tex            added terms of the further analyses
  S5   s4_agree.tex            comparisons with and without key agreement
  S6   s4_expo_total.tex       ... with and without the number of prior trials
  S7   s4_expo_prev.tex        ... with and without the trials on the preceding task
  S8   s5_recovery.tex         recovery of simulated strategies
  S9   s5_strategy_2RB.tex     guessing at the end of the 2RB task, by group
  S10  s5_strategy_II.tex      single-feature rules at the end of the II task, by group
  S11  s5_no1d.tex             comparisons with and without single-feature 2RB and II records
"""

from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

import common as c

TABLE_HEAD = [r"\begin{table}[htbp]", r"\centering", r"\small"]


def fmt_p(p):
    if p > 0.999:
        return "$>.999$"
    if p < 0.001:
        return "$<.001$"
    places = Decimal("0.001") if p >= 0.995 or p <= 0.005 else Decimal("0.01")
    return str(Decimal(f"{p:.6f}").quantize(places, rounding=ROUND_HALF_UP)).lstrip("0")


def fmt_hr(m, lo, hi):
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]"


def fmt_diff(m, lo, hi):
    def f(v):
        s = f"{abs(v):.2f}".replace("0.", ".", 1)
        return s if v >= 0 or s == ".00" else "$-$" + s
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def tex(s):
    return s.replace("–", "--")


def write(name, lines):
    (c.SUPP_DIR / name).write_text("\n".join(lines) + "\n")
    print("Saved", c.SUPP_DIR / name)


def note(text):
    return r"\par\smallskip" + "\n" + r"{\raggedright\small\emph{Note.} " + text.strip("\n") + r"\par}"


NOTE_DIAGNOSTICS = note(r"""
$\hat{R}$ compares the variation within and between the four sampling
chains, and $\max\hat{R}$ is its largest value across all parameters.
Values close to 1 show that the chains converged on the same posterior
distribution. Bulk and tail ESS (effective sample size) give how many
independent draws the 8,000 correlated draws are worth, for the centre
and for the tails of the posterior. Values above about 400 are usually
considered adequate \citep{vehtari2021rank}. Divergent is the number of
divergent transitions, which mark parts of the posterior the sampler
could not explore reliably. ELPD$_\text{LOO}$ is the expected log
predictive density estimated by leave-one-out cross-validation
\citep{vehtari2017practical}. It measures how well the model predicts
each observation when that observation is left out of the fit. Higher
values mean better prediction, and SE is its standard error.
ELPD$_\text{LOO}$ was not computed for the wider-prior refit, which
checks the sensitivity of the estimates rather than comparing models.
""")

NOTE_TERMS = note(r"""
HR is the hazard ratio for the added term, with its 95\% credible
interval, and $P$ is the posterior probability that HR $> 1$.
$\max\hat{R}$ is as in Table~\ref{tab:s-diagnostics}.
$\Delta$ELPD$_\text{LOO}$ is the difference in expected log predictive
density between the refit and the main model, with its standard error.
Positive values favour the refit.
""")

NOTE_RECOVERY = note(r"""
Each row is a kind of simulated participant, and each cell gives the
proportion of 500 such participants in that task whose most probable
final strategy, under the change-point model, was the kind that had
generated their final responses. Slip rate is the rate we set when simulating each participant. It is the chance that, on any trial on
which it was using a rule, a simulated participant gave the opposite
response to the one its rule prescribed. The same two rates were used in
every task. Slips add to any errors the rule itself makes. A
single-feature rule in II, for example, also misclassifies 4 of the 16
stimuli. For participants who guessed and then switched, slips apply
only after the switch. The correct rule is the rule that defines the
categories in each task: the single-feature rule in 1RB, the
biconditional rule in 2RB, and the majority-of-three rule in II. Other
single-feature rule is a single-feature rule on an irrelevant feature in
1RB, and on one of the relevant features in 2RB and II. Guessing
participants responded at random. In the last four rows, participants
switched to the correct rule on a random trial between 1 and 100.
Overall is the proportion across all rows and tasks. For example, in the
II task, .73 of participants who guessed and then switched to the
majority-of-three rule, with 5\% slips, were classified as ending with
the majority-of-three rule.
""")


def s1_criterion():
    sim = pd.read_csv(c.RESULTS / "criterion_simulation.csv")
    rows = [("Random responding", "rule == 'random'"),
            ("Relevant single-feature rule in II (75\\% correct), from trial 1",
             "task == 'II' and rule == 'relevant' and start_trial == 1 and slip == 0"),
            ("\\quad with 5\\% slips", "task == 'II' and rule == 'relevant' and slip == 0.05"),
            ("\\quad with 15\\% slips", "task == 'II' and rule == 'relevant' and slip == 0.15"),
            ("\\quad adopted from trial 40", "task == 'II' and rule == 'relevant' and start_trial == 40"),
            ("\\quad adopted from trial 80", "task == 'II' and rule == 'relevant' and start_trial == 80"),
            ("\\quad adopted from trial 120", "task == 'II' and rule == 'relevant' and start_trial == 120"),
            ("Irrelevant single-feature rule in II (50\\% correct)", "task == 'II' and rule == 'irrelevant'"),
            ("Single-feature rule in 2RB (50\\% correct)", "task == '2RB' and rule == 'relevant'")]
    lines = TABLE_HEAD + [
        r"\caption{Probability of Meeting the Learning Criterion Within 160 Trials Without Learning the Structure}",
        r"\label{tab:s-criterion}", r"\begin{tabular}{lcc}", r"\toprule",
        r"Simulated responder & $P$(criterion) & Median trial if met \\", r"\midrule"]
    for name, query in rows:
        q = sim.query(query)
        assert len(q) == 1, name
        q = q.iloc[0]
        p = "$<$.001" if q.p_criterion < 0.001 else f"{q.p_criterion:.3f}".lstrip("0")
        lines.append(f"{name} & {p} & {q.median_trial_if_met:.0f} \\\\")
    write("s1_criterion.tex", lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def s2_diagnostics():
    diag = pd.read_csv(c.RESULTS / "diagnostics.csv").set_index("model")
    loo = pd.read_csv(c.RESULTS / "loo.csv").set_index("model")
    lines = TABLE_HEAD + [
        r"\caption{Convergence and Predictive Accuracy of the Joint Survival Model}", r"\label{tab:s-diagnostics}",
        r"\begin{tabular}{lccccc}", r"\toprule",
        r"Model & $\max\hat{R}$ & Bulk ESS & Tail ESS & Divergent & ELPD$_\text{LOO}$ (SE) \\", r"\midrule"]
    for key, name in (("main", "Main model"), ("wide_prior", "Wider prior, $\\mathcal{N}(0, 2.5)$"),
                      ("no_frailty", "No participant effect")):
        d = diag.loc[key]
        elpd = f"${loo.loc[key, 'elpd_loo']:.1f}$ ({loo.loc[key, 'se']:.1f})" if key in loo.index else "--"
        lines.append(f"{name} & {d.max_r_hat:.2f} & {d.min_ess_bulk:.0f} & {d.min_ess_tail:.0f} & "
                     f"{d.divergences:.0f} & {elpd} \\\\")
    write("s2_diagnostics.tex", lines + [r"\bottomrule", r"\end{tabular}", NOTE_DIAGNOSTICS, r"\end{table}"])


def comparison_table(fits, caption, label, name):
    """One row per comparison, an HR / P column pair per fit, one panel per task."""
    con = pd.read_csv(c.RESULTS / "contrasts.csv")
    heads = list(fits.values())
    lines = TABLE_HEAD + [
        f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{l{'cc' * len(fits)}}}",
        r"\toprule", " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in heads) + r" \\",
        "".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(fits))),
        "Comparison & " + " & ".join(["HR [95\\% CrI] & $P$"] * len(fits)) + r" \\", r"\midrule"]
    for task in c.TASKS:
        lines.append(f"\\multicolumn{{{1 + 2 * len(fits)}}}{{l}}{{\\textit{{{task} task}}}} \\\\")
        tabs = [con[(con.model == m) & (con.task == task)].reset_index(drop=True) for m in fits]
        for k, r in tabs[0].iterrows():
            cells = []
            for t in tabs:
                q = t.loc[k]
                assert (q["first"], q["second"]) == (r["first"], r["second"])
                cells += [fmt_hr(q.hr, q.lo, q.hi), fmt_p(q.p)]
            lines.append(f"\\quad {tex(r['first'])} vs {tex(r['second'])} & " + " & ".join(cells) + r" \\")
    write(name, lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def s4_terms():
    terms = pd.read_csv(c.RESULTS / "added_terms.csv").set_index("model")
    diag = pd.read_csv(c.RESULTS / "diagnostics.csv").set_index("model")
    lines = TABLE_HEAD + [
        r"\caption{Added Terms, Convergence, and Predictive Accuracy of the Further Analyses}", r"\label{tab:s-terms}",
        r"\begin{tabular}{lcccc}", r"\toprule",
        r"Added term & HR [95\% CrI] & $P$ & $\max\hat{R}$ & $\Delta$ELPD$_\text{LOO}$ (SE) \\", r"\midrule"]
    for key, name in (("agree", "Key agreement (per .25 increase)"), ("expo_total", "Prior trials (per doubling)"),
                      ("expo_prev", "Preceding-task trials (per doubling)")):
        t = terms.loc[key]
        lines.append(f"{name} & {fmt_hr(t.hr, t.lo, t.hi)} & {fmt_p(t.p)} & {diag.loc[key, 'max_r_hat']:.2f} & "
                     f"${round(t.elpd_diff, 1) + 0.0:.1f}$ ({t.elpd_diff_se:.1f}) \\\\")
    write("s4_terms.tex", lines + [r"\bottomrule", r"\end{tabular}", NOTE_TERMS, r"\end{table}"])


def s5_recovery():
    rec = pd.read_csv(c.RESULTS / "strategy_recovery.csv")
    rec["kind"] = rec.generator.replace({"1d_wrong_feature": "other_single", "1d_relevant": "other_single"})
    names = {"correct": "Correct rule", "other_single": "Other single-feature rule",
             "2d_conjunction": "Two-feature conjunction", "guess": "Guessing",
             "guess_then_correct": "Guessing, then correct rule",
             "single_then_correct": "Single-feature rule, then correct rule"}
    lines = TABLE_HEAD + [
        r"\caption{Recovery of Simulated Participants' Final Strategy by the Change-Point Model}",
        r"\label{tab:s-recovery}", r"\begin{tabular}{llccc}", r"\toprule",
        r"Simulated strategy & Slip rate & 1RB & 2RB & II \\", r"\midrule"]
    for kind, name in names.items():
        for slip in sorted(rec[rec.kind == kind].slip.fillna(-1).unique()):
            row = rec[(rec.kind == kind) & (rec.slip.fillna(-1) == slip)].set_index("task")
            rate = "--" if slip < 0 else f"{slip:.0%}".replace("%", r"\%")
            cells = [f"{row.loc[t, 'recovered']:.2f}".lstrip("0") for t in c.TASKS]
            lines.append(f"{name} & {rate} & " + " & ".join(cells) + r" \\")
    overall = (rec.recovered * rec.n).sum() / rec.n.sum()
    lines += [r"\midrule", f"Overall & & \\multicolumn{{3}}{{c}}{{{overall:.2f}}} \\\\".replace("{0.", "{."),
              r"\bottomrule", r"\end{tabular}", NOTE_RECOVERY, r"\end{table}"]
    write("s5_recovery.tex", lines)


def s5_strategies():
    st = pd.read_csv(c.RESULTS / "strategy_contrasts.csv")
    for task, kind, title in (("2RB", "guess", "Guessing at the End of the 2RB Task"),
                              ("II", "1D", "Single-Feature Rules at the End of the II Task")):
        sub = st[(st.task == task) & (st.kind_of_strategy == kind)]
        lines = TABLE_HEAD + [
            f"\\caption{{{title}: Estimated Proportions and Differences Between Groups}}",
            f"\\label{{tab:s-strategy-{task}}}", r"\begin{tabular}{lcccc}", r"\toprule",
            r" & \multicolumn{2}{c}{All participants} & \multicolumn{2}{c}{Participants who reached criterion} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"Group or comparison & Estimate [95\% CrI] & $P$ & Estimate [95\% CrI] & $P$ \\", r"\midrule",
            r"\multicolumn{5}{l}{\textit{Proportion}} \\"]
        for comp, head in (("level", None), ("pairwise", "Difference between groups"),
                           ("combined", "Difference between combined groups")):
            if head:
                lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{head}}}}} \\\\")
            a = sub[(sub.subset == "all") & (sub.comparison == comp)].reset_index(drop=True)
            b = sub[(sub.subset == "learners") & (sub.comparison == comp)].reset_index(drop=True)
            for k, r in a.iterrows():
                q = b.loc[k]
                if comp == "level":
                    name = tex(r.row)
                    cells = [fmt_diff(r.estimate, r.lo, r.hi), "", fmt_diff(q.estimate, q.lo, q.hi), ""]
                else:
                    name = f"{tex(r.row)} vs {tex(r.column)}"
                    cells = [fmt_diff(r.estimate, r.lo, r.hi), fmt_p(r.p), fmt_diff(q.estimate, q.lo, q.hi), fmt_p(q.p)]
                lines.append(f"\\quad {name} & " + " & ".join(cells) + r" \\")
        write(f"s5_strategy_{task}.tex", lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def main():
    s1_criterion()
    s2_diagnostics()
    comparison_table({"main": "Main model", "wide_prior": "Wider prior"},
                     "Comparisons Between Task Orders Under the Main and a Wider Prior", "tab:s-prior", "s2_prior.tex")
    s4_terms()
    for key, head, what in (("agree", "Carryover", "Key Agreement With the Preceding Task"),
                            ("expo_total", "Prior trials", "the Number of Prior Trials"),
                            ("expo_prev", "Preceding-task trials", "the Number of Trials on the Preceding Task")):
        comparison_table({"main": "Main model", key: head}, f"Comparisons Between Task Orders With and Without {what}",
                         f"tab:s-{key.replace('_', '-')}", f"s4_{key}.tex")
    s5_recovery()
    s5_strategies()
    comparison_table({"main": "Main model", "no_single": "Without single-feature records"},
                     "Comparisons Between Task Orders With and Without 2RB and II Records Ending With a "
                     "Single-Feature Rule", "tab:s-no1d", "s5_no1d.tex")


if __name__ == "__main__":
    main()
