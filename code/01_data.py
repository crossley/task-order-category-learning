"""Raw data -> analysis dataset, and the descriptive statistics in the Results.

Outputs (results/):
  analysis_data.csv         one row per participant x task: trials to criterion
                            (12 consecutive correct; 160 if never reached), event
                            (1 = reached criterion), position and preceding task
  descriptives_by_task.csv  n reaching criterion, mean and SD of trials (Results, first paragraph)
  table2.csv                mean (SD) trials by task order and task (Table 2)
  order_counts.csv          participants per task order (Table 1)

Means and SDs exclude the 1RB record that stopped after seven trials, as in the
survival analyses; records that did not reach criterion count as 160 trials.
"""

import pandas as pd

from common import CRITERION, MAX_TRIALS, ORDERS, RESULTS, TASKS, label, raw_files, task_trials


def time_to_criterion(correct):
    """(reached, trial on which the 12th consecutive correct response was given, or trials run)."""
    streak = n = 0
    for value in correct:
        if pd.isna(value):
            continue
        n += 1
        streak = streak + 1 if int(float(value)) == 1 else 0
        if streak >= CRITERION:
            return True, n
    return False, n


def build():
    rows = []
    for path in raw_files():
        raw = pd.read_csv(path)
        pid = str(raw.participant.iloc[0])
        assert (raw.participant.astype(str) == pid).all() and path.stem == pid
        sequence = []
        for t in raw["experiment.condition"]:
            if not sequence or sequence[-1] != t:
                sequence.append(t)
        order = "-".join(sequence)
        assert order in ORDERS, (pid, order)
        for position, task in enumerate(sequence, start=1):
            tdf = task_trials(raw, task)
            assert (tdf["order"] == position).all()
            reached, n = time_to_criterion(tdf.correct)
            rows.append({"participant": pid, "order": order, "task": task, "position": position,
                         "preceding_task": "none" if position == 1 else sequence[position - 2],
                         "trials_to_criterion": min(n, MAX_TRIALS), "event": int(reached),
                         "n_trials_observed": len(tdf)})
    return pd.DataFrame(rows).sort_values(["order", "participant", "position"]).reset_index(drop=True)


def main():
    long = build()
    long.to_csv(RESULTS / "analysis_data.csv", index=False)
    counts = long.drop_duplicates("participant").order.value_counts().reindex(ORDERS)
    counts.rename_axis("order").reset_index(name="n").assign(order=lambda x: x.order.map(label)).to_csv(
        RESULTS / "order_counts.csv", index=False)
    print(f"{long.participant.nunique()} participants, {len(long)} records")
    print(counts.to_string())

    short = long.trials_to_criterion < CRITERION
    print("Excluded (stopped before trial 12):", long.loc[short, ["participant", "task", "n_trials_observed"]]
          .to_dict("records"))
    d = long[~short]
    by_task = d.groupby("task").agg(n=("event", "size"), n_reached=("event", "sum"),
                                    mean=("trials_to_criterion", "mean"), sd=("trials_to_criterion", "std"))
    by_task["pct_reached"] = 100 * by_task.n_reached / by_task.n
    by_task.reindex(TASKS).to_csv(RESULTS / "descriptives_by_task.csv")
    print(by_task.round(2).to_string())

    cell = d.groupby(["order", "task"]).trials_to_criterion.agg(["mean", "std"])
    table2 = pd.DataFrame({t: [f"{cell.loc[(o, t), 'mean']:.2f} ({cell.loc[(o, t), 'std']:.2f})" for o in ORDERS]
                           for t in TASKS}, index=[label(o) for o in ORDERS]).rename_axis("order")
    table2.to_csv(RESULTS / "table2.csv")
    print("\nTable 2\n" + table2.to_string())


if __name__ == "__main__":
    main()
