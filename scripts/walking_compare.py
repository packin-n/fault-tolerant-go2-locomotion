"""Compare policies or controllers on the walking part of the goal test sets (CPU, standard library):

    python scripts/walking_compare.py Rough-L10-C1=validation/episodes/Rough-L10-C1/goal Conventional=validation/episodes/Conventional/goal

Each argument is name=folder with an episodes.csv written by scripts/evaluate.py --protocol goal. The goal, the outer
controller and the scripted lie-down exist only in these tests, and the lie-down is the same untrained script for
everyone, so the walking part is read on its own. Columns, as shares of episodes:
  arrived       reached the 0.30 m arrival radius
  fell walking  fell (trunk or hip contact, or tipping) before stopping
  fell lying    fell during the scripted lie-down after stopping (shown for completeness)
Rows: healthy robots, then a dead motor (alpha 0) in total and by motor type.
"""
import csv
import sys
from pathlib import Path


def share(rows, cond):
    return sum(1 for x in rows if cond(x)) / len(rows) if rows else float("nan")


def measures(rows):
    return (len(rows), share(rows, lambda x: x["arrived"] == "1"), share(rows, lambda x: x["fall_phase"] == "walking"),
            share(rows, lambda x: x["fall_phase"] == "lying"))


def main(args):
    runs = [a.split("=", 1) for a in args]
    print("| Robot | Method | Episodes | Arrived | Fell walking | Fell lying |\n|---|---|---|---|---|---|")
    groups = [("healthy", lambda x: x["joint"] == "none"),
              ("dead motor", lambda x: x["joint"] != "none" and float(x["alpha"]) == 0.0)]
    groups += [(f"dead {j}", lambda x, j=j: x["jtype"] == j and float(x["alpha"]) == 0.0) for j in ("hip", "thigh", "calf")]
    data = {name: list(csv.DictReader(open(Path(folder) / "episodes.csv"))) for name, folder in runs}
    for label, cond in groups:
        for name, _ in runs:
            n, arr, fw, fl = measures([x for x in data[name] if cond(x)])
            if n:
                print(f"| {label} | {name} | {n} | {arr:.2f} | {fw:.2f} | {fl:.2f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
