"""Recompute headline metrics from portable records. Run without Isaac Sim or GPUs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "pick"
PLAN = ROOT / "pick36_1226" / "shape30_20_1227" / "wide10"
SEEN = {2, 8, 10, 14, 15, 24, 33, 34, 35}
FIELDS = ("id", "sku", "depth", "cohort", "fault", "dx", "dy", "swaps", "replicate")


def read(path):
    return json.loads(path.read_bytes())


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def key(row):
    return tuple(row[k] for k in FIELDS)


def check_plan():
    cases = read(PLAN / "cases.json")
    cells = defaultdict(list)
    for row in cases:
        cell = row["sku"], row["depth"]
        require(row["cohort"] == ("base9" if row["sku"] in SEEN else "novel27"), cell)
        require(row["id"] == row["sku"] * 3 + row["depth"], cell)
        cells[cell].append(row)
    require(set(cells) == {(i, j) for i in range(36) for j in range(3)}, "missing cells")
    for cell, rows in cells.items():
        require(sorted(r["replicate"] for r in rows) == list(range(1, 11)), cell)
        require(sum(r["fault"] != "normal" for r in rows) == 2, cell)
    require(Counter(r["fault"] for r in cases) ==
            {"normal": 864, "empty": 72, "slip": 72, "ood": 72}, "fault counts")
    plan = {r["seed"]: r for r in cases}
    require(len(plan) == 1080, "duplicate seeds")
    return plan


def check_stats(rows, reference):
    outcomes = Counter(r["outcome"] for r in rows)
    retries = sum(r["retry"] > 0 for r in rows)
    saved = outcomes["second"] + outcomes["third"]
    complete = outcomes["first"] + saved
    actual = dict(n=len(rows), first=outcomes["first"], second=outcomes["second"],
                  third=outcomes["third"], ok=complete, rescued=saved, tried=retries,
                  stopped=len(rows) - outcomes["first"] - retries,
                  third_tried=sum(r["retry"] == 2 for r in rows),
                  abnormal=sum(r["fault"] != "normal" for r in rows),
                  actual=sum(r["actual"] for r in rows),
                  fails=dict(Counter(r["reason"] or "unclassified" for r in rows if not r["ok"])))
    require(reference == actual, (actual, reference))


def check_group(name, data, plan):
    rows = data["rows"][name]
    seeds = {r["seed"]: r for r in rows}
    require(rows and len(rows) == len(seeds), name)
    for r in rows:
        seed = r["seed"]
        if plan is not None:
            require(key(r) == key(plan[seed]), (name, seed))
        require(r["retry"] in (0, 1, 2), seed)
        expected = ("first", "second", "third")[r["retry"]] if r["ok"] else "failed"
        require(r["outcome"] == expected, (name, seed, expected))
    for group, ref in data["groups"][name].items():
        selected = [r for r in rows if group in
                    ("all", r["cohort"], str(r["depth"] + 1), r["fault"])]
        check_stats(selected, ref)
    print(name, {k: data["groups"][name]["all"][k]
                 for k in ("n", "first", "tried", "rescued", "ok")})
    return seeds


def check_pair(a, b, report):
    require(a.keys() == b.keys(), "unpaired records")
    require(all(key(a[i]) == key(b[i]) for i in a), "mismatched scenario")
    require(len(a) == report["n"], "paired count")
    require(sum(not a[i]["ok"] and b[i]["ok"] for i in a) == report["better"], "gains")
    require(sum(a[i]["ok"] and not b[i]["ok"] for i in a) == report["worse"], "losses")
    require(sum((a[i]["outcome"] == "first") != (b[i]["outcome"] == "first")
                for i in a) == report["first_changes"], "first attempt changes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true", help="require all 1080 test pairs")
    args = parser.parse_args()
    plan = check_plan()
    data = read(REPORT / "stats.json")
    require(data["scene"] == read(ROOT / "nero3020_standby/vsolve33/scene.json")["version"],
            "scene mismatch")
    digest = hashlib.sha256((ROOT / "watch12/source_dit.py").read_bytes()).hexdigest()
    require(digest in (ROOT / "watch12/dex_net.py").read_text("utf-8"), "DiT hash mismatch")
    require(data["models"]["base"] != data["models"]["tune"], "identical checkpoints")
    base = check_group("base", data, plan)
    tune = check_group("tune", data, plan)
    check_pair(base, tune, data["paired"])
    full = check_group("previous", data, None)
    zero = check_group("neutral", data, None)
    check_pair(full, zero, data["ablation"])
    require(sorted(r["id"] for r in full.values()) == list(range(108)), "ablation coverage")
    if args.complete:
        require(base.keys() == plan.keys() and not data["waiting"], "incomplete evaluation")
        if __package__:
            from .verify_progress import verify_progress
        else:
            from verify_progress import verify_progress
        verify_progress()
    print(f"Verified {len(base)}/{len(plan)} pairs and {len(full)} ablation pairs.")


if __name__ == "__main__":
    main()
