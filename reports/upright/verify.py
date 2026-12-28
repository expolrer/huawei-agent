"""Validate physics results against the deployed source, per-SKU parameters and gates."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
SOLVER = ROOT / "nero3020_standby" / "vsolve33"


def load(file):
    return json.loads(file.read_bytes())


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature(parts):
    return digest(json.dumps(parts, sort_keys=True).encode())


def skill(recipe, sku):
    names = [str(sku), f"{sku}/1", f"{sku}/-1", "default"]
    subset = {k: recipe.get(k) for k in names}
    for field in ("servo", "nudge"):
        subset[field] = {k: recipe.get(field, {}).get(k) for k in names}
    return subset


def verify_row(r):
    check(r["idx"] % 36 == r["sku"] and r["side"] in (-1, 1), r)
    check(r["success"] == (not r["failure"]), r)
    if r["success"]:
        check(r["grip"] and r["match"] and r["phase"] == "withdraw", r)
        check(68 < r["tilt0"] < 112, r)
        limits = dict(start_error_m=.002, wrist_peak=5, mouth_peak=8, wrist=5,
                      tilt=5, err_m=.015, peak_force_N=50, base_m=.005,
                      drift_m=.003, neighbour_deg=1, motion_m=.002)
        for k, value in limits.items():
            check(0 <= r[k] <= value, (k, r))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-pass", action="store_true")
    parser.add_argument("--whole-shelf", action="store_true", help="audit the original frozen 216 trials")
    args = parser.parse_args()
    solver = load(HOME / "solver.json")
    for name, expected in solver["code"].items():
        if name.endswith((".json", ".py")):
            check(digest((SOLVER / name).read_bytes()) == expected, name)
    paths = {"96": ROOT / "nero3020", "88": ROOT / "nero3020_standby"}
    names = {r["sku"]: r["name"] for r in load(HOME.parent / "pick/stats.json")["rows"]["base"]}
    schedule = load(HOME / "schedule.json")
    final = load(HOME / "recipe.json")
    if args.whole_shelf:
        schedule = dict(base=["shelf161", "shelf162", "shelf163"], overrides={})
        final = load(HOME / "whole_shelf.json")
    groups = {}
    for run in load(HOME / "trials.json"):
        t = run["tag"]
        check(t not in groups, t)
        groups[t] = run
        worker = digest((paths[run["host"]] / "stand33.py").read_bytes())
        check(run["worker"] == worker and run["scene"] == solver["scene"], t)
        check(len(run["rows"]) == run["expected"] == len({r["idx"] for r in run["rows"]}), t)
        for r in run["rows"]:
            check(run["seed"] + 19 * r["idx"] == r["seed"], (t, r["idx"]))
            verify_row(r)
    results = [["编号", "名称", "批次", "正向成功", "反向成功", "通过", "总数", "无重置通过",
                "初态重置次数", "最大腕部偏角 °", "最大瓶口偏角 °", "峰值力 N", "最大落点误差 mm",
                "最大终点倾角 °", "松手后最大位移 mm", "最大邻件位移 mm", "最大邻件倾角 °",
                "失败原因", "全部通过"]]
    counts = Counter()
    for sku in range(36):
        tags = schedule["overrides"].get(str(sku), schedule["base"])
        check(len(tags) >= 3 and len({groups[t]["seed"] for t in tags}) == len(tags), sku)
        samples = []
        for tag in tags:
            run = groups[tag]
            rows = [r for r in run["rows"] if r["sku"] == sku]
            check(len(rows) == 2 and {r["side"] for r in rows} == {1, -1}, (tag, sku))
            expected = signature([run["worker"], solver["scene"], solver["code"],
                                  solver["mode"], skill(final, sku)])
            check(all(r["skill_key"] == expected for r in rows), (tag, sku, "version"))
            samples.extend(rows)
        good = [r for r in samples if r["success"]]
        failed = [r["failure"] for r in samples if not r["success"]]
        pos = sum(r["side"] == 1 for r in good)
        raw = sum(not r["resets"] for r in good)
        resets = sum(r["resets"] for r in samples)
        counts.update(n=len(samples), ok=len(good), raw=raw, resets=resets, clean=int(not failed))

        def peak(k, scale=1):
            values = [r[k] * scale for r in samples if r.get(k) is not None]
            return round(max(values), 4) if values else ""

        results.append([sku, names[sku], " ".join(tags), pos, len(good) - pos, len(good),
                        len(samples), raw, resets, peak("wrist_peak"), peak("mouth_peak"),
                        peak("peak_force_N"), peak("err_m", 1000), peak("tilt"),
                        peak("motion_m", 1000), peak("drift_m", 1000), peak("neighbour_deg"),
                        " | ".join(failed), "通过" if not failed else "未通过"])
    output = "whole_shelf.csv" if args.whole_shelf else "summary.csv"
    with (HOME / output).open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(results)
    print(dict(counts), [(r[0], r[-2]) for r in results[1:] if r[-2]])
    # Look beyond the six scheduled cases for each item, including failed runs.
    # Keep repeated seeds in the audit without counting them as new validation conditions.
    if not args.whole_shelf:
        all_matched = []
        for tag, group in groups.items():
            by_sku = {}
            for r in group["rows"]:
                sku = r["sku"]
                if sku not in by_sku:
                    by_sku[sku] = signature([group["worker"], solver["scene"], solver["code"],
                                             solver["mode"], skill(final, sku)])
                if r["skill_key"] == by_sku[sku]:
                    all_matched.append((tag, r))
        missed = [(tag, r["sku"], r["side"], r["failure"]) for tag, r in all_matched
                  if not r["success"]]
        unique = {(r["sku"], r["side"], r["seed"]) for tag, r in all_matched}
        print("All matching recipes:", len(all_matched), "records,", len(unique),
              "different initial conditions,", len(missed), "failures", missed[:12])
        if args.require_pass:
            check(not missed, "failed matching trials, including those outside the schedule")
    if args.require_pass:
        check(counts["clean"] == 36, "some SKUs failed")


if __name__ == "__main__":
    main()
