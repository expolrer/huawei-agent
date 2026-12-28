"""Recompute the published OpenNero holdout and external-push comparisons."""
import ast
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PPO = ROOT / "reports/ppo"
UP = ROOT / "reports/upright"
SOLVER = ROOT / "nero3020_standby/vsolve33"
SIM = ROOT / "nero3020"
LIMITS = dict(tilt=5, err_m=.015, motion_m=.002, drift_m=.003, peak_force_N=50)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check_trial(row, **extra):
    key = row["seed"]
    require(row["success"] in ("True", "False"), key)
    passed = row["success"] == "True"
    require(passed == (row["failure"] == ""), f"inconsistent failure at {key}")
    if passed:
        require(row["grip"] == "True", f"no grasp at {key}")
        for field, limit in {**LIMITS, **extra}.items():
            require(0 <= float(row[field]) <= limit, f"{field} at {key}")
    return passed


def check_panels(data):
    falls = ROOT / "watch88_1227/falls.json"
    require(digest(falls) == data["gates"], "holdout start hash")
    starts = {r["seed"]: r for batch in read(falls) for r in batch}
    require(len(starts) == 180 and {(r["sku"], r["kind"]) for r in starts.values()}
            == {(s, k) for s in range(36) for k in range(5)}, "holdout coverage")
    support = (ROOT / "turn88_eval1/support.py").read_text("utf8")
    support = (support.replace("turn88_ppo1", "turn88_ppo2").replace("N==9", "N==18")
               .replace("for part88 in range(4):", 'for part88 in job["parts"]:'))
    require(hashlib.sha256(support.encode()).hexdigest() == data["support"], "panel source")
    records = rows(PPO / "holdout.csv")
    require(len(records) == 360 and len(data["panels"]) == 2, "holdout size")
    outcomes = []
    for panel in data["panels"]:
        step = panel["step"]
        batch = [r for r in records if int(r["step"]) == step]
        require(len(batch) == panel["n"] == len(starts)
                and {int(r["seed"]) for r in batch} == starts.keys(), f"seed set {step}")
        good = set()
        for r in batch:
            seed = int(r["seed"])
            require(all(float(r[k]) == starts[seed][k] for k in ("heading", "sku", "kind")),
                    f"start mismatch {step}/{seed}")
            if check_trial(r, neighbour_deg=1, wrist_end_deg=5, wrist_max_deg=8,
                           mouth_release_deg=8):
                require(float(r["stand_s"]) == 1, f"stand duration {step}/{seed}")
                good.add(seed)
        require(len(good) == panel["success"], f"success {step}")
        for key, n in (("sku", 36), ("kind", 5)):
            count = Counter(starts[i][key] for i in good)
            require({str(k): count[k] for k in range(n)} == panel["by_" + key], key)
        require([k for k in range(36) if panel["by_sku"][str(k)] == 5] == panel["all5"],
                "all directions")
        require(Counter(r["failure"] for r in batch if r["failure"]) == panel["failures"],
                f"failure counts {step}")
        print(f"PPO {step}: {len(good)}/{len(batch)}, all five: {panel['all5']}")
        outcomes.append(good)
    a, b = outcomes
    print(f"Paired holdout: kept {len(a & b)}, gained {len(b - a)}, lost {len(a - b)}")


def check_training(data):
    train = rows(PPO / "training.csv")
    meta = data["training"]
    require([int(r["updates"]) for r in train] == list(range(meta["window_start"],
                                                            meta["update"] + 1)), "updates")
    require(len(train) == 20 and train[-1]["sha"] == meta["snapshot"], "training snapshot")
    for r in train:
        groups = ("control", "diagonal", "reverse")
        require(sum(int(r[g + "_n"]) for g in groups) == int(r["samples"]), "sample count")
        require(sum(int(r[g + "_ok"]) for g in groups) == int(r["success"])
                <= int(r["gripped"]) <= int(r["samples"]), "training counts")
        for p in data["panels"]:
            if p["step"] == int(r["updates"]):
                require(p["sha"] == r["sha"], "checkpoint mismatch")
    print(f"Training updates {meta['window_start']} to {meta['update']} verified")


def check_external(scene):
    plan_path = SIM / "test213.json"
    plan = read(plan_path)
    require(plan["scene"] == scene, "planner scene")
    for name, sha in plan["code"].items():
        if name not in ("palm.npy", "finger29.npz"):
            require(digest(SOLVER / name) == sha, name)
    workers = read(UP / "external_sources.json")
    cases = None
    for variant in ("axsoft_2241", "axsplit_2320", "axbelt_2320", "axpitch_2332"):
        source = SIM / (variant + ".py")
        require(digest(source) == workers[variant], variant)
        tree = ast.parse(source.read_bytes())
        manifest = json.loads(next(node.value.args[0].value for node in ast.walk(tree)
                                   if isinstance(node, ast.Assign) and any(
                                       isinstance(t, ast.Name) and t.id == "cases"
                                       for t in node.targets)))
        require(cases is None or cases == manifest, "push cases differ")
        cases = manifest
    require(len(cases) == 10 and all(c["sha"] == digest(plan_path) for c in cases),
            "push plan mismatch")
    expected = {(c["label"], c["seed"] + 19 * c["idx"], c["idx"]) for c in cases}
    trials = rows(UP / "external.csv")
    require({r["variant"] for r in trials} == workers.keys(), "push variants")
    scores = {}
    for name in workers:
        batch = [r for r in trials if r["variant"] == name]
        require(len(batch) == len(expected) == 10 and all(int(r["sku"]) == 10 for r in batch)
                and {(r["reference"], int(r["seed"]), int(r["idx"])) for r in batch}
                == expected, name)
        scores[name] = sum(check_trial(r, wrist_peak=5, mouth_peak=8) for r in batch)
    print(f"Push tests: {len(workers)} variants, 10 shared starts, best {max(scores.values())}/10")


def verify_progress():
    data = read(PPO / "summary.json")
    require(data["scene"] == read(SOLVER / "scene.json")["version"], "PPO scene")
    check_panels(data)
    check_training(data)
    check_external(data["scene"])


if __name__ == "__main__":
    verify_progress()
