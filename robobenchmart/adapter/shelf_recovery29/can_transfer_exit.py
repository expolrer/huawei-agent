"""CPU-only rigid payload exit screening. Never certifies recovery."""
import ast
import contextlib
import fcntl
import io
import json
from pathlib import Path
import sys
import traceback

from audit_multi_pose import CAN_BUNDLE, CAN_CASES, FIXTURES, checked, sources
from audit_can_pixels import run

here = Path(__file__).resolve().parent
job = here.parent / "canPoses29.mjScBIzb"


def plan():
    sources(job, CAN_BUNDLE)
    data = checked(job.parent / "canVisual29.fBwzVgeL/visual.jsonl",
                   "d127efba9ff16f7aec82b8e855d50555dacb635678e4013ac2eab461f84aa6b1")
    rows = [json.loads(line) for line in data.splitlines()]
    keys = {(sku, i) for sku in CAN_CASES for i in range(len(FIXTURES))}
    if len(rows) != len(keys) or {(r["case"], r["index"]) for r in rows} != keys:
        raise ValueError("fixture coverage")
    for r in sorted(rows, key=lambda x: (x["case"], x["index"])):
        sides = [s[0] for s in r.get("geometry", []) if len(s) == 4
                 and isinstance(s[3], list) and len(s[3]) == 3
                 and all(p["status"] == "bilateral" for p in s[3])]
        yield dict(case=r["case"], index=r["index"], disturbance=r["disturbance"],
                   eligible=sides if r["disturbance"] == "clear" else [])


if __name__ == "__main__":
    rows = list(plan())
    if sys.argv[1:2] in (["--high"], ["--center"]):
        high = sys.argv[1] == "--high"
        rows = [dict(r, rise_mm=75 if high else 30, lift="exit" if high else "center_exit")
                for r in rows if r["case"] == "GrapefruitSodaCan"]
        del sys.argv[1]
    if sys.argv[1:] == ["--check"]:
        print([(r["case"], r["index"]) for r in rows if r["eligible"]])
        sys.exit(0)
    if sys.argv[1:] != ["--run"] or here != Path.cwd():
        raise ValueError("unexpected invocation")
    with (here / "transfer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (here / "exit.jsonl").open("x") as out:
            for row in rows:
                if row["eligible"]:
                    buf = io.StringIO()
                    try:
                        trial = job / f"fixture_{row['index']}"
                        with contextlib.redirect_stdout(buf):
                            run(trial, filter_shelf=True, transfer=True, shape_tilt=True,
                                lift=row.get("lift","exit"), only=row["case"], rise_mm=row.get("rise_mm",30))
                        name, sku, _, _, raw = buf.getvalue().strip().split(" ", 4)
                        if (name, sku) != (trial.name, row["case"]):
                            raise ValueError("case mismatch")
                        row["geometry"] = ast.literal_eval(raw)[3]
                    except Exception:
                        row.update(error=traceback.format_exc(), raw=buf.getvalue())
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
