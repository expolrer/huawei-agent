"""Planner-only external-fall replay. One fixed entry per initial pose."""
import json
from pathlib import Path
import subprocess
import sys

from coffee_reference import reference, checked, FRAMES_SHA


def preflight(parent):
    data = checked(parent/"coffeePose29.M57BIkDU/coffee.jsonl",
                   "66e88ce834f21e85c7800d7c81341427b3b0a85f0b24504ae927bfdb9e4d0aa2")
    rows = [json.loads(line) for line in data.splitlines()]
    if [r["index"] for r in rows] != list(range(5)):
        raise ValueError("incomplete screen")
    for i,r in enumerate(rows):
        reference(parent/"canPoses29.mjScBIzb", i)
        if (r["frames"] != FRAMES_SHA[i] or r["arm_commands"] != 0
                or sorted(x[0] for x in r["routes"]) != [-1,1]):
            raise ValueError("invalid screen")
        for _,n,err,pads in r["routes"]:
            if (n != 24 or err != 0 or sorted(p["offset_mm"] for p in pads) != [-1,0,1]
                    or any(p["status"] != "bilateral" for p in pads)):
                raise ValueError("invalid closure")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    preflight(here.parent)
    if sys.argv[1:] == ["--check"]:
        print("verified five camera fixtures")
        sys.exit()
    if (here != Path.cwd() or len(sys.argv) != 8 or sys.argv[1] != "29"
            or sys.argv[4:7] != ["--cases","BlackCoffeeCan","--can-planner-screen"]):
        raise ValueError("invalid screen invocation")
    for i in range(5):
        folder = here/f"fixture_{i}"
        folder.mkdir()
        with (folder/"trial.log").open("xb") as log:
            subprocess.run([sys.executable,"-Bu",here/"stock_contact_audit.py",*sys.argv[1:],
                            "--coffee-screen",str(i)], cwd=folder, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=1200)
        doc = json.loads((folder/"vision/full_shelf_visual_readback.json").read_bytes())
        t, = doc["trials"]
        v = t["active_view"]
        if (doc["loaded_product_actors"] != 108 or t["case"] != "BlackCoffeeCan"
                or t["fixture_audit_only"]["index"] != i or t["disturbance_source"] != "external_impulse"
                or v["arm_commands"] != 0 or v["closure_commands"] != 0 or v.get("motion_authorized",False)):
            raise ValueError("invalid planner-only replay")
        print(i,v["status"],v.get("reason"),flush=True)
