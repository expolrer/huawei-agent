import hashlib, json, subprocess, tarfile, io
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path("Yogurt-HD-DyS9ZdJT")
root.mkdir(exist_ok=True)
remote = "/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96/runs_96/yogurt_hd96.DyS9ZdJT/side"
subdir = "YogurtDrinkBottle_yogurt_side_impulse_1.00/side_hd"
ssh = ["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","operator@192.0.2.60"]
report = "full_shelf_visual_readback.json"
if not (root/"verified.json").exists():
    files = report+" "+subdir+"/0[23]*.jpg"
    hashes = subprocess.check_output(ssh+["cd "+remote+" && sha256sum "+files]).decode().splitlines()
    hashes = {n:h for h,n in (row.split() for row in hashes)}
    stream = subprocess.Popen(ssh+["cd "+remote+" && tar cf - "+files],stdout=subprocess.PIPE)
    done = set()
    with tarfile.open(fileobj=stream.stdout, mode="r|") as tf:
        for f in tf:
            assert f.isfile() and f.name in hashes and f.name not in done
            data = tf.extractfile(f).read()
            assert hashlib.sha256(data).hexdigest()==hashes[f.name]
            (root/Path(f.name).name).write_bytes(data)
            done.add(f.name)
    assert stream.wait()==0 and done==set(hashes)
    (root/"verified.json").write_text(json.dumps(hashes,indent=2))
r=json.loads((root/report).read_text())["trials"][0]["active_view"]["physical"]
print(r["status"],r.get("reason"),r["home"].get("endpoint_checks"),flush=True)
hist=r["row_history_audit_only"]
end=hist[-1]["command"]
assert all((root/f"{t:05d}.jpg").exists() for t in range(2850,end+1))
print("frames",end-2849,"states",[(x["command"],x["axis_y"][1]) for i,x in enumerate(hist) if i and x["sleep"]!=hist[i-1]["sleep"]],flush=True)
if __name__=="__main__" and "rear" not in r.get("reason","") and "endpoint" not in r.get("reason",""):
    raise RuntimeError("inspect new result")
