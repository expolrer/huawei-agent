"""Stage a non-executable shelf snapshot and an uncollected front-row manifest."""
import csv, hashlib, io, json, pathlib, subprocess, tarfile
P = pathlib.Path
src = "/work/robot/robobenchmart-dexgraspvla/recovery96_handoff.mERjjfOq/recovery29-96"
dest = "/work/operator/workspace/dexgraspvla_front8_v01"
host = "operator@192.0.2.114"
items = [
    ("CocaColaPETProxy", 77, 275), ("MineralWater", 62, 231),
    ("YogurtDrinkBottle", 56, 145), ("AmberLagerBottle", 61, 232),
    ("GenericRedWineBottle", 69.6, 310), ("BlackCoffeeCan", 54, 105),
    ("TonicWaterCan", 66, 116), ("MonsterEnergyDrink", 70.7, 176)]
def ssh(h, cmd, data=None):
    return subprocess.run(["ssh","-T","-o","BatchMode=yes",h,cmd],input=data,stdout=subprocess.PIPE,check=True).stdout

if __name__=="__main__":
    base="runs_96/visibleBandsCherrySodaCan96.NFP68eZl/vision/"
    assets="shelf_recovery_assets_v01/RoboBenchMart/assets/preprocessed/"
    paths=[base+x for x in ["scene","row_gap3.json","fetch_basket_lift800.urdf"]]+["runs_96/align.4otWrxVl/work/aligned_stations.json"]
    paths += [assets+x+"_rotated.glb" for x in ["monster_energy_drink","duff_can","lit_energy_-_energy_drink_by_mikhail_litvin","fanta_naranja_2l"]]
    blob=ssh("operator@192.0.2.60","tar -C "+src+" -cf - "+" ".join(paths))
    files={}
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        for m in tar:
            if m.isdir(): continue
            assert m.isfile() and not m.name.startswith("/") and ".." not in P(m.name).parts
            files[m.name.removeprefix(base) if m.name.startswith(base) else P(m.name).name]=tar.extractfile(m).read()
    poses=json.loads(files["aligned_stations.json"])["poses"]
    rows=list(csv.DictReader(io.StringIO(files["scene/scene_items.csv"].decode("utf-8-sig"))))
    assert len(rows)==108 and len(poses)==36
    plan=[]
    for i,(sku,width,height) in enumerate(items):
        r,=[x for x in rows if x["asset_name"].endswith("."+sku) and int(x["row_idxs"])==0]
        slot=[1+int(r["board_idxs"]),1+int(r["col_idxs"])]
        station,=[p for p in poses if [p["level"],p["column"]]==slot]
        assert station["case"]==("cola" if not i else sku)
        for j in range(50):
            plan.append(dict(sku=sku,level=slot[0],column=slot[1],row=1,actor=r["actor_name"],width_mm=width,height_mm=height,
                             seed=881000+i*100+j,split="train" if j<40 else "val" if j<45 else "test",status="planned"))
    assert len(set(x["seed"] for x in plan))==400
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=list(plan[0]))
    writer.writeheader()
    writer.writerows(plan)
    files["planned.csv"]=out.getvalue().encode()
    files["README.txt"]=b"Plan only. No demonstrations. Source: "+src.encode()+b"/"+base.encode()+b"\nPreserve source paths for audit; rebase runtime separately. Front item only. Verify perturbations after settling. Keep each rollout and derivatives in one split. 40 train / 5 validation / 5 test per SKU.\n"
    files["SHA256SUMS"]="".join(hashlib.sha256(data).hexdigest()+"  "+name+"\n" for name,data in files.items()).encode()
    buf=io.BytesIO()
    with tarfile.open(mode="w",fileobj=buf) as tar:
        for name,data in files.items():
            m=tarfile.TarInfo(name)
            m.size=len(data)
            tar.addfile(m,io.BytesIO(data))
    print(ssh(host,"mkdir "+dest+" && cd "+dest+" && tar xf - && sha256sum --quiet -c SHA256SUMS && wc -l planned.csv SHA256SUMS",buf.getvalue()))
    P(__file__).with_name("front8_plan88.csv").write_bytes(files["planned.csv"])
