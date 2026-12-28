import ast, hashlib, io, subprocess, tarfile
from pathlib import Path
here=Path(__file__).resolve().parent
project=here.parent
shelf=project/"shelf_recovery29"
files={p.name:p.read_bytes() for p in here.glob("*.py") if p.name!="stage.py"}
for name in ("collect_depth_grasp_pilot","depth_grasp_contract","collect_fixed_arm","train_depth_grasp_dit","depth_grasp_action_encoding"):
    files[name+".py"]=(project/(name+".py")).read_bytes()
for p in (shelf/"frozen_fixture/frame_consistent_planner.py",shelf/"unified_transport_math.py"):
    files[p.name]=p.read_bytes()
src=(shelf/"collect_unified_transport.py").read_text(encoding="utf8")
guards=[ast.get_source_segment(src,f) for f in ast.parse(src).body if isinstance(f,ast.FunctionDef) and f.name in ("contact_depths","validate_contact_escape")]
assert len(guards)==2
files["guards.py"]=("import numpy as np\nfrom mplib.collision_detection.fcl import CollisionRequest\nCONTACT_REQUEST=CollisionRequest(num_max_contacts=100,enable_contact=True)\n"+"\n".join(guards)).encode()
for name,b in files.items():compile(b,name,"exec")
files["code.sha256"]="".join(hashlib.sha256(b).hexdigest()+"  "+n+"\n" for n,b in sorted(files.items())).encode()
buf=io.BytesIO()
with tarfile.open(mode="w:gz",fileobj=buf) as tar:
    for n,b in files.items():
        i=tarfile.TarInfo(n); i.size=len(b);tar.addfile(i,io.BytesIO(b))
subprocess.run(["ssh","-T","-o","BatchMode=yes","operator@192.0.2.114",'cd ~/workspace/dexgraspvla_front8_v01 && d=$(mktemp -d code.XXXXXXXX) && cd "$d" && tar xzf - && sha256sum --quiet -c code.sha256 && pwd'],input=buf.getvalue(),check=True)
