"""One-shot continuation of the pinned simulation development baseline."""
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys

root=Path('/work/operator/workspace/dexgraspvla_front8_v01')
code=root/'code.b4FNQRad'
batch=root/'front400_v2/dev_controls'
base=batch/'matched_base03'
log=root/'matched_base03.log'
audit=Path(__file__).with_name('audit_offset_pairs.py').resolve()
target=root/'matched_route01.log'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    if not __debug__ or Path.cwd()!=root or 'PYTHONOPTIMIZE' in os.environ:
        raise RuntimeError('unexpected environment')
    assert os.environ['DEV_MATCHED_BASE']==os.environ['DEV_MATCHED_ROUTE']=='1'
    assert not target.exists() and not (batch/'matched_route01').exists()
    assert digest(code/'code.sha256')=='8e4a30b344e9cde36d39b862560c8ab28afed15e1ca2ae280ae45c6346675598'
    subprocess.run(['sha256sum','--quiet','-c','code.sha256'],cwd=code,check=True)
    assert digest(root/'code.fSViFJ9m/audit_paired_holdout.py')=='7a1ffd07ec01bcd49faac4844593d5776ae632d221e9adb6b85d3fb8cd6068bf'
    assert digest(root/'code.btHLrM9l/paired_holdout.py')=='204d9caf7bbef87a8178b6bfd4631d5a72ee938d4b7cdbec9c906f45e8e92787'
    assert digest(base/'protocol.json')=='821cef2b4703617b447e48d77f51780da10637f5f7c5083ec44e8fedcfd18870'
    assert digest(audit)==sys.argv[2]


def audit_pairs():
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    del env['DEV_MATCHED_ROUTE']
    subprocess.run([sys.executable,'-B',audit,'--matched-base'],env=env,check=True,timeout=1800)


def completed():
    sha=digest(base/'results.json')
    assert log.read_text().splitlines()[-1]=='finished '+sha
    records=json.loads((base/'results.json').read_bytes())
    assert set(records)=={'transfer_nominal','transfer_double'}
    for condition,rows in records.items():
        assert [r['id'] for r in rows]==list(range(180))
        assert [r['seed'] for r in rows]==list(range(2026150000,2026150180))
        for r in rows:
            path=base/condition/'lift8'/format(r['id'],'03d')/'result.json'
            assert digest(path)==r['hashes']['result.json']
    return sha


if __name__=='__main__':
    verify()
    fd=os.pidfd_open(1744219)
    proc=Path('/proc/1744219')
    assert proc.joinpath('stat').read_text().split()[21]=='12853711'
    assert proc.joinpath('cwd').resolve()==root and proc.joinpath('fd/1').resolve()==log
    assert proc.joinpath('fd/3').resolve()==root/'collect.lock'
    assert proc.joinpath('cmdline').read_bytes().split(b'\0')[1:]==[b'-B',b'code.b4FNQRad/repair_fresh.py',b'--run',b'']
    if sys.argv[1]=='--check':
        audit_pairs()
        sys.exit()
    assert sys.argv[1]=='--follow'
    print('watching baseline pidfd',1744219,flush=True)
    if not select.select([fd],[],[],8*3600)[0]:
        raise TimeoutError('baseline still live')
    os.close(fd)
    verify()
    sha=completed()
    audit_pairs()
    verify()
    assert completed()==sha
    print('baseline verified',sha,flush=True)
    with target.open('xb') as stream:
        os.dup2(stream.fileno(),1)
        os.dup2(stream.fileno(),2)
    os.execv(sys.executable,[sys.executable,'-B',str(code/'repair_fresh.py'),'--run'])
