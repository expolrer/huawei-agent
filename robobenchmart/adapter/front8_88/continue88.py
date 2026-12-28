"""Continue untouched seeds with frozen collector; record physical rejections, never promote them."""
from pathlib import Path
import hashlib
import sys

source = Path(__file__).resolve().parent.parent/'code.oKehsEpM/pipeline88.py'
raw = source.read_bytes()
assert hashlib.sha256(raw).hexdigest() == '2924e765be235c741447f101dca8b6d3117a529bfebb0ae7e31b31954bf4d796'
code = raw.decode()
def physical(log):
    return log.read_text(errors='replace').strip().splitlines()[-1].startswith(
        'collect_depth_grasp_pilot.Rejected: unexpected physical contact ')

if __name__ == '__main__':
    sys.path.insert(0,str(source.parent))
    exec(compile(code.split("run('accepted',pilots)")[0],str(source),'exec'),globals())
    sp.run(['sha256sum','--quiet','-c','code.sha256'],cwd=here,check=True)
    rejected={}
    def collect(g):
        for i in sorted(range(400),key=lambda j:(j%50,j//50)):
            if 1+(i+i//50)%2!=g:continue
            d=out/'accepted'/f'{i:03}'
            if not d.exists():
                try: one(g,i,'accepted')
                except RuntimeError:
                    if not d.is_dir() or (d/'result.json').exists():raise
            if (d/'result.json').exists():
                rec=json.loads((d/'result.json').read_bytes())
                assert rec['passed'] and rec['id']==i and rec['actor']==rows[i]['actor']
                assert rec['sha256']==digest(d/'ep.npz')
                continue
            log,=(out/'logs').glob(f'accepted-{i:03}-*.log')
            assert physical(log) and (d/'movie.npz').exists(),i
            rejected[i]=dict(seed=rows[i]['seed'],sku=rows[i]['sku'],log=log.name,sha=digest(log))
            print('rejected',i,rejected[i],flush=True)
    state('collect remaining; training blocked by physical rejects')
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(collect,[1,2]))
    write('physical_rejects.json',rejected)
    state(f'coverage complete; {len(rejected)} rejected; no training')
