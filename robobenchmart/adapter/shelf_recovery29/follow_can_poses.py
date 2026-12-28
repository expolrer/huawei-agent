"""CPU-only audit of the fixed external-impulse batch after writer exit."""
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback
from audit_multi_pose import audit, sources, CAN_BUNDLE, CAN_COUPLE_BUNDLE, finished_groups


def ready(job):
    log=job/'batch.log'
    return log.exists() and log.read_text().splitlines()==[f'{i} 0' for i in range(5)]


def main():
    here=Path(__file__).resolve().parent
    paired=sys.argv[2:]==['--couple']
    assert paired or not sys.argv[2:]
    job=here.parent/('canCouple29.V4nIPzT1' if paired else 'canPoses29.mjScBIzb')
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not (here/'summary.json').exists()
    with (job.parent/(job.name+'.audit.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sources(job,CAN_COUPLE_BUNDLE if paired else CAN_BUNDLE)
        if sys.argv[1]=='--check':
            if paired:
                from audit_can_pixels import run
                assert len(list(audit(job,completed_only=True)))==11
            print('checked',ready(job))
            return
        assert sys.argv[1]=='--run'
        end=time.monotonic()+7200
        writer=Path('/proc/603810' if paired else '/proc/565831')
        while not ready(job) or writer.exists():
            if (job/'batch.log').exists():
                finished_groups((job/'batch.log').read_text())
            if not writer.exists() and not ready(job):
                raise RuntimeError('survey ended without five successful exits')
            if time.monotonic()>=end:
                raise TimeoutError('can survey completion')
            time.sleep(10)
        rows=list(audit(job))
        with (here/'fixtures.json').open('x') as f:
            json.dump(rows,f,allow_nan=False)
        from audit_can_pixels import run
        results=[]
        for i in range(5):
            folder=job/f'fixture_{i}'
            # Keep each failed fit isolated; do not skip the remaining cases.
            for row in rows:
                sku=row['case']
                status=row['trials'][i]['contact']
                entry=dict(case=sku,index=i,disturbance=status)
                if status=='clear':
                    try:
                        stream=io.StringIO()
                        with contextlib.redirect_stdout(stream):
                            run(folder,filter_shelf=True,transfer=True,shape_tilt=True,only=sku)
                        entry['screen']=stream.getvalue().strip()
                        if not entry['screen'].startswith(folder.name+' '+sku+' '):
                            raise ValueError('missing geometry')
                    except Exception:
                        entry['rejection']=traceback.format_exc()
                print(json.dumps(entry),flush=True)
                results.append(entry)
        assert len(results)==(55 if paired else 20)
        with (here/'summary.json').open('x') as f:
            json.dump(results,f,allow_nan=False)


if __name__=='__main__':
    main()
