"""Reconstruct the two original references independently from the station logs."""
import json
import numpy as np


def check_reference(data,job,profile,errors,scale,station,ref,original):
    base=data/'dev_controls/matched_base03'
    assert ref['job']==station['job']==job
    assert ref['trace']==profile['trace_sha256']==station['lock']['trace_sha256']
    np.testing.assert_allclose(errors,ref['errors'],rtol=0,atol=1e-12)
    lifts=[]
    name=f"{job['id']:03}"
    for condition in ('transfer_nominal','transfer_double'):
        folder=base/condition
        old=json.loads((folder/'lift8'/name/'station.json').read_bytes())
        assert old['job']==job and old['errors']==station['errors']==ref['errors']
        assert old['lock']['trace_sha256']==ref['trace']
        line,=[s for s in (folder/(name+'.log')).read_text().splitlines()
               if s.startswith('foot correction [')]
        correction=np.fromstring(line.split('[')[1].split(']')[0],sep=' ')
        assert correction.shape==(3,) and abs(correction).max()<.03
        lift=old['lock']['lift_reference_m']
        # Logged correction uses numpy's eight decimal places (metres).
        assert abs(profile['lift_m']+correction[2]+errors[3]-lift)<=5.01e-9
        lifts.append(lift)
    assert scale in (1,2) and abs(original-lifts[scale-1])<=5.01e-9
    assert ref['lifts']==lifts and station['lock']['lift_reference_m']==lifts[0]
    return lifts[0]
