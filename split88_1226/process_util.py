"""Keep only the second measured update's pmon samples, labelled by task."""
from pathlib import Path as P
import csv,json,statistics as st,os
os.chdir(P(__file__).resolve().parent)
b=json.loads(P('benchmark.json').read_bytes())
r=b['new_runs'][-1];a=r['start_cn'][11:19];z=r['end_cn'][11:19]
tasks={(0,3361863):'ppo_0',(1,3361864):'ppo_1',(2,3361785):'DexGraspVLA',(2,3256332):'co_tenant'}
rows=[]
for line in P('sm.log').read_text().splitlines():
 t=line.split()
 if len(t)<13 or not t[1].isdigit() or not t[2].isdigit() or not a<t[0]<=z:continue
 k=int(t[1]),int(t[2])
 if k not in tasks:continue
 rows.append([t[0],k[0],tasks[k],int(t[4]) if t[4].isdigit() else None,int(t[10]) if t[10].isdigit() else None])
report={}
for label in tasks.values():
 part=[s for s in rows if s[2]==label];sm=[v[3] for v in part if v[3]!=None]
 if not sm:continue
 report[label]=dict(rows=len(part),nonmissing=len(sm),start=part[0][0],end=part[-1][0],mean_sm_pct=st.mean(sm),max_sm_pct=max(sm),peak_MiB=max(s[4] for s in part if s[4]!=None))
print(report)
if r['updates']==34:
 assert len(report)==4 and min(p['rows'] for p in report.values()) > r['elapsed']*.85 and min(p['nonmissing']/p['rows'] for p in report.values())>.75
 with open('sampled_processes.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['time_CST','gpu','role','sm_percent','fb_MiB']);w.writerows(rows)
 P('process_util.json').write_text(json.dumps(dict(update=r['updates'],from_cn=r['start_cn'],to_cn=r['end_cn'],pmon=report),indent=2))
