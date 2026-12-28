from sim import *
from grid import labels
import csv
results=json.load(open('replay/all.json'))
assert len(results)==36
with open('results.csv','w',encoding='utf-8-sig',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('\u5e8f\u53f7 \u5546\u54c1 \u578b\u53f7 \u5c42 \u5217 \u8d28\u91cfkg \u5de5\u4f4d\u5e95\u76d8X_m \u5de5\u4f4d\u5e95\u76d8Y_m \u822a\u5411rad \u5347\u964d\u67f1m \u521d\u59cb\u6700\u5927\u8bef\u5deemm \u7b2c86\u5e27\u8bef\u5deemm \u4ea4\u63a5\u7a97\u53e3\u8fbe\u6807 \u672b\u5e27\u53cc\u6307\u63a5\u89e6\u4e14\u9000\u67b6 \u6301\u7eed\u53cc\u6307\u63a5\u89e6 \u672b\u5e27\u9000\u67b6\u51c0\u7a7amm \u9996\u6b21\u843d\u5730\u52a8\u4f5c\u5e8f\u53f7 \u90bb\u54c1\u63a5\u89e6 \u5cf0\u503c\u5355\u6307\u9a71\u52a8\u529bN \u91c7\u6837\u5355\u6307\u6cd5\u5411\u529b\u5cf0\u503cN \u91cd\u8dd1\u6700\u5927\u72b6\u6001\u5dee'.split())
    for i,r in enumerate(results):
        z=np.load('replay/%02d.npz'%i)
        confirm=np.load('confirm/%02d.npz'%i)
        assert z['qpos'].shape==(318,771) and z['forces'].shape==(317,2) and z['metrics'].shape==(317,6)
        err=max(abs(z[k]-confirm[k]).max() for k in z.files)
        assert err<1e-6,(i,err)
        assert r['max_finger_drive_N']<=50.000001
        m,d=setup()
        d.qpos[:]=z['qpos'][86]
        mj.mj_kinematics(m,d)
        dev=np.max(np.linalg.norm(d.xpos[[m.body(n).id for n in armnames]]-r['origin']-ref['refpos'][86],axis=1))*1000
        writer.writerow([i+1,labels[i],r['sku'],i//12+2,i%12+1,stock[3*i]['mass'],*r['base'],r['initial_error_mm'],dev,*['\u662f' if r[k] else '\u5426' for k in ['exit','bilateral_at_end','continuous']],r['end_clear_mm'],r['events']['dropped_floor'][0]+1 if 'dropped_floor' in r['events'] else '',int('target_neighbor' in r['events']),r['max_finger_drive_N'],r['peak_sampled_contact_N'],err])
print('verified')
for k in ['retained','exit','continuous','bilateral_at_end']:
 print(k,sum(r[k] for r in results))
print('maximum sampled normal',max(r['peak_sampled_contact_N'] for r in results))
print('intersection',sum(r['continuous'] and r['peak_sampled_contact_N']<=50 for r in results))
print('floor',[(r['id']+1,r['events']['dropped_floor'][0]+1) for r in results if 'dropped_floor' in r['events']])
