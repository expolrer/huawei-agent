from pathlib import Path
import sys,json,subprocess as sp,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
folder=Path(sys.argv[1])
poses=json.loads(Path('aligned_stations.json').read_bytes())['poses']
demo='--test' in sys.argv
out=folder/('test.mp4' if demo else 'grid.mp4')
assert not out.exists()
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',23)
cells=[]
rows=[]
for i,r in enumerate(poses):
    path=folder/('00' if demo else f'{i:02d}')
    passed=(path/'pass.json').exists()
    with np.load(path/'movie.npz') as m:
        a,b=m['head_rgb'],m['wrist_rgb']
        s=min(86,len(a)-1)
        imgs=np.concatenate([a[s:],b[s:].repeat(2,0+1).repeat(2,2)],axis=2)
        assert imgs.shape[1:]==(256,512,3)
        cells.append(imgs)
        info=json.loads((path/'pass.json').read_bytes()) if passed else {}
        rows.append(dict(id=i,sku=r['case'],level=r['level'],column=r['column'],frames=len(imgs),passed=passed,**info))
print([len(c) for c in cells],flush=True)
w,h=3072,1800
p=sp.Popen(['ffmpeg','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','20','-i','-','-r','30','-c:v','libx264','-threads','4','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=sp.PIPE)
grid=Image.new('RGB',(w,h),'#0b1927')
d=ImageDraw.Draw(grid)
for i,r in enumerate(rows):
    x,y=i%6*512,i//6*300
    title={'cola':'Coca-Cola','lit':'Lit'}.get(r['sku'],r['sku'])
    d.text((x+10,y+4),f"{r['level']}-{r['column']:02}   {title}",fill='white',font=font)
    d.text((x+423,y+4),'通过' if r['passed'] else '未通过',fill='#72eac8' if r['passed'] else '#ff977a',font=font)
base=np.array(grid)
for t in range(max(map(len,cells))+20):
    for i,a in enumerate(cells):
        x,y=i%6*512,i//6*300
        if t<len(a):
            base[y+40:y+296,x:x+512]=a[t]
            base[y+296:y+299,x:x+int(511*(t+1)/len(a))]=[93,202,241]
    p.stdin.write(base.tobytes())
p.stdin.close()
assert p.wait()==0
out.with_suffix('.json').write_text(json.dumps(rows,indent=2))
print(hashlib.sha256(out.read_bytes()).hexdigest())
