"""Overlay the verified order and recorded stage ledger. No scene synthesis."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import cv2,json,numpy as np,sys,functools
d=Path(sys.argv[1])
order=Path(sys.argv[2])
utterance=json.loads((order/'input.json').read_bytes())[-1]['content']
tasks=json.loads((order/'tasks.json').read_bytes())
stages=dict(start='接收订单',arrival='接收订单',base='底盘进站',lift='升降柱调整',inspect='目标姿态检测',
    recover='倒伏目标 · 扶正抓取',carry='持物移向篮筐',lower='降低放置高度',open='松开夹爪',settle='检查入篮',
    home='机械臂复位',back_out='退出货位',aisle='切换货列',standby='调整待机姿态',pick='传统视觉抓取')
names={'BlackCoffeeCan':'黑咖啡罐','PlumWineBottle':'梅酒瓶'}
@functools.lru_cache(None)
def panel(index,phase):
    box=Image.new('RGB',(640,480),'#102134')
    g=ImageDraw.Draw(box)
    def label(x,y,s,size,color='#f6fbff'):
        font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc',size,index=2)
        assert g.textlength(s,font=font)<640-x
        g.text((x,y),s,font=font,fill=color)
    label(30,20,'商超拣货   /   Agent 调度',23,'#7cd9ca')
    label(30,72,utterance,31)
    g.line((30,139,610,139),fill='#446071',width=2)
    for i,t in enumerate(tasks):
        l,c,r=t['slot'].split('-')
        fg='#ffe09f' if i==index else '#bacbd7'
        y=159+58*i
        label(32,y,f'{i+1:02d}    '+names[t['sku']],26,fg)
        label(325,y,f'第{l}层   第{c}列   第{r}排',24,fg)
    g.rectangle((0,357,640,480),fill='#17364b')
    label(30,390,stages[phase],32,'#97f6da')
    return np.asarray(box)[:,:,::-1].copy()
cam=cv2.VideoCapture(str(d/'scene.mp4'))
assert cam.isOpened()
dest=d/'order_review.mp4'
if dest.exists():raise FileExistsError(dest)
writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),cam.get(cv2.CAP_PROP_FPS),(1920,960))
assert writer.isOpened()
try:
    for n,line in enumerate((d/'frames.jsonl').open()):
        k,i,stage,base,palm=json.loads(line)
        ok,frame=cam.read()
        if not ok or k!=n:raise ValueError('video ledger mismatch')
        frame[:480,1280:]=panel(i,stage)
        writer.write(frame)
    assert not cam.read()[0]
    print(n+1)
finally:
    writer.release()
    cam.release()
