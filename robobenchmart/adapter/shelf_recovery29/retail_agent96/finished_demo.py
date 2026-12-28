"""Time-compress transit and long waits, retain closure, release, and upright pick at recorded speed."""
import cv2,json,sys,subprocess,itertools,imageio_ffmpeg,hashlib
from pathlib import Path
d=Path(sys.argv[1])
src=d/'order_review.mp4'
dst=d/'order_demo.mp4'
if dst.exists():raise FileExistsError(dst)
from verify_order import verify
from bottle_audit import proof
print(verify(d.parent),proof(d.parent),flush=True)
ledger=[json.loads(s) for s in (d/'frames.jsonl').read_text().splitlines()]
capture=cv2.VideoCapture(str(src))
fps=capture.get(cv2.CAP_PROP_FPS)
assert fps==20 and int(capture.get(cv2.CAP_PROP_FRAME_COUNT))==len(ledger)
encoder=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1920x960','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],stdin=subprocess.PIPE)
from PIL import Image,ImageFont,ImageDraw
import numpy as np
from functools import lru_cache
from audit_dispatch import audit
evidence=audit(d.parent)
order=d.parent/'order'
raw=(order/'decoded.txt').read_text().strip()
if raw!='A:2,B:1':raise ValueError(raw)
tasks=json.loads((order/'tasks.json').read_bytes())
if [t['sku'] for t in tasks]!=['BlackCoffeeCan','BlackCoffeeCan','PlumWineBottle']:raise ValueError('items')
@lru_cache(None)
def banner(text):
    bg=Image.new('RGB',(640,61),'#102134')
    g=ImageDraw.Draw(bg)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc',23,index=2)
    if g.textlength(text,font=font)>590:raise ValueError(text)
    g.text((30,18),text,font=font,fill='#85ead5')
    return np.asarray(bg)[:,:,::-1].copy()
def title(index,stage):
    if stage in ('start','arrival'):return 'Qwen2.5  调度   /   '+raw+'    黑咖啡 × 2   梅酒 × 1'
    if stage=='recover' and index==0:return '头部与腕部深度确认倒伏   /   扶正后直接放篮'
    if stage=='inspect':return '到位检查   /   头部与腕部深度观测'
    if stage=='pick':return '传统视觉   /   定位当前货列最前一件'
    if stage in ('base','standby','lift','aisle','back_out'):
        lift=round(tasks[index]['station']['lift_m']*100)
        return f'Agent  调度   /   目标升降高度 {lift} cm'
    return 'Agent  调度   /   第 '+str(index+1)+' 件，共 3 件'
kept=[]
try:
    for (index,stage),block in itertools.groupby(ledger,lambda v:(v[1],v[2])):
        group=list(block)
        for t,row in enumerate(group):
            factor={'start':1,'base':3,'back_out':5,'aisle':7,'lift':3,'inspect':7,'standby':4,'home':5,'lower':3,'carry':4,'recover':5}.get(stage,1)
            if stage=='recover' and 385<=t<=605:factor=1
            if stage=='lower' and len(group)-t<=20:factor=1
            if stage=='settle' and t>40:factor=3
            closing=index==2 and stage=='home' and len(group)-t<=35
            if closing:factor=1
            if not capture.grab():raise RuntimeError('decode failed')
            if t%factor and t!=len(group)-1:continue
            ok,im=capture.retrieve()
            if not ok:raise RuntimeError('decode failed')
            im[:61,1280:]=banner('本轮结果   /   3 件入篮，机械臂复位通过' if closing else title(index,stage))
            cv2.putText(im,f'{factor}x',(25,53),cv2.FONT_HERSHEY_DUPLEX,1.2,(0,0,0),5,cv2.LINE_AA)
            cv2.putText(im,f'{factor}x',(25,53),cv2.FONT_HERSHEY_DUPLEX,1.2,(255,255,255),2,cv2.LINE_AA)
            encoder.stdin.write(im.tobytes())
            kept.append(row[0])
finally:
    capture.release()
    encoder.stdin.close()
    status=encoder.wait()
if status:raise RuntimeError(status)
(d/'demo_frame_ids.json').write_text(json.dumps(kept))
print(len(ledger),len(kept),dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())
