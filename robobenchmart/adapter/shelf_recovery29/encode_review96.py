from pathlib import Path
root=Path('Yogurt-HD-DyS9ZdJT')
import cv2
import numpy as np
import subprocess
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache

ff=r"/work/local/CodexData/Projects/天池北京线下赛/交付/挂杯四种子录像/编码工具/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe"
def encoder(name):
    return subprocess.Popen([ff,"-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s","1920x1080","-r","20","-i","-","-threads","4","-c:v","libx264","-crf","16","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(root/name)],stdin=subprocess.PIPE)
@lru_cache(None)
def font(s):
    return ImageFont.truetype("/work/local/Windows/Fonts/msyhbd.ttc",s)

seq=[('upright','初始位置')]+[('disturbed_%03d'%i,'首瓶受扰') for i in [5,10,20,40,60,80]]+[('recipe_'+k,t) for k,t in [('checkpoint_167','接近首瓶'),('checkpoint_243','调整抓取位置'),('before_close','闭爪前'),('after_close','闭爪后'),('after_trial_lift','试提')]]+[('recipe_retreat_%02d'%i,'退架与转正') for i in range(1,10)]+[('recipe_return_aisle','回架前')]
name="righting-attempt-review.mp4"
out=encoder(name)
for j,(k,t) in enumerate(seq):
    im=Image.new('RGB',(1920,1080),'#102033')
    d=ImageDraw.Draw(im)
    d.text((70,55),'酸奶瓶扶正试验   /   '+t,font=font(48),fill='white')
    d.text((1840,65),f'实录关键帧   {j+1:02d} / {len(seq)}',font=font(36),fill='#6BE9E0',anchor='ra')
    with np.load(root/'stages'/(k+'.npz')) as f:
        for x,key,label in [(120,'head_rgb','头部相机'),(1020,'wrist_rgb','腕部相机')]:
            im.paste(Image.fromarray(f[key]).resize((780,780)),(x,160))
            d.text((x+390,996),label,font=font(38),fill='white',anchor='mm')
    b=np.array(im)[:,:,::-1].tobytes()
    for _ in range(12 if j in range(1,7) or j in range(12,20) else 24): out.stdin.write(b)
v=cv2.VideoCapture(str(root/'return-1080p.mp4'))
assert v.get(5)==20
for i in range(284):
    ok,b=v.read()
    assert ok
    im=Image.new('RGB',(1920,78),'#102033')
    ImageDraw.Draw(im).text((52,12),'侧面连续录像   /   回架' if i<235 else '回架受阻   /   夹爪仍夹持首瓶，未完成放回',font=font(36),fill='white')
    b[:78]=np.asarray(im)[:,:,::-1]
    out.stdin.write(b.tobytes())
for _ in range(36):out.stdin.write(b.tobytes())
out.stdin.close()
assert out.wait()==0
v=cv2.VideoCapture(str(root/name))
n=0
while v.grab():n+=1
print(n,v.get(5))
