from review_hd96 import root, hist, end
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
ticks=np.array([row["tick"] for row in hist])
def state(n):
    return hist[np.searchsorted(ticks,n*5-1,side="right")-1]
focal=540/np.tan(.455/2)
def center(n,h):
    s=state(n)
    return (round(960+focal*(s["y_mm"][1]/1000+.215+h*s["axis_y"][1])/.4),
            round(540-focal*(1.37978+h-.0-1.455)/.4))
def read(n):
    bgr=cv2.imdecode(np.fromfile(root/f"{n:05d}.jpg",np.uint8),cv2.IMREAD_COLOR)
    assert bgr.shape==(1080,1920,3)
    return bgr
@lru_cache(None)
def band(top,bottom,tag):
    im=Image.new("RGB",(1920,166),"#0E1C2B")
    d=ImageDraw.Draw(im)
    d.text((40,44),top,font=font(39),fill="white",anchor="lm")
    d.text((1880,44),tag,font=font(31),fill="#6BE9E0",anchor="rm")
    d.text((40,127),bottom,font=font(31),fill="white",anchor="lm")
    d.text((1880,127),"左：过道     /     右：货架内侧",font=font(26),fill="#ACBED1",anchor="rm")
    return np.asarray(im)[:,:,::-1]
def notes(n,top,bottom,tag):
    b=read(n)
    strip=band(top,bottom,tag)
    b[:88]=strip[:88]
    b[-78:]=strip[88:]
    x=center(2930,0)[0]
    for y in range(145,945,24):
        cv2.line(b,(x,y),(x,y+11),(245,245,245),3,cv2.LINE_AA)
    a,c=center(n,.008),center(n,.143)
    cv2.line(b,a,c,(10,22,33),9,cv2.LINE_AA)
    cv2.line(b,a,c,(55,206,255),5,cv2.LINE_AA)
    for p in [a,c]:
        cv2.circle(b,p,9,(55,206,255),-1,cv2.LINE_AA)
    return b

assert end==3133
orig=encoder("return-1080p.mp4")
for n in range(2850,end+1):
    orig.stdin.write(read(n).tobytes())
orig.stdin.close()
assert orig.wait()==0
ann=encoder("rear-bottle-explained.mp4")
def send(b,count):
    raw=b.tobytes()
    for _ in range(count):
        ann.stdin.write(raw)
def shot(n):
    if n<2957:
        return notes(n,"01    第一瓶从左侧返回，注意中间的第二瓶","黄线：第二瓶瓶轴投影     白虚线：回架前的竖直参考线","侧视  /  原速")
    if n<3065:
        return notes(n,"02    第二瓶开始晃动，和右侧第三瓶发生接触","观察黄色轴线的上端：向左偏，表示瓶口向过道一侧倾斜。","侧视  /  1/4 速")
    return notes(n,"03    第二瓶向左倾斜，第一瓶停在原位外侧","继续向内放回，预计瓶身会重叠约 2.9 毫米。夹爪保持闭合。","侧视  /  原速" if n!=end else "保护停止  /  定格")
for n in range(2880,end+1):
    b=shot(n)
    send(b,4 if 2957<=n<3065 else 1)
    if n in (2930,3000,end):
        cv2.imencode(".png",b)[1].tofile(root/f"frame-{n}.png")
send(shot(end),60)
ann.stdin.close()
assert ann.wait()==0
for p in root.glob("*.mp4"):
    cap=cv2.VideoCapture(str(p))
    count=0
    while True:
        ok,b=cap.read()
        if not ok:break
        assert b.shape==(1080,1920,3) and b.std()>8
        count+=1
    assert count==int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(p,count,cap.get(cv2.CAP_PROP_FPS))
    cap.release()
