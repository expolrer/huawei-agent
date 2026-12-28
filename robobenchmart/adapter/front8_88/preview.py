import numpy as np, subprocess,sys
from PIL import Image,ImageDraw,ImageFont
p=np.load(sys.argv[1])
head,wrist=p['head_rgb'],p['wrist_rgb']
font=lambda size:ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size,index=2)
large,small=font(29),font(21)
start=86
end=len(head)
proc=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x800','-r','20','-i','-','-vf','fps=30','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',sys.argv[2]],stdin=subprocess.PIPE)
for i in range(start,end):
    im=Image.new('RGB',(1280,800),'#101924')
    d=ImageDraw.Draw(im)
    phase=['正对目标 · 伸入','闭爪','持物退架','退架后持稳','传统控制 · 接续验证'][p['phase'][i]]
    clr='#66e5c0' if i<265 else '#ffc666'
    d.text((24,13),'可口可乐   /   88 满架仿真示教',font=large,fill='white')
    d.text((1250,34),phase,font=large,fill=clr,anchor='rm')
    for j,(a,label) in enumerate([(head,'头部左相机'),(wrist,'腕部相机')]):
        x=16+632*j
        im.paste(Image.fromarray(a[i]).resize((616,616),Image.Resampling.BICUBIC),(x,70))
        d.text((x+5,697),label,font=small,fill='#cedaea')
    d.text((1250,712),f'{(i-start)/20:.2f} s   /   {(end-start)/20:.2f} s',font=small,fill='white',anchor='rm')
    d.text((21,742),'候选训练段  |  从预抓取位到交接位' if i<265 else '传统放置起步  |  不计入训练',font=small,fill=clr)
    d.rectangle((16,782,1264,787),fill='#394956')
    d.rectangle((16,782,16+1248*(i-start+1)/(end-start),787),fill=clr)
    proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
