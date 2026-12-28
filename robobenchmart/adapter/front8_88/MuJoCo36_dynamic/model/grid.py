from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import cv2,subprocess,numpy as np,json,os,sys
cv2.setNumThreads(1)
from functools import lru_cache
rows=json.load(open('replay/all.json'))
labels="\u53ef\u53e3\u53ef\u4e50 \u96ea\u78a7 \u767e\u4e8b\u53ef\u4e50 \u9752\u67e0\u6c14\u6ce1\u6c34 \u5c71\u6cc9\u6c34 \u77ff\u6cc9\u6c34 \u6c64\u529b\u6c34 \u59dc\u6c41\u6c7d\u6c34 \u6a31\u6843\u6c7d\u6c34 \u8461\u8404\u6c7d\u6c34 \u96f6\u5ea6\u53ef\u4e50 \u897f\u67da\u6c7d\u6c34 \u9b54\u722a\u80fd\u91cf\u996e\u6599 Lit\u80fd\u91cf\u996e\u6599 \u82ac\u8fbe\u6a59\u54732L \u7eff\u8336 \u4e4c\u9f99\u8336 \u67e0\u6aac\u8336 \u9ed1\u5496\u5561 \u725b\u5976\u5496\u5561 \u8393\u679c\u80fd\u91cf\u996e\u6599 \u6930\u5b50\u6c34 \u6a59\u6c41 \u82f9\u679c\u6c41 \u7ea2\u8461\u8404\u9152 Duff\u5564\u9152 \u7425\u73c0\u62c9\u683c \u5c0f\u9ea6\u5564\u9152 \u5e72\u82f9\u679c\u9152 \u68a8\u9152 \u67e0\u6aac\u5564\u9152 \u6885\u9152 \u6e05\u9152 \u5eb7\u666e\u8336 \u8fd0\u52a8\u996e\u6599 \u9178\u5976\u996e\u54c1".split()
assert len(labels)==36
font=os.environ.get('CJK_FONT','/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
@lru_cache(None)
def F(n):return ImageFont.truetype(font,n)
ink='#eff6ff';muted='#97b1ca';aqua='#57e7c1';amber='#ffcd6a';red='#ff8978';cyan='#74c7ff'
def label(d,x,y,s,size=22,c=ink,anchor='lm'):
    d.text((x,y),s,font=F(size),anchor=anchor,fill=c)
@lru_cache(None)
def bar(i,tag,clr):
    p=Image.new('RGB',(504,34),'#192c42')
    d=ImageDraw.Draw(p)
    label(d,10,16,'%02d'%(i+1),20,cyan)
    label(d,52,16,labels[i],21)
    label(d,491,16,tag,19,clr,'rm')
    return np.asarray(p)[:,:,::-1].copy()
def header(t):
    p=Image.new('RGB',(3072,101),'#0b1626')
    d=ImageDraw.Draw(p)
    label(d,22,43,'MuJoCo',42,aqua)
    label(d,240,43,'\u6ee1\u67b6\u6293\u53d6   /   36 \u5de5\u4f4d\u540c\u6b65\u56de\u653e',39)
    label(d,985,44,'Fetch    \u00b7    108 \u4ef6\u52a8\u6001\u5546\u54c1    \u00b7    20 Hz',26,muted)
    stage='\u7edf\u4e00\u521d\u6001' if t==0 else '\u51c6\u5907' if t<=86 else '\u63a5\u8fd1' if t<=195 else '\u95ed\u722a' if t<=209 else '\u643a\u7269\u9000\u67b6' if t<=265 else '\u4ea4\u63a5\u540e\u8fd0\u52a8' if t<317 else '\u56de\u653e\u7ed3\u675f'
    label(d,1710,43,stage,35,cyan)
    label(d,2190,43,'%05.2f s   /   15.85 s'%(t/20),29,ink)
    label(d,3040,43,'%03d   /   317  \u6b65'%t,31,ink,'rm')
    d.rectangle((4,88,3067,94),fill='#23364a')
    d.rectangle((4,88,4+int(3063*t/317),94),fill=aqua)
    return np.asarray(p)[:,:,::-1]
def status(i,t):
    r=rows[i]
    if t<=195:return ('\u7b2c%d\u5c42  %02d\u5217'%(2+i//12,1+i%12),muted)
    if t<=209:return ('\u95ed\u722a',cyan)
    dropped=r['events'].get('dropped_floor',[10000])[0]
    if t>dropped:return ('\u5df2\u843d\u5730',red)
    if t>=317:
        if r['continuous']:return ('\u8fde\u7eed\u53cc\u6307\u63a5\u89e6',aqua)
        if r['bilateral_at_end']:return ('\u672b\u5e27\u53cc\u6307\u63a5\u89e6',cyan)
        return ('\u672b\u5e27\u63a5\u89e6\u4e0d\u8db3',amber)
    if t>=266:return ('\u4ea4\u63a5\u7a97\u8fbe\u6807',aqua) if r['exit'] else ('\u4ea4\u63a5\u7a97\u672a\u8fbe\u6807',amber)
    return ('\u9000\u67b6\u4e2d',cyan)
def main():
    readers=[]
    for i in range(36):
        cap=cv2.VideoCapture('clips/%02d.mp4'%i,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==318
        readers.append(cap)
    vid=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','3072x1920','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-threads','6','-preset','veryfast','-crf','15','-movflags','+faststart','grid36.mp4'],stdin=subprocess.PIPE)
    frame=np.full((1920,3072,3),[38,22,11],np.uint8)
    for t in range(318):
        frame[:101]=header(t)
        for i,c in enumerate(readers):
            ok,img=c.read()
            assert ok
            x=i%6*512+4;y=101+i//6*303
            frame[y:y+34,x:x+504]=bar(i,*status(i,t))
            frame[y+34:y+300,x:x+504]=img
        if t in [0,201,265,317]:
            cv2.imwrite('grid%03d.jpg'%t,cv2.resize(frame,(1536,960),interpolation=cv2.INTER_AREA))
        for _ in range(20 if t==0 else 60 if t==317 else 1):vid.stdin.write(frame.tobytes())
    vid.stdin.close()
    assert vid.wait()==0
    print('done')
if __name__=='__main__':main()
