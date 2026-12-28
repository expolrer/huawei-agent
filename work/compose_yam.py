import subprocess,json,os,sys
from pathlib import Path
f=Path('out')/sys.argv[1]
rows=json.load(open(f/'render.json'))
assert len(rows)==360
ass=['''[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: base,Noto Sans CJK SC,38,&H00FFFFFF,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text''']
def at(i):
 n=round(i*100/30)
 return f'0:00:{n//100:02d}.{n%100:02d}'
def emit(a,b,p):ass.append(f'Dialogue: 0,{at(a)},{at(b)},base,,0,0,0,,{p}')
def label(x,y,z,txt,c='EBF4F6',start=0,end=360,bold=0,mono=False,right=False):
 font='Ubuntu Mono' if mono else 'Noto Sans CJK SC'
 emit(start,end,r'{\an%d\pos(%d,%d)\fs%d\fn%s\1c&H%s&\b%d}'%(6 if right else 4,x,y,z,font,c[4:]+c[2:4]+c[:2],bold)+txt)
def bar(x,y,w,h,c,a=0,k=360):
 emit(a,k,r'{\an7\pos(%d,%d)\1c&H%s&\p1}m 0 0 l %d 0 %d %d 0 %d'%(x,y,c[4:]+c[2:4]+c[:2],w,w,h,h))
white='F2F5F6';gray='ADC1CD';mint='60E7C3';yellow='F4C271'

label(62,57,40,'OpenNero',white,bold=1)
label(291,59,34,'\u6ee1\u88c5\u6db2\u9762\u503e\u8f6c\u6d4b\u8bd5',mint)
label(1858,59,32,'ISAAC SIM   /   30 FPS',gray,mono=True,right=True)
label(62,998,33,'\u74f6\u8eab\u503e\u89d2',gray)
label(1030,998,34,'\u74f6\u9888\u8fd1\u666f',white,bold=1)
label(1858,998,30,'\u7b49\u4f53\u79ef\u6db2\u9762  \u00b7  \u963b\u5c3c\u6643\u52a8\u8fd1\u4f3c',gray,right=True)
bar(60,1050,1800,5,'385362')
for i,(name,ml,kg) in enumerate([('AQUVIA','500','524'),('SAPPORO','330','550'),('Sun Harvest','1000','955')]):
 label(958,56,42,name,white,i*120,i*120+120,1,False,True)
 label(1002,59,34,ml+' mL   /   '+kg+' g',gray,i*120,i*120+120)
for i,tag,angle,n,ml in rows:
 label(244,997,53,'%05.1f'%abs(angle)+'\u00b0',mint,i,i+1,1,True)
 label(971,998,32,'%.1f s   /   12.0 s'%(i/30.),gray,i,i+1,0,True,True)
 bar(60,1050,5*(i+1),5,mint,i,i+1)
(f/'level.ass').write_text('\n'.join(ass),encoding='utf-8')
os.chdir(f)
# Draw all titles above and below the two original RTX cameras.
args=['ffmpeg','-v','error','-nostdin','-y','-threads','3','-framerate','30','-i','whole%04d.jpg','-threads','3','-framerate','30','-i','neck%04d.jpg','-filter_complex_threads','3','-filter_complex',"[0:v]format=yuv420p,pad=1920:1080:60:110:color=0x0A1822[a];[a][1:v]overlay=1060:110,ass=level.ass[v]",'-map','[v]','-c:v','libx264','-pix_fmt','yuv420p','-crf','15','-preset','fast','-threads','5','-movflags','+faststart','../../YAM108_liquid.mp4']
subprocess.run(args,check=True)

