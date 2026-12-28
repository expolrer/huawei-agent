"""Render numeric observations from the archived grasp cohort, without mutating inputs."""
import json
import os
import csv
from pathlib import Path
import numpy as np

ROOT=Path("/work/local/DexGraspVLA-monitor/frontlock_cohort_v02")
OUT=ROOT/"wrist_depth_atlas"
OUT.mkdir(exist_ok=True)
os.environ["MPLCONFIGDIR"]=str(OUT/"mpl")
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

font=FontProperties(fname="/work/local/Windows/Fonts/msyh.ttc")
bold=FontProperties(fname="/work/local/Windows/Fonts/msyhbd.ttc")
names={30:"百事替代瓶",405:"小麦啤酒罐",525:"酸奶饮料瓶",465:"梅酒瓶",180:"能量饮料罐",
       225:"绿茶瓶",105:"姜汁汽水罐",120:"樱桃汽水罐",345:"苹果汁瓶",435:"梨酒瓶",495:"康普茶瓶"}
meta={r[0]["id"]:r[0] for r in json.loads((ROOT/"capture_protocol.json").read_text())["lanes"]}
cm=LinearSegmentedColormap.from_list("depth",["#fff29a","#43deba","#1889ab","#244778","#141c38"])
cm.set_bad("#080e17")
bw=LinearSegmentedColormap.from_list("target",["#10192a","white"])
def sample(i):
    r=meta[i]
    with np.load(ROOT/f"ep_{i:03}.npz",allow_pickle=False) as a:
        t=int(np.flatnonzero(a["phase"]==1)[0])-1
        assert t>=0 and a["phase"][t]==0 and r["row"]==1
        depth=a["wrist_depth_fused_mm"][t]
        valid=a["wrist_valid_fused"][t].astype(bool)
        idx=np.arange(96)*len(depth)//96
        wrist=np.ma.masked_where(~valid,depth)[np.ix_(idx,idx)]
        m=a["head_mask"][t]>0
        assert m.shape==(256,256)
        idx=np.arange(96)*256//96
        small=m[np.ix_(idx,idx)]
        y,x=np.where(m)
        u,v=[max(0,min(216,int((z.min()+z.max())/2)-20)) for z in (x,y)]
        crop=m[v:v+40,u:u+40]
        assert crop.sum()==m.sum()
        size=np.subtract(r["collision_max_m"],r["collision_min_m"])*1000
        data=dict(id=i,sku=r["sku"],name=names[i],level=r["level"],column=r["column"],frame=t,
                  width_mm=round(size[0],2),depth_mm=round(size[1],2),height_mm=round(size[2],2),
                  source_pixels=int(m.sum()),input_pixels=int(small.sum()))
        return data,[wrist,small,crop]

def page(rows,num):
    n=len(rows)
    w,h=1450,210+218*n+60
    fig=plt.figure(figsize=(w/100,h/100),dpi=100,facecolor="white")
    def label(x,y,s,size=13,b=False,color="#13283f",align="left"):
        fig.text(x/w,1-y/h,s,ha=align,va="center",fontproperties=bold if b else font,fontsize=size,color=color)
    def box(x,y,width,height):
        ax=fig.add_axes([x/w,1-(y+height)/h,width/w,height/h])
        ax.set_axis_off()
        return ax
    label(42,46,"DexGraspVLA   /   腕部深度与目标实例 mask",24,True)
    label(1410,44,f"示教观测      {num:02} / 03",14,True,"#077c78","right")
    label(43,94,"接近段最后一帧    ·    单帧同步    ·    深度越近越亮，黑色为无效值    ·    白色为目标实例",14,color="#45627a")
    label(44,157,"商品与货位",15,True)
    label(420,138,"腕部深度   96 × 96",13,True,align="center")
    box(324,157,192,10).imshow(np.arange(256)[None,:],aspect="auto",cmap=cm)
    label(324,184,"50 mm",10)
    label(516,184,"350 mm",10,align="right")
    for x,title,sub in [(720,"头部实例 mask","96 × 96  全图"),(1020,"原始 mask 放大","40 × 40  局部"),(1315,"几何尺寸","宽 × 深 × 高  /  mm")]:
        label(x,146,title,14,True,align="center")
        label(x,179,sub,12,color="#45627a",align="center")
    for j,(r,imgs) in enumerate(rows):
        top=210+j*218
        label(42,top+46,r["name"],17,True)
        label(42,top+85,r["sku"],12,color="#45627a")
        label(42,top+126,"第 %d 层   第 %d 列"%(r["level"],r["column"]),13)
        label(42,top+162,"示教 %03d   /   帧 %d"%(r["id"],r["frame"]),11,color="#45627a")
        for k,(x,img) in enumerate(zip([420,720,1020],imgs)):
            box(x-96,top,192,192).imshow(img,cmap=cm if k==0 else bw,
                vmin=50 if k==0 else 0,vmax=350 if k==0 else 1,interpolation="nearest")
        label(1315,top+58,"%.0f × %.0f × %.0f"%(r["width_mm"],r["depth_mm"],r["height_mm"]),15,True,align="center")
        label(1315,top+105,"目标像素数",12,color="#45627a",align="center")
        label(1315,top+142,"%d → %d"%(r["source_pixels"],r["input_pixels"]),17,True,"#077c78","center")
    label(42,h-34,"目标像素数：256 × 256 原图 → 96 × 96 缩放图。头部 mask 与腕部深度来自不同视角。几何尺寸取自碰撞包围盒，仅供对照。",12,color="#45627a")
    return fig

if __name__=="__main__":
    samples=[sample(i) for i in names]
    with (OUT/"geometry.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(samples[0][0]))
        writer.writeheader()
        writer.writerows(s[0] for s in samples)
    with PdfPages(OUT/"observations.pdf") as pdf:
        for num,chunk in enumerate([samples[:4],samples[4:8],samples[8:]],1):
            fig=page(chunk,num)
            fig.savefig(OUT/f"inputs_{num}.png",dpi=135)
            pdf.savefig(fig,dpi=180)
            plt.close(fig)
    print([(r["sku"],r["source_pixels"],r["input_pixels"]) for r,_ in samples])
