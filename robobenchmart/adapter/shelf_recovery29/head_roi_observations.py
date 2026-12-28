"""Plot raw numeric depth observations on a fixed camera grid."""
from visual_input_atlas import ROOT, OUT, np, plt, cm, bw, font, bold, names, PdfPages
from matplotlib.patches import Rectangle

def render(ids,page):
    fig,axes=plt.subplots(len(ids),5,figsize=(14,2.5*len(ids)+1.75))
    fig.subplots_adjust(left=.16,right=.985,top=1-1.28/fig.get_figheight(),bottom=.42/fig.get_figheight(),wspace=.08,hspace=.09)
    fig.text(.028,.995-.35/fig.get_figheight(),"头部相机   /   同一视野下的首排目标",fontproperties=bold,fontsize=22,color="#182b42")
    fig.text(.028,1-.73/fig.get_figheight(),"近景为原图 48 × 48 局部，放大 5.33 倍。两帧裁剪位置相同，白色为可见目标。",fontproperties=font,fontsize=13,color="#465c72")
    for j,title in enumerate(["接近前 · 全景","接近前 · 局部","接近前 · mask","闭爪前 · 局部","闭爪前 · mask"]):
        axes[0,j].set_title(title,fontproperties=bold,fontsize=13,color="#152b44",pad=9)
    for axrow,i in zip(axes,ids):
        with np.load(ROOT/f"ep_{i:03}.npz") as a:
            t=int(np.flatnonzero(a["phase"]==1)[0])-1
            idx=[0,t]
            m=a["head_mask"][idx]>0
            z=np.ma.masked_where(a["head_valid_fused"][idx]==0,a["head_depth_fused_mm"][idx])
            poses=a["head_cam2world_gl"][idx]
        y,x=np.where(m.any(axis=0))
        u,v=[int(np.clip((c.min()+c.max())//2-24,0,208)) for c in (x,y)]
        crop=np.s_[v:v+48,u:u+48]
        assert all(mask.sum()==mask[crop].sum() for mask in m)
        for k,(ax,val) in enumerate(zip(axrow,[z[0],z[0][crop],m[0][crop],z[1][crop],m[1][crop]])):
            ax.set_axis_off()
            if k in [2,4]:
                ax.imshow(val,cmap=bw,vmin=0,vmax=1,interpolation="nearest")
            else:
                ax.imshow(val,cmap=cm,vmin=900,vmax=1800,interpolation="nearest")
        first=axrow[0]
        first.add_patch(Rectangle((u-.5,v-.5),48,48,fill=False,ec="#ff463b",lw=1.6))
        counts=m.sum(axis=(1,2))
        for y,s,b in [(.7,names[i],True),(.50,f"帧 0 → {t}",False),(.33,f"{counts[0]} → {counts[1]} 像素",False)]:
            first.text(-.84,y,s,transform=first.transAxes,fontproperties=bold if b else font,fontsize=14 if b else 11,color="#162e46" if b else "#306277")
        print(i,counts.tolist(),round(np.linalg.norm(poses[0,:3,3]-poses[1,:3,3])*1000,3),float(np.ma.median(z[0][m[0]])))
    fig.text(.027,.14/fig.get_figheight(),f"深度：浅黄为近，深蓝为远（900–1800 mm）。像素数为原始可见目标面积。    {page} / 3",fontproperties=font,fontsize=11,color="#45627a")
    return fig

if __name__=="__main__":
    with PdfPages(OUT/"head_detail.pdf") as pdf:
        for j in range(3):
            f=render(list(names)[j*4:j*4+4],j+1)
            f.savefig(OUT/f"head_detail_{j+1}.png",dpi=120)
            pdf.savefig(f)
            plt.close(f)
