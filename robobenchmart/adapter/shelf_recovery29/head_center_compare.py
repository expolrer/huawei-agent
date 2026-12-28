"""Compare two 96-grid samplers over the same recorded approach frames."""
from visual_input_atlas import ROOT,OUT,np,plt,cm,bw,names,bold,font,PdfPages

def compare():
    idx=np.arange(96)*256//96
    rows=[]
    for i in names:
        with np.load(ROOT/f"ep_{i:03}.npz") as a:
            n=int(np.flatnonzero(a["phase"]==1)[0])
            m=a["head_mask"][:n]>0
            z=np.ma.masked_where(~a["head_valid_fused"][n-1].astype(bool),a["head_depth_fused_mm"][n-1])
            small=m[:,idx[:,None],idx]
            center=m[:,80:176,80:176]
            assert np.array_equal(m.sum((1,2)),center.sum((1,2)))
            rows.append((names[i],n,z[np.ix_(idx,idx)],small[-1],z[80:176,80:176],center[-1]))
    return rows

def draw(rows):
    h=len(rows)*2.42+1.65
    fig,axes=plt.subplots(len(rows),4,figsize=(12,h))
    fig.subplots_adjust(left=.205,right=.98,bottom=.46/h,top=1-1.21/h,wspace=.06,hspace=.08)
    fig.text(.035,1-.39/h,"头部相机   /   同样 96 × 96，保留多少目标细节？",fontproperties=bold,fontsize=21,color="#12243a")
    fig.text(.035,1-.70/h,"闭爪前同一帧   ·   左侧：全景缩小   ·   右侧：固定中心裁剪   ·   白色：目标可见区域",fontproperties=font,fontsize=12,color="#45627a")
    for ax,s in zip(axes[0],["全景深度","全景 mask","中心近景深度","中心近景 mask"]):
        ax.set_title(s,fontproperties=bold,fontsize=13,color="#193245",pad=8)
    for axrow,(name,n,*arrays) in zip(axes,rows):
        for j,(ax,vals) in enumerate(zip(axrow,arrays)):
            ax.set_axis_off()
            ax.imshow(vals,interpolation="nearest",cmap=bw if j%2 else cm,vmin=0 if j%2 else 900,vmax=1 if j%2 else 1800)
        for y,s in [(.68,name),(.47,"目标像素数"),(.29,f"{arrays[1].sum()} → {arrays[3].sum()}")]:
            axrow[0].text(-.91,y,s,transform=axrow[0].transAxes,fontproperties=font if y==.47 else bold,
                          fontsize=12 if y==.47 else 14,color="#007871" if y==.29 else "#152b42")
    fig.text(.035,.15/h,"原图 256 × 256，中心裁剪等效视场约 38.5°。深度由近至远：浅黄 → 深蓝，色标 0.9–1.8 米。",fontproperties=font,fontsize=11,color="#45627a")
    return fig

if __name__=="__main__":
    rows=compare()
    with PdfPages(OUT/"head_center_compare.pdf") as pdf:
        for i in range(3):
            fig=draw(rows[4*i:4*i+4])
            fig.savefig(OUT/f"head_center_{i+1}.png",dpi=115)
            pdf.savefig(fig)
            plt.close(fig)
    print(sum(r[1] for r in rows),sum(r[3].sum() for r in rows),sum(r[5].sum() for r in rows))
