"""Redraw the six RESS figures from the R215 release, without raw GIS files.
python draw_ress.py <unpacked-R215-directory-or-zip> --out figures [--precision <precision_differences.csv>]
Fig. 4 requires the precision extension. The default path is ../precision/precision_differences.csv relative to this script.
No study data are edited. The original vector map is reused with attribution.
Numerical definitions follow the release's make_core_figures.py, 
make_length_control_figure.py and make_paper_assets.py.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, re, zipfile
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
if not __debug__: raise SystemExit("Run without -O")
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, FuncFormatter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paired_decisions import paired
from precision.check_differences import reconstruct, compare
from decision_weights import allowance, accepts, allocation, workload, fraction
try:
    import pymupdf as fitz
except ImportError:
    import fitz

args=argparse.ArgumentParser(description=__doc__)
args.add_argument("source",type=Path)
args.add_argument("--out",type=Path,default=Path("figures"))
args.add_argument("--fig3",type=Path,help="PDF with the original schematic panels")
args.add_argument("--precision",type=Path,help="Precision extension CSV for the 8192-order intervals in Fig. 4")
cfg=args.parse_args()
src=cfg.source
out=cfg.out
out.mkdir(exist_ok=True,parents=True)
z=zipfile.ZipFile(src) if src.is_file() else None
manifest=dict(inputs={},outputs={},checks={},software=dict(Python=platform.python_version(),
    numpy=np.__version__,pandas=pd.__version__,matplotlib=mpl.__version__,
    pymupdf=fitz.VersionBind))
def get(name):
    if z:
        matches=[k for k in z.namelist() if k==name or k.endswith('/'+name)]
        assert len(matches)==1,name
        v=z.read(matches[0])
    else:
        v=(src/name).read_bytes()
    manifest["inputs"][name]=hashlib.sha256(v).hexdigest()
    return v
def csv(n):
    return pd.read_csv(BytesIO(get("data/"+n+".csv")),float_precision="round_trip")
def js(n):
    return json.loads(get("data/"+n+".json"))
def same(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-11,atol=2e-12)
def ci(x):
    x=np.asarray(x,float)
    rng=np.random.default_rng(20260905)
    b=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
    return np.r_[x.mean(),np.quantile(b,[.025,.975])]
def score(f,g):
    return (np.clip(f-g,0,None)/.4,np.clip(g-f,0,None)/.4)
def rates(h,pc):
    return score(np.clip(1-h,.15,.55),np.clip(1-pc,.15,.55))
ink="#1b2e3c";gray="#526674";lt="#d9e0e4";blue="#14669d";red="#b94720"
teal="#017561";purple="#775496";amber="#c18416";white="white"
names=["CEBH","2D","junction","nonbacktracking"]
labels=["CEBH","Mean degree","Junction","Leading NB"]
cols=["pc_cebh","pc_dimension","pc_junction_anchor","pc_nonbacktracking"]
colors=[red,blue,teal,purple];marks=["o","s","^","D"]
font="DejaVu Sans"
manifest['software']['font']=font
mpl.rcParams.update({"font.family":font,"font.size":9.5,"axes.labelsize":9.5,
    "xtick.labelsize":9,"ytick.labelsize":9,"legend.fontsize":9,"axes.linewidth":.7,
    "xtick.major.size":3,"ytick.major.size":3,"axes.edgecolor":gray,"axes.labelcolor":ink,
    "text.color":ink,"xtick.color":ink,"ytick.color":ink,"pdf.fonttype":42,"ps.fonttype":42,
    "svg.fonttype":"none","svg.hashsalt":"percolation-figures","mathtext.fontset":"dejavusans",
    "savefig.facecolor":white,"figure.facecolor":white,"axes.unicode_minus":True,
    "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,
    "legend.frameon":False,"legend.borderaxespad":0,"legend.handletextpad":.45,
    "legend.columnspacing":1.0,"path.simplify":False})
def fig(h):
    return plt.figure(figsize=(6.8,h),dpi=120)
def ax(f,x,y,w,h):
    W,H=f.get_size_inches()
    return f.add_axes([x/W,y/H,w/W,h/H])
def text(f,x,y,s,**kw):
    w,h=f.get_size_inches()
    return f.text(x/w,y/h,s,**kw)
def head(f,x,y,c,s):
    text(f,x,y,c,fontsize=11.5,fontweight="bold",va="baseline")
    text(f,x+.21,y,s,fontsize=10.2,fontweight="bold",va="baseline")
def percent(axis):
    axis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
def add_map(pdf,svg):
    # Place the original map at the same aspect and position in both formats.
    rect=(.20*72,.39*72,2.94*72,2.40*72)
    x,y,w,h=rect
    target=fitz.Rect(x,y,x+w,y+h)
    with fitz.open(stream=pdf.read_bytes(),filetype="pdf") as d,fitz.open(stream=get("assets/fig1_map_layer.pdf"),filetype="pdf") as m:
        for word in d[0].get_text("words"):
            assert (fitz.Rect(word[:4]) & target).get_area()<.1,word
        # The archived map crops an earlier multipanel page. Retain only
        # the street paths, scale and north arrow, not the cropped panels.
        layer_xref, = [ref for ref,name,*_ in m[0].get_xobjects() if name=='fullpage']
        before = m[0].get_pixmap(matrix=fitz.Matrix(3,3)).samples
        stream = m.xref_stream(layer_xref)
        marker = b'/A1 gs 1 g 0 j 0 w 0 G 1 g\n272.16 167.76 m'
        assert stream.count(marker)==1
        street = stream.split(marker,1)[0]+b'Q\n'
        assert street.count(b'BT\n')==2
        m.update_stream(layer_xref,street)
        assert m[0].get_pixmap(matrix=fitz.Matrix(3,3)).samples==before
        d[0].show_pdf_page(target,m,0)
        pdf.write_bytes(d.tobytes(garbage=4,deflate=True,no_new_id=True))
    root=ET.fromstring(svg.read_bytes());layer=ET.fromstring(get("assets/fig1_map_layer.svg"))
    ids={e.get("id"):"osm_"+e.get("id") for e in layer.iter() if "id" in e.attrib}
    for e in layer.iter():
        for k,v in list(e.attrib.items()):
            if k=='id':
                e.set(k,ids[v])
            elif v.startswith("#") and v[1:] in ids:
                e.set(k,"#"+ids[v[1:]])
            else:
                e.set(k,re.sub(r'url\(#([^)]+)\)',lambda m:'url(#'+ids.get(m[1],m[1])+')',v))
    for key,value in zip(['x','y','width','height'],rect):
        layer.set(key,str(value))
    root.append(layer)
    ET.register_namespace("","http://www.w3.org/2000/svg")
    ET.register_namespace("xlink","http://www.w3.org/1999/xlink")
    svg.write_bytes(ET.tostring(root,encoding='utf-8'))
def save(f,stem):
    f.canvas.draw()
    pdf,svg,png=[out/(stem+'.'+k) for k in ('pdf','svg','png')]
    f.savefig(pdf,metadata={'CreationDate':None,'ModDate':None,'Creator':'Matplotlib'})
    f.savefig(svg,metadata={'Date':None})
    plt.close(f)
    if stem.startswith('fig1'):
        add_map(pdf,svg)
    data=svg.read_text(encoding='utf-8')
    assert "<image" not in data and "<text" in data
    with fitz.open(pdf) as d:
        page=d[0]
        assert len(d)==1 and not page.get_images()
        assert all("Type3" not in str(z) for z in page.get_fonts())
        words=page.get_text("words")
        clip=[v for v in words if not (page.rect+(-.25,-.25,.25,.25)).contains(fitz.Rect(v[:4]))]
        assert not clip,(stem,clip)
        labels=page.get_text()
        assert not re.search(r'unsafe|escalat|threshold change|holdout|validation|conservative|2D\b',labels,re.I),labels
        page.get_pixmap(matrix=fitz.Matrix(300/72,300/72),alpha=False).save(png)
        manifest["checks"][stem]={"labels":labels,"size_pt":list(page.rect),"images":0,"clipped_text":clip}
    for path in [pdf,svg,png]:
        manifest["outputs"][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    print(stem,flush=True)
obs=csv("observed")
assert len(obs)==91 and obs.n_orders.eq(8192).all()
roads=obs[obs.domain.eq("road")].copy()
assert len(roads)==71 and roads.instance.is_unique and obs.input_hash.is_unique
same(roads.pc_dimension,2/roads.mean_degree)
archived=csv("domain_metrics").set_index(["domain","predictor"],verify_integrity=True)
def one():
    v=roads[roads.instance.eq("Vienna")].iloc[0]
    meta=js("fig1_example");curve=csv("fig1_response")
    assert v.input_hash==meta["graph_hash"]==v.realization_hash
    same([v.n_nodes,v.n_edges,v.pc,v.pc_low,v.pc_high,v.pc_cebh],
         [meta[t] for t in ["n_nodes","n_edges","p_star","p_star_low","p_star_high","cebh"]])
    same(curve.p,np.linspace(0,1,401))
    slope=curve.derivative.to_numpy()
    same(curve.p.iloc[np.flatnonzero(np.isclose(slope,slope.max(),rtol=1e-12,atol=1e-12))[0]],v.pc)
    same([curve.Q.iloc[0],curve.Q.iloc[-1]],[1/v.n_nodes,v.mean_curve_p1])
    assert np.diff(curve.Q).min()>=-1e-12
    f=fig(4.95)
    head(f,.12,4.71,'a','Vienna road window')
    head(f,3.55,4.71,'b','Independent edge occupation')
    text(f,.30,1.97,f'{int(v.n_nodes):,} nodes, {int(v.n_edges):,} edges')
    text(f,.30,1.77,'© OpenStreetMap contributors, ODbL',fontsize=8.7,color=gray)
    a=ax(f,3.81,2.48,2.76,1.92)
    a.axvspan(v.pc_low,v.pc_high,color="#c6d1d7",lw=0)
    a.axvline(v.pc_cebh,color=red,lw=1.2,ls=(0,(4,2)))
    a.axvline(v.pc,color=ink,lw=.85)
    a.plot(curve.p,curve.Q,color=ink,lw=1.65)
    a.scatter([v.pc_cebh,v.pc],np.interp([v.pc_cebh,v.pc],curve.p,curve.Q),s=18,color=[red,ink],zorder=5)
    a.text(.032,.925,f"{int(v.n_orders)} orders",fontsize=8.5)
    a.annotate(r"$h_{\rm deg}$"+f" = {v.pc_cebh:.4f}",xy=(v.pc_cebh,.25),xytext=(.035,.51),
               arrowprops=dict(arrowstyle="-",lw=.8,color=red),color=red,fontsize=9)
    a.annotate(r"$p_\star$"+f" = {v.pc:.4f}",xy=(v.pc,np.interp(v.pc,curve.p,curve.Q)),
               xytext=(.685,.145),arrowprops=dict(arrowstyle="-",lw=.7,color=ink),fontsize=8.8)
    a.set(xlim=(0,1),ylim=(0,1.04),xticks=np.arange(0,1.1,.25),yticks=np.arange(0,1.1,.25),
          xlabel=r"Edge retention probability $p$",ylabel=r"Expected LCC fraction $Q_G(p)$")
    text(f,3.79,1.77,f'95% bootstrap range: {v.pc_low:.4f} to {v.pc_high:.4f}',fontsize=8.8)
    head(f,.12,1.49,'c','Illustrative loss target')
    a=ax(f,1.69,.48,4.26,.79)
    lo,hi=1-v.pc,1-v.pc_cebh
    phi=float(meta["illustrative_phi"])
    same([lo,hi],[meta["reference_f"],meta["predicted_f"]])
    manifest["checks"]["fig1_decisions"]={"target":phi,"predicted":bool(accepts(hi,phi)),"reference":bool(accepts(lo,phi))}
    if not .15<=phi<=.65: raise ValueError("Target outside plotting range")
    a.set(xlim=(.15,.65),ylim=(-.55,1.55),xticks=np.arange(.15,.66,.1),yticks=[],xlabel=r"Target loss fraction $\phi$")
    a.spines["left"].set_visible(False)
    a.axvspan(lo,hi,color=red,alpha=.08,lw=0)
    a.axvline(phi,ls=(0,(2,2)),color=gray,lw=.95)
    for y,x,col,title in [(1,hi,red,"CEBH"),(0,lo,ink,"Finite reference")]:
        res="Accept" if accepts(x,phi) else "Reject"
        a.hlines(y,.15,x,color=col,lw=2.1)
        a.plot(x,y,"o",color=col,ms=4.5)
        a.text(.14,y,title,va="center",ha="right")
        a.text(.662,y,res,va="center",color=col,fontweight="bold")
    a.text(hi,1.17,r"$\widehat f$"+f" = {hi:.4f}",ha='center',va='bottom',color=red,fontsize=9)
    a.text(lo-.003,-.11,r"$f_\star$"+f" = {lo:.4f}",ha='right',va='top',fontsize=9)
    a.text(phi+.009,.49,r"$\phi$"+f" = {phi:.2f}",va="center",fontsize=9)
    save(f,"fig1_screening_example")


def two():
    fitted={}
    f=fig(5.62)
    head(f,.12,5.38,'a','Prediction error by network class')
    a=ax(f,1.52,3.4,5.06,1.66)
    for j,(domain,t) in enumerate([("road",2),("power",1),("rail",0)]):
        cases=obs[obs.domain.eq(domain)]
        for i,(name,label,color,marker,col) in enumerate(zip(names,labels,colors,marks,cols)):
            data=archived.loc[(domain,name)]
            u,c=rates(cases[col],cases.pc)
            rows=pd.DataFrame({"absolute_error":abs(cases[col]-cases.pc),"unsafe_integrated":u,
                               "safe_integrated":c,"family":cases.system_id})
            if domain=="power":
                rows=rows.groupby('family').mean()
            assert len(rows)==data.n_inference_units
            summary={}
            for k in ["absolute_error","unsafe_integrated","safe_integrated"]:
                estimate=ci(rows[k])
                same(estimate,[data[k],data[k+"_low"],data[k+"_high"]])
                summary[k]=estimate[0]
                if k=="absolute_error": x,xlo,xhi=estimate
            fitted[domain,name]=pd.Series(summary)
            a.errorbar(x,t+.27-.18*i,xerr=[[x-xlo],[xhi-x]],
                color=color,fmt=marker,ms=4.5,elinewidth=1.05,capsize=2,mew=.9,zorder=3)
    a.set(xlim=(0,.45),ylim=(-.5,2.5),yticks=[2,1,0],yticklabels=["Roads\n71 windows","Power\n6 families","Rail\n6 extracts"],
          xlabel=r"Mean absolute error in $p_\star$")
    a.tick_params(axis='y',length=0,pad=8)
    a.grid(axis='x',lw=.55,color=lt)
    a.spines['left'].set_visible(False)
    a.legend(handles=[Line2D([],[],color=c,marker=m,ls='none',ms=4.5,label=n)
                     for c,m,n in zip(colors,marks,labels)],loc="center",bbox_to_anchor=(.48,1.09),
             ncol=4,handlelength=.75,columnspacing=1.8,borderpad=0)
    head(f,.12,2.68,'b','Road decisions')
    head(f,3.96,2.68,'c','Power screening loss')
    a=ax(f,.73,.54,2.75,1.68)
    curves={}
    for i in (3,0,2,1):
        pred=1-roads[cols[i]].to_numpy();ref=1-roads.pc.to_numpy()
        b=np.unique(np.clip(np.r_[.15,pred,ref,.55],.15,.55))
        x=(b[1:]+b[:-1])/2
        u=((pred[:,None]>=x)&(ref[:,None]<x)).mean(0)
        c=((pred[:,None]<x)&(ref[:,None]>=x)).mean(0)
        row=fitted["road",names[i]]
        same([u@np.diff(b)/.4,c@np.diff(b)/.4],[row.unsafe_integrated,row.safe_integrated])
        a.stairs(u,b,baseline=None,color=colors[i],lw=1.25)
        a.stairs(c,b,baseline=None,color=colors[i],lw=1.25,ls=(0,(4,2.5)))
        curves[labels[i]]={"false_pass_area":float(u@np.diff(b)/.4),"false_fail_area":float(c@np.diff(b)/.4)}
    a.set(xlim=(.15,.55),ylim=(-.025,1.045),xticks=np.arange(.15,.56,.1),yticks=np.arange(0,1.01,.25),
          xlabel=r"Target loss fraction $\phi$",ylabel="Share of road windows")
    percent(a.yaxis)
    a.legend(handles=[Line2D([],[],color=ink,lw=1.3,ls=l,label=s) for s,l in [("False acceptance","-"),("False rejection",(0,(4,2.5)))]],
             loc='upper left',bbox_to_anchor=(.015,.98),ncol=1,fontsize=7.65,borderpad=0,handlelength=1.25,labelspacing=.26)
    a=ax(f,4.34,.54,2.2,1.68)
    power=[fitted['power',n] for n in ['2D','junction']]
    p,j=power
    x=(p.safe_integrated-j.safe_integrated)/(j.unsafe_integrated-p.unsafe_integrated)
    same(x,js('loss_tradeoff')['power_junction_2d_break_even_unsafe_cost'])
    y=p.safe_integrated+x*p.unsafe_integrated
    for r,c in zip(power,[blue,teal]):
        w=np.array([0.,3.])
        a.plot(w,r.unsafe_integrated*w+r.safe_integrated,color=c,lw=1.65)
    a.axvline(x,color=gray,lw=.9,ls=(0,(2,2)))
    a.plot(x,y,marker="o",ms=4.5,color=ink)
    a.text(1.79,.15,labels[1],color=blue,fontsize=9)
    a.text(1.43,.638,"Junction",color=teal,fontsize=9)
    a.annotate(r"$\lambda_\times$"+f" = {x:.2f}",xy=(x,y),xytext=(.13,.525),
               arrowprops=dict(arrowstyle="-",color=ink,lw=.75),fontsize=9)
    a.set(xlim=(0,3),ylim=(0,.8),xticks=[0,1,2,3],yticks=np.arange(0,.81,.2),
          xlabel=r"False acceptance penalty $\lambda$",ylabel=r"Mean loss $\lambda\overline{U}+\overline{C}$")
    text(f,5.44,2.39,"6 equally weighted families",fontsize=9,ha="center")
    manifest["checks"]["fig2_validation"]={"crossing":float(x),"curves":curves}
    save(f,"fig2_accuracy")

def three():
    # Take only panels a-c and the legend from the pre-existing release artwork.
    # No illustration is generated or edited here. The numerical panels are rebuilt.
    reference=cfg.fig3 or Path(__file__).resolve().parent/"layers"/"original_switches.pdf"
    artwork=reference.read_bytes()
    manifest['inputs']['source_switches.pdf']=hashlib.sha256(artwork).hexdigest()
    base=roads.sort_values("instance").set_index("instance")
    gap=(base.pc-base.pc_cebh).to_numpy()
    values=[gap];ints=[ci(gap)];contrasts=[]
    ns=csv("null_summary").set_index("kind")
    for kind,n in [("degree",4),("connected",2)]:
        frame=csv("null_"+kind)
        assert len(frame)==71*n and frame.n_orders.eq(256).all()
        assert frame.groupby("instance").size().eq(n).all()
        assert frame.degree_sequence_exact.all()
        g=frame.groupby("instance").mean(numeric_only=True).loc[base.index]
        same(g.pc_cebh,base.pc_cebh)
        val=(g.pc-base.pc_cebh).to_numpy()
        values.append(val)
        ints.append(ci(val))
        contrasts.append(ci(gap-val))
        for k,s in [("null_gap",ints[-1]),("organization_residual",contrasts[-1])]:
            same(s,[ns.loc[kind,k+suffix] for suffix in ('','_low','_high')])
    manifest["checks"]["fig3_numbers"]={"signed_gaps":np.array(ints).tolist(),"paired":np.array(contrasts).tolist()}
    f=fig(5.75)
    head(f,.12,2.67,'d','Matched road windows')
    head(f,4.15,2.67,'e','Opposite decisions')
    a=ax(f,.69,.66,3.19,1.74)
    # Deterministic horizontal dodging in city-name order, same offset across pairs.
    offsets=np.linspace(-.085,.085,len(gap))
    for off,arr in zip(offsets,np.array(values).T):
        a.plot(np.arange(3)+off,arr,color="#bbc8d1",lw=.48,alpha=.53,zorder=1)
    for i,(v,interval,col) in enumerate(zip(values,ints,[ink,blue,teal])):
        a.scatter(i+offsets,v,s=11,color=col,alpha=.78,edgecolors=white,linewidths=.25,zorder=3)
        x,lo,hi=interval
        a.errorbar(i+.235,x,yerr=[[x-lo],[hi-x]],fmt="D",color=ink,mfc=white,ms=4,capsize=3,elinewidth=1.3,mew=1,zorder=5)
        a.text(i+(.35 if not i else .21),x+(.043 if not i else .032),f"{x:.3f}",ha="center",fontsize=9,color=ink,weight='bold',
               bbox=dict(fc=white,ec="none",alpha=.88,pad=.25))
    a.axhline(0,color=gray,lw=.65,zorder=0)
    a.set(xlim=(-.28,2.47),ylim=(-.015,max(gap.max()+.02,.31)),yticks=[0,.1,.2,.3],
        xticks=range(3),xticklabels=["Observed","Degree only\n4 per city","Connected\n2 per city"],
        ylabel=r"Signed gap $p_\star-h_{\rm deg}$")
    text(f,.68,.12,"71 cities, 426 rewired graphs",fontsize=9,color=gray)
    stats=paired(lambda k:csv(k).to_dict("records"))
    manifest['checks']['fig3_numbers']['opposite_decisions']=stats
    a=ax(f,4.44,.66,2.14,1.74)
    # Keep the printed scale when possible. Allow room for labels under new inputs.
    limits=np.array([[row['fraction'], *row['interval']] for row in stats.values()])*100
    left,right,ticks=42.,49.,[42,44,46,48]
    if limits.min()<left+1.1 or limits.max()>right-1.1:
        pad=max(1.5, .23*np.ptp(limits))
        left=np.floor(limits.min()-pad)
        right=np.ceil(limits.max()+pad)
        ticks=np.unique(np.round(np.linspace(max(0,left),min(100,right),4))).tolist()
    for i,(kind,label,col) in enumerate([("degree","Degree only",blue),("connected","Connected",teal)]):
        y=1-i
        x=stats[kind]['fraction']*100
        lo,hi=np.array(stats[kind]['interval'])*100
        a.text(left+.2,y+.31,label,fontsize=9,color=ink)
        a.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt="D",color=col,mfc=col,ms=4,capsize=3,elinewidth=1.35,mew=1)
        a.text(x,y-.29,f"{x:.1f}%",ha="center",fontsize=9,weight="bold",color=col)
    a.set(xlim=(left,right),ylim=(-.50,1.62),yticks=[],xticks=ticks,
          xlabel="Share of targets (%)")
    a.spines['left'].set_visible(False)
    save(f,"fig3_nulls")
    p=out/"fig3_nulls.pdf";s=out/"fig3_nulls.svg"
    with fitz.open(stream=p.read_bytes(),filetype="pdf") as d, fitz.open(stream=artwork,filetype="pdf") as old:
        page=old[0]
        same(round(page.rect.width,2),489.60)
        assert round(page.rect.height,2) in (201.50,414.00)
        top=fitz.Rect(0,0,489.6,201.5)
        raw=page.get_text(clip=top)
        for line in ["Degree only","Length-bin matched","Strict noncrossing","Unchanged","Deleted","Added"]:
            assert line in raw,raw
        d[0].show_pdf_page(top,old,0,clip=top)
        p.write_bytes(d.tobytes(garbage=4,deflate=True,no_new_id=True))
        d[0].get_pixmap(matrix=fitz.Matrix(300/72,300/72)).save(out/"fig3_nulls.png")
        page.set_cropbox(top)
        oldsvg=ET.fromstring(page.get_svg_image(text_as_path=True))
        root=ET.fromstring(s.read_bytes())
        oldsvg.set('viewBox','0 0 489.6 201.5')
        oldsvg.set('width','489.6');oldsvg.set('height','201.5')
        oldsvg.set('overflow','hidden')
        root.append(oldsvg);s.write_bytes(ET.tostring(root,encoding="utf-8"))
        manifest["checks"]["fig3_nulls"]["inherited_labels"]=raw
    for ext in ['.pdf','.svg','.png']:
        t=out/("fig3_nulls"+ext)
        manifest["outputs"][t.name]=hashlib.sha256(t.read_bytes()).hexdigest()


def four():
    stages=csv("length_control").sort_values(["graph","seed","stage_index"])
    ranges=csv("local_difference_ranges").sort_values(["graph","seed","stage_index"])
    assert len(stages)==len(ranges)==36 and stages.invariants_pass.all()
    assert stages.n_orders.eq(512).all() and stages.n_bootstrap.eq(1000).all()
    keys=["graph","seed","stage_index"]
    st=stages.set_index(keys,verify_integrity=True);rn=ranges.set_index(keys,verify_integrity=True)
    assert st.index.equals(rn.index)
    for k in ['chi_chord','pc','pc_shift','chi_added']:
        same(st[k],rn[k])
    assert ranges[ranges.stage_index.gt(0)].distribution.eq("empirical_independent_stage_product").all()
    t=ranges[ranges.stage_index.eq(3)].copy()
    assert len(t)==9 and t.contains_zero.eq((t.difference_low<=0)&(t.difference_high>=0)).all()
    same(t.pc_shift,t.pc-t.baseline_pc)
    assert (t.difference_low<=t.difference_high).all()
    assert t.product_combinations.eq(1000000).all()
    assert t.stage_estimator_seed.ne(t.baseline_estimator_seed).all()
    assert t.quantile_low.eq(.025).all() and t.quantile_high.eq(.975).all()
    # The same nine graph pairs are evaluated using two Monte Carlo budgets.
    # In the precision extension the three chains per city share one baseline.
    extra=cfg.precision or Path(__file__).resolve().parent.parent/"precision"/"precision_differences.csv"
    if not extra.is_file():
        raise FileNotFoundError("Fig. 4 requires precision_differences.csv; pass --precision <file> or use ../precision/ relative to this script")
    payload=extra.read_bytes()
    manifest["inputs"]["precision/precision_differences.csv"]=hashlib.sha256(payload).hexdigest()
    # Compute intervals from original counts and estimates, not the displayed summary.
    rows=reconstruct(src if z else src/"data",extra.parent)
    compare(rows,pd.read_csv(BytesIO(payload),float_precision="round_trip").to_dict('records'))
    for fn in ('high_order_counts.csv','high_order_estimates.csv'):
        manifest['inputs']['precision/'+fn]=hashlib.sha256((extra.parent/fn).read_bytes()).hexdigest()
    get('data/local_bootstrap_peak_counts.csv')
    new=pd.DataFrame(rows)
    new['seed']=new['seed'].astype(int)
    changes=new.set_index(["graph","seed"],verify_integrity=True).sort_index()
    old=t.set_index(["graph","seed"],verify_integrity=True).sort_index()
    assert len(new)==9 and changes.index.equals(old.index)
    same(changes.original_shift,old.pc_shift)
    same(changes.original_low,old.difference_low)
    same(changes.original_high,old.difference_high)
    same(changes["shift"],changes.terminal_peak-changes.baseline_peak)
    assert new.groupby("graph").baseline_estimator_seed.nunique().eq(1).all()
    assert new.groupby("graph").baseline_peak.nunique().eq(1).all()
    assert len(set(new.baseline_estimator_seed)|set(new.terminal_estimator_seed))==12
    assert (new.low<=new["shift"]).all() and (new["shift"]<=new.high).all()
    assert new.contains_zero.eq((new.low<=0)&(new.high>=0)).all()
    assert np.isfinite(new[["shift","low","high"]].to_numpy()).all()
    f=fig(3.88)
    head(f,.12,3.60,'a','Change in response peak')
    head(f,3.92,3.60,'b','Mean length')
    head(f,5.45,3.60,'c','Crossings')
    a=ax(f,1.39,.55,2.27,2.52)
    b=ax(f,3.99,.55,1.18,2.52)
    c=ax(f,5.51,.55,1.16,2.52)
    for axis,lo,hi,ticks,lab in [(a,-.046,.009,[-.04,-.03,-.02,-.01,0],r"Terminal minus baseline $p_\star$"),
                                 (b,4.85,7.6,[5,6,7],"Increase (%)"),
                                 (c,.072,.112,[.08,.09,.10],r"Increase in $\chi$")]:
        axis.set(xlim=(lo,hi),ylim=(-.75,9.75),yticks=[],xticks=ticks,xlabel=lab)
        axis.grid(axis='x',color=lt,lw=.55)
        axis.spines['left'].set_visible(False)
        axis.tick_params(axis='x',labelsize=8)
        for y in (2.75,6.25):axis.axhline(y,color=lt,lw=.7)
    a.axvline(0,color=ink,lw=.88,zorder=0)
    c.axvline(.10,color=gray,ls=(0,(3,2)),lw=1)
    for i,((city,g),color) in enumerate(zip(t.groupby("city",sort=True),[blue,teal,red])):
        assert len(g)==3
        y0=9.-3.5*i
        a.text(-.21,y0-1,city,transform=a.get_yaxis_transform(),ha="right",va='center',fontsize=8.6,
               color=color,fontweight="bold")
        for j,r in enumerate(g.sort_values("seed").itertuples()):
            marker=marks[i]
            y=y0-j
            x,lo,hi=r.pc_shift,r.difference_low,r.difference_high
            assert lo<=x<=hi
            a.text(-.035,y,str(r.seed),transform=a.get_yaxis_transform(),ha='right',va='center',fontsize=8.6)
            a.errorbar(x,y+.195,xerr=[[x-lo],[hi-x]],color=gray,fmt=marker,mfc=white,
                       ms=3.8,elinewidth=.9,capsize=2,mew=.85)
            point=changes.loc[(r.graph,r.seed)]
            x1,lo1,hi1=point["shift"],point.low,point.high
            a.errorbar(x1,y-.195,xerr=[[x1-lo1],[hi1-x1]],color=color,fmt=marker,mfc=color,
                       ms=4.4,elinewidth=1.35,capsize=2,mew=1.)
            length=st.loc[(r.graph,r.seed,3),"mean_length_ratio"]
            b.scatter((length-1)*100,y,color=color,marker=marker,s=24)
            c.scatter(r.chi_added,y,color=color,marker=marker,s=24)
    text(f,.16,3.21,"City",fontsize=8.8,color=gray)
    text(f,.94,3.21,"Seed",fontsize=8.8,color=gray)
    a.legend(handles=[Line2D([],[],label=lab,marker="o",mfc=face,color=col,ms=4,lw=1.05)
                      for lab,face,col in [('512 orders',white,gray),('8192 orders',ink,ink)]],
             ncol=2,loc='lower center',bbox_to_anchor=(.5,1.025),fontsize=8.1,handlelength=1.45,columnspacing=1.25,borderpad=.1)
    manifest["checks"]["fig4_intervals"]={"negative_at_8192":int(new.high.lt(0).sum()),
        "including_zero_at_512":int(t.contains_zero.sum())}
    save(f,"fig4_local_control")

def five():
    ext=csv("external")
    prior=ext.instance.isin(["Stockholm","Cape Town"])
    assert len(ext)==21 and prior.sum()==2 and ext.instance.is_unique and ext.input_hash.is_unique
    assert set(ext.input_hash).isdisjoint(roads.input_hash)
    prim=ext[~prior]
    x=np.sort(abs(roads.pc-roads.pc_dimension).to_numpy())
    y=np.sort(abs(prim.pc-prim.pc_dimension).to_numpy())
    q=allowance(x)
    same(q,js("reference_calibration")["q95_rank"])
    ps=csv("external_cohort_split_summary").set_index("cohort").loc["external_primary19"]
    ep=csv("external_primary_predictors").set_index("predictor")
    same([q,y.mean(),y.max()],[ps.q,ps.mae,ps.max_abs_error])
    assert (y<=q).sum()==ps.covered
    values=[]
    for n,h in [('CEBH',prim.pc_cebh),('2D',prim.pc_dimension)]:
        result=allocation(1-h,1-prim.pc,0).mean(axis=0)
        same(result[1:3],[ep.loc[n,"unsafe"],ep.loc[n,"conservative"]])
        values.append(result)
    pred,truth=(1-prim.pc_dimension).to_numpy(),(1-prim.pc).to_numpy()
    parts=allocation(pred,truth,q)
    kept=parts.mean(axis=0)
    same([fraction(pred-q).mean(),(1-fraction(pred+q)).mean(),kept[:3].sum(),kept[3],kept[1],kept[2]],
         [ps.retained_acceptance,ps.retained_rejection,ps.retained,ps.escalated,ps.unsafe_retained,ps.safe_retained])
    values.append(kept)
    f=fig(5.22)
    # Positions below are in inches from the bottom of the original two panels.
    top=1.64
    head(f,.12,top+3.33,'a','Mean-degree prediction errors')
    head(f,3.60,top+3.33,'b','Decisions in 19 windows')
    a=ax(f,.74,top+.88,2.49,2.11)
    old=abs(ext[prior].pc-ext[prior].pc_dimension)
    xmax=max(.10,np.ceil(50*max(x.max(),y.max(),old.max(),q))*.02)
    for v,c,style,label in [(x,blue,'-','Reference (71)'),(y,teal,(0,(4,2)),'Primary (19)')]:
        a.step(np.r_[0,v,xmax],np.r_[0,np.arange(1,len(v)+1)/len(v),1],where="post",color=c,ls=style,lw=1.5,label=label)
    a.scatter(old,[.038,.038],marker="|",s=115,linewidth=1.6,color=amber,label="Prior use (2)",zorder=4)
    a.axvline(q,color=red,lw=1.15,ls=(0,(2,2)),ymin=.318)
    a.text(q+.003,.47,r"$q$"+f" = {q:.4f}",rotation=90,color=red,va='bottom',fontsize=9)
    a.set(xlim=(0,xmax),ylim=(0,1.055),xticks=np.linspace(0,xmax,6),yticks=np.arange(0,1.01,.25),
          xlabel=r"Absolute error of $2/\langle k\rangle$",ylabel="Cumulative share of cities")
    percent(a.yaxis)
    a.legend(loc="lower right",bbox_to_anchor=(1.02,.03),borderpad=.15,handlelength=.90,fontsize=8.5,
             frameon=False)
    a=ax(f,4.49,top+.88,2.07,2.11)
    groups=['Agreement','False acceptance','False rejection','Direct calculation']
    cs=[teal,red,amber,'#738292'];patterns=['','','///','..']
    left=np.zeros(3)
    for i,(col,label,pattern,v) in enumerate(zip(cs,groups,patterns,np.array(values).T)):
        a.barh([2,1,0],v,left=left,height=.57,color=col,label=label,edgecolor=white,linewidth=.3,hatch=pattern)
        for j,(x1,w) in enumerate(zip(left,v)):
            if w>.195:
                a.text(x1+w/2,2-j,f"{w:.1%}",color=white,ha="center",va="center",fontsize=8.5,fontweight='bold',
                       bbox=dict(fc=col,ec='none',pad=.1))
        left+=v
    same(left,np.ones(3))
    a.set(xlim=(0,1),ylim=(-.5,2.5),xticks=np.arange(0,1.01,.25),yticks=[2,1,0],
          yticklabels=["CEBH","Mean\ndegree","With\nreferral"],xlabel="Share of target weight")
    a.tick_params(axis="y",length=0,pad=5)
    a.spines["left"].set_visible(False)
    percent(a.xaxis)
    handles,labels2=a.get_legend_handles_labels()
    f.legend(handles,labels2,ncol=4,loc="center",bbox_to_anchor=(.5,(top+.19)/5.22),fontsize=8.6,columnspacing=1.45,handlelength=1.2)
    # Intervals change only at referral boundaries, predicted or observed cutoffs.
    # Compute fixed-target markers separately to preserve equality conventions.
    head(f,.12,1.49,'c','How many windows need a direct calculation?')
    a=ax(f,.74,.46,3.33,.85)
    edges=np.unique(np.clip(np.r_[.15,pred-q,pred,pred+q,truth,.55],.15,.55))
    centers=(edges[:-1]+edges[1:])/2
    counts=np.array([[mask.sum() for mask in workload(pred,truth,u,q)] for u in centers])
    avg=(np.diff(edges)@counts)/(.40*len(pred))
    same([avg[0],avg[1]],[kept[3],values[1][1:3].sum()-kept[1:3].sum()])
    a.stairs(counts[:,0],edges,color=blue,baseline=None,lw=1.4)
    a.stairs(counts[:,1],edges,color=red,baseline=None,lw=1.25,ls=(0,(3,1.4)))
    a.set(xticks=np.arange(.15,.56,.1),yticks=[0,5,10,15,len(pred)],ylim=(-.9,len(pred)+.8),
          xlim=(.15,.55),xlabel=r"Target loss fraction $\phi$",ylabel="Windows")
    a.tick_params(labelsize=8.4,pad=2)
    percent(a.xaxis)
    a.grid(axis='y',lw=.45,color=lt)
    a.spines['bottom'].set_visible(False)
    for xpos,title,color in zip([4.57,5.52,6.37],['Target','Referred','Reversed'],[ink,blue,red]):
        text(f,xpos,1.215,title,ha="center",fontweight="bold",color=color,fontsize=8.7)
    fixed={}
    for phi,ypos in zip([.35,.40],[.99,.78]):
        n,k=[int(mask.sum()) for mask in workload(pred,truth,phi,q)]
        fixed[str(phi)]={"referred":n,"reversed":k}
        a.vlines(phi,-.6,len(pred),lw=.65,ls=(0,(2,2)),color=gray,zorder=1)
        a.scatter([phi,phi],[n,k],s=21,c=[blue,red],zorder=4,edgecolor=white,linewidth=.45)
        for xpos,val,color in zip([4.57,5.52,6.37],[f"{phi:.0%}",str(n),str(k)],[ink,blue,red]):
            text(f,xpos,ypos,val,ha='center',color=color,fontsize=9.3)
    total=int((parts[:,3]>0).sum())
    text(f,4.42,.48,f"15–55%: {total} curves",fontsize=8.6,color=gray)
    text(f,4.42,.31,f"for {len(prim)} windows.",fontsize=8.6,color=gray)
    manifest['checks']['fig5_allocation']={'q':float(q),'decisions':np.array(values).tolist(),
        'fixed_targets':fixed,'curves':total,'changed_among_referrals':float(avg[1]/avg[0])}
    save(f,"fig5_validation")

def six():
    rg=csv("road_geometry").merge(roads,on=None,left_on="city",right_on="instance",validate="one_to_one")
    rail=csv("rail_geometry").merge(obs[obs.domain.eq('rail')],left_on="city",right_on="instance",validate="one_to_one")
    assert len(rg)==71 and len(rail)==6
    assert rg.city.is_unique and rail.city.is_unique
    same(rg.canonical_pc,rg.pc)
    same(rg.road_gap_fine,rg.pc-rg.pc_cebh)
    rts=js('rts')
    sci=csv("power_scigrid_de").set_index('scope').loc['germany_full']
    same(sci.chi_chord,sci.crossing_pairs_chord/sci.n_edges)
    ch=[rts['chi_chord'],sci.chi_chord]
    sd=csv("scenario_instances")
    assert sd[["domain","instance"]].drop_duplicates().shape[0]==32
    raw=csv("scenarios")
    keys=["domain","instance","scenario"]
    assert not raw.duplicated([*keys,"replicate"]).any()
    same(raw.auc_change,raw.auc_fractional-raw.random_fixed_count_auc)
    by_graph=raw.groupby(keys).auc_change.median().sort_index()
    check=sd.set_index(keys,verify_integrity=True).sort_index()
    assert by_graph.index.equals(check.index)
    same(by_graph,check.auc_change)
    sd=by_graph.reset_index()
    f=fig(4.08)
    head(f,.12,3.84,'a','Crossings and the CEBH gap')
    head(f,3.64,3.84,'b','Edge removal scenarios')
    a=ax(f,.71,1.18,2.40,2.14)
    for frame,k,c,marker,label in [(rg,"chi_poly",blue,"o","Road (71)"),(rail,"chi_whole_poly_projected",teal,"^","Rail (6)")]:
        gap=frame.pc-frame.pc_cebh
        assert gap.between(.14,.37).all() and frame[k].between(0,.29).all()
        if k=="chi_poly":
            rs=frame[k].rank().corr(gap.rank())
            raw=csv("association_tests")
            same(rs,raw.loc[(raw.exposure=="chi_poly")&(raw.controls=="none"),"rho"].item())
            manifest['checks']['fig6_road_rank_correlation']=float(rs)
        a.scatter(frame[k],gap,s=21 if marker=="o" else 35,color=c,marker=marker,
                  alpha=.77,edgecolor=white,linewidth=.4,label=label,zorder=3)
    a.legend(loc="center",bbox_to_anchor=(.5,1.11),ncol=2,handlelength=.95,borderpad=0,columnspacing=1.6)
    a.set(xlim=(-.01,.29),ylim=(.135,.37),xticks=[0,.05,.10,.15,.20,.25],
          yticks=np.arange(.15,.36,.05),xlabel=r"Map-view crossing pairs per edge $\chi$",ylabel=r"Signed gap $p_\star-h_{\rm deg}$")
    a.grid(axis='y',color=lt,lw=.55)
    a=ax(f,4.13,1.18,2.52,2.14)
    md={}
    for i,name in enumerate(["road","power","rail","water"]):
        for kind,offset,col,marker in [("targeted",-.14,red,"o"),("localized",.14,teal,"s")]:
            dh=sd[(sd.domain==name)&sd.scenario.str.contains(kind)]
            if dh.empty:
                assert kind=="localized" and name in ["power","water"]
                continue
            yr=dh.auc_change.to_numpy()
            x=i+offset+np.linspace(-.07,.07,len(yr))
            md[name+'_'+kind]=[len(yr),float(np.median(yr))]
            a.scatter(x,yr,color=col,marker=marker,s=20,alpha=.7,edgecolors=white,linewidths=.35)
            a.plot([i+offset-.115,i+offset+.115],[np.median(yr)]*2,color=col,lw=2.25)
    a.axhline(0,lw=.85,color=gray,zorder=0)
    a.legend(handles=[Line2D([],[],ls="none",marker=m,ms=4.5,label=t,color=c)
             for t,c,m in [('Static targeted',red,'o'),('Localized',teal,'s')]],
             loc="center",bbox_to_anchor=(.5,1.11),ncol=2,handlelength=.7,borderpad=0,columnspacing=1.1)
    a.set(xlim=(-.56,3.49),ylim=(-.22,.291),xticks=range(4),xticklabels=['Road','Power','Rail','Water'],
          yticks=np.arange(-.2,.21,.1),ylabel="Change in connectivity AUC",xlabel="Network class")
    text(f,.15,.39,r"Bus-to-bus chords:"+r"    RTS-GMLC (assigned)  $\chi$ = "+f"{ch[0]:.3f}"+
         r"    SciGRID (mapped)  $\chi$ = "+f"{ch[1]:.3f}",fontsize=8.8,color=ink)
    text(f,.15,.13,"The 10 reference power cases and 7 water models lack verified route geometry.",fontsize=9,color=gray)
    manifest["checks"]["fig6_graph_medians"]=md
    save(f,"fig6_geometry")

if __name__=="__main__":
    one(); two(); three(); four(); five(); six()
    manifest["script_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/"figure_checks.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    if z: z.close()

