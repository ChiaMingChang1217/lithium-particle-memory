from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
out=Path(__file__).resolve().parent
src=out.parent
def read(name):
    with (src/name).open() as f: return list(csv.DictReader(f))
colors=["#00796D","#536889","#B55021"]
hist=["fast_slow","constant","slow_fast"]
names=["Fast–slow","Constant","Slow–fast"]
styles=["-","--","-."]
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#87979A","axes.labelcolor":"#233941","text.color":"#19333D","pdf.fonttype":42})
fig,ax=plt.subplots(1,3,figsize=(11.4,4.25),gridspec_kw={"width_ratios":[1,1.1,1.35]})
fig.subplots_adjust(left=.06,right=.985,top=.76,bottom=.22,wspace=.47)
def title(a,s): a.set_title(s,loc="left",fontsize=12,fontweight="bold",pad=15)
def save(fig,name):
    for ext in ("png","pdf"): fig.savefig(out/f"{name}.{ext}",dpi=320,bbox_inches="tight",pad_inches=.22)
a,b,c=ax
title(a,"A   Write the memory")
for n,levels,col,ls in zip(names,[(1.5,.5),(1,1),(.5,1.5)],colors,styles):
    a.plot([0,.5,.5,1],[levels[0]]*2+[levels[1]]*2,ls,color=col,lw=2.7,label=n)
a.set(xlim=(0,1),ylim=(0,1.8),xlabel="Fraction of charging time",ylabel="Current / baseline current",xticks=[0,.5,1])
a.legend(loc="lower left",fontsize=8,frameon=False)
title(b,"B   Fix the profile")
b.set(xlim=(-1.25,1.25),ylim=(-1.35,1.35),aspect="equal");b.axis("off")
for r in np.linspace(.91,.01,90):
    b.add_patch(Circle((0,.13),r,color=plt.cm.Blues(.21+.53*r/.91),lw=0))
b.annotate("",(.9,.13),(0,.13),arrowprops={"arrowstyle":"->","color":"#163341"})
b.text(.4,.23,"R",ha="center")
b.text(0,-1.0,"One concentration field",ha="center",weight="bold",fontsize=10)
b.text(0,-1.22,"Three inherited states",ha="center",fontsize=9)
title(c,"C   Measure the wait")
rows=read("memory_n96_s640.csv")
for n,h,col,ls in zip(names,hist,colors,styles):
    sub=[r for r in rows if r["recipient"]=="constant" and r["donor"]==h]
    v=np.array([float(r["variance"]) for r in sub]);t=np.array([float(r["time_s"]) for r in sub])/60
    c.semilogy(t,v/v[0],ls,color=col,lw=2.5)
    cross=np.interp(.05,(v/v[0])[::-1],t[::-1]);c.scatter(cross,.05,color=col,zorder=5)
    c.annotate(f"{cross:.1f}",(cross,.05),xytext=(0,10 if h!="constant" else -17),textcoords="offset points",ha="center",color=col,weight="bold")
c.axhline(.05,color="#737F80",ls=":",lw=1);c.set(xlabel="Rest time (min)",ylabel="Remaining variance, V / V₀",ylim=(.003,1.25),xlim=(0,38))
save(fig,"Figure_1_memory_experiment")
fig,(a,b)=plt.subplots(1,2,figsize=(9.6,3.9),layout="constrained")
title(a,"A   Memory at fixed concentration")
times=read("rest_times.csv")
for h,n,col,ls in zip(hist,names,colors,styles):
    vals=[]
    for file in ["memory_de0.1_g0.5_n48_s320.csv","memory_n48_s320.csv","memory_de10_g0.5_n48_s320.csv"]:
        row=next(r for r in times if r["source"]==file and r["recipient"]=="constant" and r["donor"]==h)
        vals.append(float(row["time_5pct_s"])/60)
    a.semilogx([.1,1,10],vals,ls,marker="o",color=col,label=n,lw=2)
a.set(xlabel="Relaxation time / diffusion time, De",ylabel="Time to 5% variance (min)")
a.legend(frameon=False,fontsize=8)
title(b,"B   Unaltered charging histories")
for g,col,ls in zip([.2,.5,.8],colors,styles):
    vals=[]
    for de in [.01,.1,1,10,100]:
        r=next(r for r in times if r["source"]==f"scan_de{de:g}_g{g:g}_n48_s320.csv" and r["recipient"]=="constant")
        vals.append(float(r["time_5pct_s"])/60)
    b.semilogx([.01,.1,1,10,100],vals,ls,marker="o",color=col,lw=2,label=f"g = {g}")
    for de,v in zip([.01,.1,1,10,100],vals):
        if np.isnan(v): b.plot(de,2237.73/60,marker="^",mfc="white",mec=col)
b.set(xlabel="Relaxation time / diffusion time, De",ylabel="Time to 5% variance (min)")
b.legend(frameon=False,fontsize=8)
save(fig,"Figure_2_timescales")
