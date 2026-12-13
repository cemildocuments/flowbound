"""Structural schematic of an exporter-boundary evasion.

The integer-time mathematical example is drawn directly without fitted data.
"""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp'/'matplotlib'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,Circle
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'lines.linewidth':1.6,'savefig.bbox':'tight','savefig.pad_inches':.035,'figure.dpi':140,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
BLUE='#0072B2';ORANGE='#D55E00';GREEN='#009E73';GRAY='#64748B'
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'));fig.savefig(OUT/(name+'.png'),dpi=300);plt.close(fig)
# Structural counterexample, with exact integer ticks and no fitted data.
f,ax=plt.subplots(1,2,figsize=(7.15,2.4),gridspec_kw={'width_ratios':[1.08,1]})
a=ax[0]
for y,t,c,label in [(1.1,[0,2,4],ORANGE,'Original: one alarmed record'),(.25,[0,2,12],GREEN,'After delay: two benign records')]:
 a.hlines(y,-.4,13,color='#CBD5E1',lw=1)
 for k,v in enumerate(t):a.vlines(v,y-.13,y+.13,color=c,lw=3);a.text(v,y-.21,f'{k+1}',ha='center',va='top',fontsize=7)
 a.text(-.4,y+.25,label,weight='bold',color='black')
a.annotate('',xy=(12,.25),xytext=(4,1.1),arrowprops={'arrowstyle':'->','color':GRAY,'lw':1.2});a.text(8,.89,r'$+8$ ticks',color='black',rotation=-24,ha='center')
a.axvline(12,0,.32,color=GREEN,ls=':',lw=1);a.text(10,-.18,'idle expiry at 12',ha='center',color='black',fontsize=7)
a.set(xlim=(-.6,13.5),ylim=(-.35,1.7),xlabel='Time (ticks)',yticks=[],xticks=[0,2,4,10,12],title=r'(a) Timeout $\tau=10$; alarm if record has $\geq3$ packets')
a.spines['left'].set_visible(False)
a=ax[1];a.axis('off');xs=np.linspace(.05,.95,4)
for k,x in enumerate(xs):a.add_patch(Circle((x,.38),.035,fc='white',ec=BLUE,lw=1.3));a.text(x,.38,str(k),ha='center',va='center',weight='bold')
for i,j,c,rad,txt in [(0,1,GRAY,0,'0'),(1,2,GRAY,0,'8'),(2,3,GREEN,0,'8'),(0,2,GREEN,-.42,'0'),(1,3,GRAY,.4,'8')]:
 a.add_patch(FancyArrowPatch((xs[i]+.03,.38),(xs[j]-.035,.38),arrowstyle='-|>',connectionstyle=f'arc3,rad={rad}',mutation_scale=8,lw=1.6 if c==GREEN else .8,color=c));a.text((xs[i]+xs[j])/2,.38+(.17 if rad<0 else -.18 if rad>0 else .06),txt,color='black',ha='center')
a.text(.5,.83,'(b) Benign-segment graph',ha='center',weight='bold',fontsize=9)
a.text(.5,.68,'Nodes = number of packets consumed',ha='center',fontsize=7)
a.text(.5,.02,r'Minimum path cost $C^*=8$; fixed-partition cost $=\infty$',ha='center',fontsize=7)
a.set(xlim=(-.03,1.03),ylim=(-.05,1))
f.tight_layout(w_pad=2);save(f,'boundary_mechanism')
