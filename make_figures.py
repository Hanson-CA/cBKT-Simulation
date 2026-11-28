"""Draw the three figures of the paper at their printed size (one column, 3.5 in wide; text 6.5-8 pt).
  python make_figures.py        # writes figures/fig_workflow.png (Fig. 1), fig_tradeoff.png (Fig. 2), fig_trajectory.png (Fig. 3)
Fig. 2 reads results/summary.json (run summarize.py first if you re-ran the study); Figs. 1 and 3 are drawn directly."""
import os, json
os.makedirs('figures', exist_ok=True)
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import cbkt_sim as s
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8})

# ---------- workflow figure (one column)
fig,ax=plt.subplots(figsize=(3.45,3.0)); ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis('off')
def box(x,y,w,h,t,fc='white',fs=7):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.15',fc=fc,ec='black',lw=.8))
    ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.15)
def arr(x1,y1,x2,y2): ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=7,lw=.8,color='black',shrinkA=0,shrinkB=0))
RX,RW=4.3,5.6; LX,LW=0.1,3.5; H=1.5
ys=[8.3,6.4,4.5,2.6,0.7]
box(RX,ys[0],RW,H,'Learner rates confidence\n$r_t$ (1–5)',fc='#eeeeee')
box(RX,ys[1],RW,H,'Certainty factor\n$CF_t=r_t/5$')
box(RX,ys[2],RW,H,'$m_t=1.5-CF_t$;  $g_t$ = clip($m_tP_G$)\n$s_t$ = clip($m_tP_S$)',fs=6.6)
box(RX,ys[3],RW,H,'Bayes update of $P(L_t)$,\nthen learning step ($P_T$ fixed)',fs=6.6)
box(RX,ys[4],RW,H,'Mastery estimate ≥ τ ?',fc='#dddddd')
box(LX,ys[2],LW,H,'Fitted once per skill\n(EM, correctness only):\n$P_G, P_S, P_T, P_{L0}$',fc='#f4f4f4',fs=6.2)
box(LX,ys[3],LW,H,'Learner answers\ncorrect $c_t$',fc='#eeeeee')
for a,b in zip(ys[:-1],ys[1:]): arr(RX+RW/2,a,RX+RW/2,b+H)
arr(LX+LW,ys[2]+H/2,RX,ys[2]+H/2)
arr(LX+LW,ys[3]+H/2,RX,ys[3]+H/2)
ax.text(LX+LW/2,ys[4]+H/2,'yes: advance\nno: next item',ha='center',va='center',fontsize=6.4)
fig.subplots_adjust(0,0,1,1); fig.savefig('figures/fig_workflow.png',dpi=300,bbox_inches='tight',pad_inches=.03)


# ---------- Figs. 2 and 3
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.titlesize':8,'axes.labelsize':7.5,
                     'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7})
W=3.5
# ---- Fig. 2: trade-off curves, one column
S=json.load(open('results/summary.json'))
fig,ax=plt.subplots(1,2,figsize=(W,2.1),sharey=True)
for a_,(k,t) in zip(ax,(('moderate','(a) Moderate'),('severe','(b) Severe'))):
    X=S[k]
    for m,lab,st,mk,c in (('std','stdBKT','-','o','#555555'),('cb','cBKT','--','s','black')):
        a_.plot(X[m]['over'],100*np.array(X[m]['under']),st,marker=mk,ms=2.2,lw=1.0,color=c,label=lab)
    a_.axhline(5,color='gray',ls=':',lw=.8); a_.set_title(t)
    a_.set_xlim(0,6); a_.set_ylim(0,45); a_.grid(alpha=.3,lw=.5); a_.set_xticks([0,2,4,6])
    a_.set_xlabel('Over-practice (items)')
ax[0].set_ylabel('Under-practice (%)')
ax[0].text(3.9,6.2,'5% tolerance',color='#444',fontsize=6.5); ax[0].legend(loc='upper right',frameon=False,handlelength=2.2)
fig.subplots_adjust(left=.13,right=.99,top=.89,bottom=.2,wspace=.08)
fig.savefig('figures/fig_tradeoff.png',dpi=600)
# ---- Fig. 3: three learners stacked, one column
C,R,TL,ty,tr,te=s.generate(42,*s.SCEN['moderate'])
PG,PS,PT,PL0=s.fit_em(C[tr])
std=s.run(C[te],None,PG,PS,PT,PL0); cb=s.run(C[te],R[te]/5.0,PG,PS,PT,PL0)
Ct,Rt,TLt,tyt=C[te],R[te],TL[te],ty[te]
gain=np.abs(std-TLt).mean(1)-np.abs(cb-TLt).mean(1)
mastered=TLt.any(1); m=np.where(mastered,TLt.argmax(1)+1,0)
names=['Calibrated','Overconfident','Underconfident']; picks=[]
for k in range(3):
    ids=np.where((tyt==k)&mastered&(m>=4)&(m<=9))[0]
    med=np.sort(gain[ids])[len(ids)//2]; picks.append(ids[np.argmin(np.abs(gain[ids]-med))])
fig,axs=plt.subplots(3,1,figsize=(W,3.3),sharex=True)
x=np.arange(1,s.T_OPP+1)
for ax,k,i in zip(axs,range(3),picks):
    ax.step(x,TLt[i],where='mid',color='#999999',lw=2.2,alpha=.6,label='True mastery')
    ax.plot(x,std[i],'o-',color='#555555',ms=2.2,lw=.9,label='stdBKT')
    ax.plot(x,cb[i],'s--',color='black',ms=2.2,lw=.9,label='cBKT')
    ax.axhline(.85,color='gray',ls=':',lw=.7)
    for t in range(s.T_OPP):
        ax.text(x[t],-0.12,('✓' if Ct[i,t] else '✗')+str(Rt[i,t]),ha='center',va='top',fontsize=6.5,color='black')
    ax.set_title(f'({"abc"[k]}) {names[k]} learner',fontsize=7.5,loc='left',pad=2)
    ax.text(15.4,.82,'τ = 0.85',fontsize=6.5,color='#444',va='top',ha='right')
    ax.set_xlim(.5,15.5); ax.set_ylim(-0.03,1.06); ax.set_yticks([0,.5,1]); ax.grid(alpha=.25,lw=.5,axis='y')
    ax.set_xticks([]); ax.set_ylabel('Estimate')
axs[0].legend(loc='upper center',bbox_to_anchor=(.5,1.6),ncol=3,frameon=False,handlelength=2.2)
axs[2].set_xlabel('Practice opportunity 1–15 (✓/✗ = answer, digit = rating)',labelpad=12)
fig.subplots_adjust(left=.13,right=.99,top=.875,bottom=.115,hspace=.62)
fig.savefig('figures/fig_trajectory.png',dpi=600)
for k,i in zip(names,picks): print(k,'idx',i,'mastered at',m[i])
print('wrote figures/fig_workflow.png, fig_tradeoff.png, fig_trajectory.png')
