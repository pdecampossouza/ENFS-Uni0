"""Figures from actual prediction traces and rule snapshots."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from inspect_rules import describe_rules
from enfs_uni0_revised import uninull
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.grid':True,'grid.alpha':.18,'font.family':'DejaVu Sans'})
COL=['#286CA3','#168579','#BD7743','#905DA6','#5E7694','#BA5574','#668E42']
def save(fig,path):
    fig.tight_layout(); fig.savefig(path,bbox_inches='tight',facecolor='white',dpi=150); plt.close(fig)
def timeline(ax,r):
    if r['summary']['drift']!='static': ax.axvspan(r['bounds'][0]+1,r['bounds'][1]+1,color='#D9DFE6',alpha=.5,label='Generator transition')
    ax.set_xlabel('Observation')
def plot_all(r,out):
    rows=r['rows']; ss=r['snaps']; t=np.array([v['t'] for v in rows]); correct=np.array([v['correct'] for v in rows]); frozen=np.array([v['frozen_correct'] for v in rows]); denom=np.arange(1,len(t)+1)
    f,a=plt.subplots(figsize=(8.8,4)); timeline(a,r)
    a.plot(t,np.cumsum(correct)/denom,label='Evolving, cumulative',color=COL[1],lw=2.1); a.plot(t,np.cumsum(frozen)/denom,label='Frozen, cumulative',color=COL[0],lw=1.5)
    win=min(75,len(t)); a.plot(t[win-1:],np.convolve(correct,np.ones(win)/win,'valid'),label=f'Evolving, rolling {win}',color=COL[2],lw=1.2)
    a.set(ylim=(0,1.04),ylabel='Prequential accuracy',title='Predict first. Observe label. Learn next.'); a.legend(loc='lower left',fontsize=8,ncol=2); save(f,out/'accuracy.png')
    f,a=plt.subplots(figsize=(8.8,3.8)); timeline(a,r)
    for j,name in enumerate(r['names']): a.plot(t,[row[f'w{j}'] for row in rows],label=name,color=COL[j],lw=2)
    a.set(ylabel='Feature weight',ylim=(-.02,1.03),title='Incremental feature importance' if r['summary']['variant']=='revised' else 'Mean of fixed random weights across active rules'); a.legend(loc='best'); save(f,out/'feature_relevance.png')
    f,axs=plt.subplots(2,1,figsize=(8.8,5.4),sharex=True); timeline(axs[0],r);timeline(axs[1],r)
    axs[0].step(t,[v['rules'] for v in rows],where='post',color=COL[0]); axs[0].set(ylabel='Active rules',title='Evolving rule base')
    axs[1].plot(t,[v['max_change'] for v in rows],color=COL[1]); axs[1].set(ylim=(-.02,1.02),ylabel='1 − Gaussian overlap',title='Largest one-step change among surviving rules'); save(f,out/'rule_change.png')
    phases=[ss[0],min(ss,key=lambda s:abs(s.t-sum(r['bounds'])/2)),ss[-1]]
    j=1; lo,hi=np.quantile(r['X'][:,j],[.005,.995]); xx=np.linspace(lo-.8,hi+.8,300)
    f,axs=plt.subplots(1,3,figsize=(11,3.5),sharey=True)
    for a,s,title in zip(axs,phases,['After warm-up','During transition','End of stream']):
        for i,rid in enumerate(s.ids): a.plot(xx,np.exp(-.5*((xx-s.centers[i,j])/s.sigmas[i])**2),color=COL[rid%len(COL)],alpha=.8,lw=1.4,label=f'R{rid:03}')
        a.set(title=f'{title}\nt={s.t}',xlabel=r['names'][j]+' (standardized)',ylim=(-.02,1.04)); a.legend(fontsize=6,ncol=2,loc='lower center')
    axs[0].set_ylabel('Membership'); save(f,out/'memberships.png')
    persist=set(ss[0].ids)&set(ss[-1].ids); rid=max(persist,key=lambda v:abs(ss[-1].W[ss[-1].ids.index(v)+1,0]-ss[0].W[ss[0].ids.index(v)+1,0])) if persist else max(ss[-1].ids,key=lambda v:sum(v in s.ids for s in ss))
    rec=[(s,s.ids.index(rid)) for s in ss if rid in s.ids]; f,axs=plt.subplots(2,1,figsize=(8.8,5.3),sharex=True)
    for j,name in enumerate(r['names']): axs[0].plot([s.t for s,i in rec],[s.centers[i,j] for s,i in rec],label=name,color=COL[j],lw=1.7)
    for j in range(ss[-1].W.shape[1]): axs[1].plot([s.t for s,i in rec],[s.W[i+1,j] for s,i in rec],label=f'Class {j}',color=COL[j],lw=1.7)
    axs[0].set(title=f'Rule R{rid:03} — premise and consequent evolution',ylabel='Center'); axs[1].set(ylabel='Score coefficient',xlabel='Observation'); axs[0].legend(); axs[1].legend(); save(f,out/'persistent_rule.png')
    e=list(r['explanations'].values())[-1]; c=e['prediction']; contrib=np.array(e['contributions'])[:,c]; values=np.r_[e['bias'][c],contrib]; labels=['Bias']+[f'R{i:03}' for i in e['ids']]; idx=np.argsort(np.abs(values)); f,a=plt.subplots(figsize=(8.8,4.4)); a.barh(np.array(labels)[idx],values[idx],color=[COL[1] if v>=0 else COL[2] for v in values[idx]]); a.axvline(0,color='#444',lw=.8); a.set(xlabel='Signed contribution',title=f"Prediction at t={e['t']}, class {c} — score {e['scores'][c]:.3f}"); save(f,out/'local_explanation.png')
    s=ss[-1]; counts=np.zeros((r['summary']['classes'],r['summary']['classes']),int)
    for row in rows: counts[row['y'],row['pred']]+=1
    f,a=plt.subplots(figsize=(4.5,3.8)); a.imshow(counts,cmap='Blues'); a.grid(False); a.set(title='Prequential confusion matrix',xlabel='Predicted class',ylabel='True class',xticks=range(len(counts)),yticks=range(len(counts)))
    for i in range(len(counts)):
        for j in range(len(counts)): a.text(j,i,str(counts[i,j]),ha='center',va='center',color='white' if counts[i,j]>.55*counts.max() else '#18334B')
    save(f,out/'confusion.png')
    rule=max(describe_rules(s,cuts=r['cuts'],names=r['names']),key=lambda d:d['support']); coeff=rule['coefficients']; f,a=plt.subplots(figsize=(9,4)); a.axis('off'); a.text(.03,.94,f"R{rule['rule_id']:03}   |   {rule['mode']}   |   support {rule['support']}",transform=a.transAxes,fontsize=15,weight='bold',color='#173C57'); a.text(.03,.83,'IF  •  linguistic antecedents and exact Gaussian parameters',transform=a.transAxes,weight='bold',color='#173C57')
    for i,term in enumerate(rule['antecedents']):
        y=.70-i*.13; a.text(.03,y,f"{term['feature']} is {term['term']}    c={term['center']:+.2f}, σ={term['sigma']:.2f}",transform=a.transAxes,va='center'); a.add_patch(plt.Rectangle((.64,y-.022),.23,.044,color='#E4EAF0',transform=a.transAxes)); a.add_patch(plt.Rectangle((.64,y-.022),.23*term['weight'],.044,color=COL[1],transform=a.transAxes)); a.text(.89,y,f"{term['weight']:.2f}",transform=a.transAxes,va='center')
    a.text(.03,.23,'THEN  •  class score coefficients',transform=a.transAxes,weight='bold',color='#173C57'); a.text(.03,.12,'   |   '.join(f'C{j}: {v:+.3f}' for j,v in enumerate(coeff)),transform=a.transAxes,fontsize=12); a.text(.03,.025,'Weights are displayed as impacts. Coefficients are not calibrated probabilities.',transform=a.transAxes,fontsize=8,color='#526475'); save(f,out/'rule_card.png')

def operator_surfaces(path):
    grid=np.linspace(0,1,100); x,y=np.meshgrid(grid,grid); f,axs=plt.subplots(1,3,figsize=(10,3.4),sharex=True,sharey=True)
    for a,mode,z in zip(axs,['AND','OR','MIXED (β = 0.5)'],[x*y,x+y-x*y,np.where((x<=.5)&(y<=.5),x+y-2*x*y,np.where((x>=.5)&(y>=.5),.5+2*(x-.5)*(y-.5),.5))]):
        im=a.imshow(z,extent=[0,1,0,1],origin='lower',vmin=0,vmax=1,cmap='viridis'); a.set(title=mode,xlabel='Membership 1'); a.grid(False)
    axs[0].set_ylabel('Membership 2'); f.colorbar(im,ax=list(axs),shrink=.73,label='Neuron activation'); f.subplots_adjust(left=.08,right=.88,bottom=.15,top=.88,wspace=.2); f.savefig(path,bbox_inches='tight',facecolor='white',dpi=150); plt.close(f)
