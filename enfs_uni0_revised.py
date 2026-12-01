"""Experimental ENFS-Uni0 candidate, based on Souza & Lughofer (2021).
Independent implementation; not the released evolvingfuzzysystems classifier.
See docs/METHOD.md for explicit reconstruction choices.
"""
from dataclasses import dataclass
import numpy as np


def uninull(a,w,mode='AND',beta=.5):
    """Table 4 endpoint cases, plus a valid interior ordinal-sum special case.
    Interior: g=0,u=1; local probabilistic sum/product and beta cross-region.
    Relevance transformation is applied in the normalized local interval.
    """
    a=np.asarray(a,float); w=np.asarray(w,float)
    if np.any((a<0)|(a>1)|(w<0)|(w>1)): raise ValueError('Inputs must be in [0,1].')
    if mode=='AND': return float(np.prod(1-w*(1-a)))
    if mode=='OR': return float(1-np.prod(1-w*a))
    if mode!='MIXED' or not 0<beta<1: raise ValueError('Invalid neuron mode/beta.')
    # The boundary is absorbing; two local neutral elements are 0 and 1.
    if np.any(a==beta) or (np.any(a<beta) and np.any(a>beta)): return float(beta)
    if np.all(a<beta): return float(beta*(1-np.prod(1-w*a/beta)))
    return float(beta+(1-beta)*np.prod(1-w*(1-a)/(1-beta)))


def ordinal_pair(x,y,beta=.5):
    return uninull([x,y],[1,1],'MIXED',beta)


class Separability:
    """Dy-Brodley single-feature or LOFO, full class Welford moments."""
    def __init__(self,d,mode='lofo'):
        self.d=d; self.mode=mode; self.stats={}; self.weights=np.ones(d)
    def update(self,x,y):
        n,m,M=self.stats.get(y,(0,np.zeros(self.d),np.zeros((self.d,self.d))))
        delta=x-m; m=m+delta/(n+1)
        self.stats[y]=(n+1,m,M+np.outer(delta,x-m))
    def compute(self):
        if len(self.stats)<2 or self.d==1: return self.weights.copy()
        N=sum(n for n,_,_ in self.stats.values())
        mean=sum(n*m for n,m,_ in self.stats.values())/N
        Sw=sum(M/max(n-1,1) for n,_,M in self.stats.values())/len(self.stats)
        Sb=sum(n*np.outer(m-mean,m-mean) for n,m,_ in self.stats.values())/N
        if self.mode=='single':
            J=np.maximum(0,np.diag(Sb)/(np.diag(Sw)+1e-8)); self.weights=J/J.max() if J.max()>1e-12 else np.ones(self.d)
        else:
            J=[]
            for k in range(self.d):
                mask=np.arange(self.d)!=k; A=Sw[np.ix_(mask,mask)]; B=Sb[np.ix_(mask,mask)]
                J.append(max(0,float(np.trace(np.linalg.solve(A+1e-8*np.eye(len(A)),B)))))
            J=np.asarray(J); self.weights=1-(J-J.min())/J.max() if J.max()>1e-12 else np.ones(self.d)
        return np.clip(self.weights,0,1).copy()


def adpa_initial(X):
    """Density ranking, nearest-neighbor chain, local peaks, cloud filtering.
    Euclidean distance throughout; deterministic tie handling, singleton guard.
    """
    U,counts=np.unique(X,axis=0,return_counts=True)
    if len(U)==1: return U.copy(),np.zeros(len(X),int)
    D=np.linalg.norm(U[:,None]-U[None,:],axis=2)
    density=counts/np.maximum((D**2)@counts,1e-12)
    pos=int(np.argmax(density)); order=[pos]; remaining=np.ones(len(U),bool); remaining[pos]=False
    for _ in range(len(U)-1):
        pos=int(np.argmin(np.where(remaining,D[pos],np.inf))); order.append(pos); remaining[pos]=False
    peaks=[order[0]]
    for i in range(1,len(order)-1):
        if density[order[i]]>density[order[i-1]] and density[order[i]]>=density[order[i+1]]: peaks.append(order[i])
    if density[order[-1]]>density[order[-2]]: peaks.append(order[-1])
    centers=U[peaks]
    def assign(C): return np.argmin(np.linalg.norm(X[:,None]-C[None,:],axis=2),axis=1)
    for _ in range(len(centers)+1):
        labels=assign(centers); groups=[X[labels==i] for i in range(len(centers))]
        kept=[g for g in groups if len(g)>=2] or [max(groups,key=len)]
        C=np.stack([g.mean(0) for g in kept]); n=np.array([len(g) for g in kept]);
        if len(C)<=2: centers=C; break
        dist=np.linalg.norm(C[:,None]-C[None,:],axis=2); ds=dist[np.triu_indices(len(C),1)]
        for _ in range(2): ds=ds[ds<=ds.mean()+1e-12]
        radius=float(ds.mean()/2) if len(ds) else 0.
        dens=n/np.maximum((dist**2)@n,1e-12)
        ids=[i for i in range(len(C)) if not any((dist[i,j]<radius and (dens[j]>dens[i] or (dens[j]==dens[i] and j<i))) for j in range(len(C)) if i!=j)]
        centers=C[ids or [int(np.argmax(dens))]]
        if len(centers)==len(groups): break
    return centers,assign(centers)


@dataclass
class Rule:
    center: np.ndarray
    sigma: float
    support: int
    w: np.ndarray
    g1: float
    g2: float
    z: float
    class_counts: np.ndarray
    mode: str


class ENFS_Uni0_Revised:
    """API-compatible experimental candidate. No upstream code modification."""
    def __init__(self,n_features,n_classes,lambda_ff=1.,q0=1000.,sim_threshold=None,max_rules=None,random_state=42,
                 weighting='lofo',connective='endpoints',bootstrap=16,consensus=.6,lasso_alpha=.005,purity=.8):
        if n_features<1 or n_classes<2 or not 0<lambda_ff<=1 or q0<=0 or (max_rules is not None and max_rules<1): raise ValueError('Invalid dimensions or RLS settings')
        if weighting not in ('lofo','single') or connective not in ('endpoints','AND','OR','MIXED'): raise ValueError('Invalid mode')
        if bootstrap<0 or not 0<consensus<=1 or not 0<purity<=1 or lasso_alpha<=0: raise ValueError('Invalid selection setting')
        self.n_features=n_features; self.n_classes=n_classes; self.lambda_ff=lambda_ff; self.q0=q0; self.max_rules=max_rules; self.sim_threshold=sim_threshold
        self.rng=np.random.default_rng(random_state); self.connective=connective; self.bootstrap=bootstrap; self.consensus=consensus; self.alpha=lasso_alpha; self.purity=purity
        self.sep=Separability(n_features,weighting); self.rules=[]; self.K=0; self.mean=np.zeros(n_features); self.M2=0.; self.W=None; self.P=None; self.history_n_rules=[]; self.bolasso=[]
    @property
    def n_rules_(self): return len(self.rules)
    def _global(self,x):
        self.K+=1; delta=x-self.mean; self.mean+=delta/self.K; self.M2+=float(delta@(x-self.mean))
    def _add(self,c,s,n,counts):
        mode=str(self.rng.choice(['AND','OR'])) if self.connective=='endpoints' else self.connective
        b={'AND':0.,'OR':1.,'MIXED':.5}[mode]
        self.rules.append(Rule(c.copy(),max(float(s),.08),int(n),self.sep.weights.copy(),0.,1.,b,counts.copy(),mode))
        if self.W is not None:
            self.W=np.vstack([self.W,np.zeros((1,self.n_classes))]); P=np.zeros((len(self.W),len(self.W))); P[:-1,:-1]=self.P; P[-1,-1]=self.q0; self.P=P
    def _remove(self,i):
        self.rules.pop(i)
        if self.W is not None: self.W=np.delete(self.W,i+1,axis=0); self.P=np.delete(np.delete(self.P,i+1,axis=0),i+1,axis=1)
    def _budget(self):
        while self.max_rules is not None and self.n_rules_>self.max_rules: self._remove(int(np.argmin([r.support for r in self.rules])))
    def _compute_rule_outputs(self,x):
        return np.array([uninull(np.exp(-.5*((x-r.center)/r.sigma)**2),r.w,r.mode,r.z) for r in self.rules])
    def _forward_scores(self,x):
        if self.W is None: return np.zeros(self.n_classes)
        return np.r_[1.,self._compute_rule_outputs(np.asarray(x,float))]@self.W
    def predict_one(self,x): return int(np.argmax(self._forward_scores(x)))
    def predict(self,X): return np.array([self.predict_one(x) for x in X])
    def fit(self,X,y):
        from sklearn.linear_model import LassoLars
        X=np.asarray(X,float); y=np.asarray(y,int)
        if self.K or len(X)==0 or X.ndim!=2 or X.shape[1]!=self.n_features or len(y)!=len(X) or np.any((y<0)|(y>=self.n_classes)): raise ValueError('fit expects a fresh model and valid nonempty data')
        for x,t in zip(X,y): self._global(x); self.sep.update(x,int(t))
        self.sep.compute(); centers,idx=adpa_initial(X); global_sigma=max(np.sqrt(self.M2/self.K/2),.08)
        for i,c in enumerate(centers):
            group=X[idx==i]
            if not len(group): continue
            sigma=np.sqrt(np.mean(np.sum((group-c)**2,axis=1))) if len(group)>1 else global_sigma
            self._add(c,sigma,len(group),np.bincount(y[idx==i],minlength=self.n_classes))
        self._budget(); Z=np.stack([self._compute_rule_outputs(x) for x in X]); Y=np.eye(self.n_classes)[y]
        if self.bootstrap and self.n_rules_>1:
            votes=np.zeros(self.n_rules_,int)
            for _ in range(self.bootstrap):
                b=self.rng.integers(len(X),size=len(X)); selected=np.zeros(self.n_rules_,bool)
                for k in range(self.n_classes):
                    l=LassoLars(alpha=self.alpha).fit(Z[b],Y[b,k]); selected|=np.abs(l.coef_)>1e-9
                votes+=selected
            freq=votes/self.bootstrap; keep=freq>=self.consensus
            if not keep.any(): keep[np.argmax(freq)]=True
            self.bolasso=[{'initial_index':i,'frequency':float(f),'selected':bool(k)} for i,(f,k) in enumerate(zip(freq,keep))]
            for i in reversed(np.flatnonzero(~keep)): self._remove(int(i))
            Z=Z[:,keep]
        A=np.c_[np.ones(len(X)),Z]; self.W=np.linalg.pinv(A,rcond=1e-8)@Y; self.P=self.q0*np.eye(A.shape[1]); self.history_n_rules.append(self.n_rules_)
        return self
    def learn_one(self,x,y):
        x=np.asarray(x,float).ravel(); y=int(y)
        if x.shape!=(self.n_features,) or not np.all(np.isfinite(x)) or not 0<=y<self.n_classes: raise ValueError('Invalid sample/label')
        self._global(x); self.sep.update(x,y); w=self.sep.compute()
        var=max(self.M2/self.K,1e-12); radius=max(np.sqrt(var/2),.08)
        if not self.rules: birth=True
        else:
            C=np.stack([r.center for r in self.rules]); d=np.linalg.norm(C-x,axis=1); i=int(np.argmin(d)); r=self.rules[i]
            dens=1/(1+np.sum((C-self.mean)**2,axis=1)/var); dx=1/(1+np.sum((x-self.mean)**2)/var)
            purity=r.class_counts.max()/max(r.class_counts.sum(),1)
            birth=dx>dens.max()+1e-12 or dx<dens.min()-1e-12 or d[i]>radius or int(np.argmax(r.class_counts))!=y or purity<self.purity
        if birth:
            self._add(x,radius,1,np.eye(self.n_classes)[y]); self._budget()
        else:
            r.support+=1; r.center+=(x-r.center)/r.support; r.sigma=radius; r.class_counts[y]+=1
        for r in self.rules: r.w=w.copy()
        if self.W is None: self.W=np.zeros((self.n_rules_+1,self.n_classes)); self.P=self.q0*np.eye(self.n_rules_+1)
        a=np.r_[1.,self._compute_rule_outputs(x)]; P=self.P; v=P@a; denom=self.lambda_ff+a@v
        if denom<=0 or not np.isfinite(denom): raise FloatingPointError('Invalid RLS gain')
        self.W+=np.outer(v/denom,np.eye(self.n_classes)[y]-a@self.W)
        P=(P-np.outer(v,v)/denom)/self.lambda_ff; self.P=(P+P.T)/2
        if not np.all(np.isfinite(self.W)) or not np.all(np.isfinite(self.P)): raise FloatingPointError('Nonfinite RLS state')
        self.history_n_rules.append(self.n_rules_)
    def partial_fit(self,X,y):
        for x,t in zip(X,y): self.learn_one(x,t)
        return self
