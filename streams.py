"""Deterministic educational streams. Drift times come from the generator."""
import numpy as np


def make_stream(n=900, warmup=180, classes=2, drift='gradual', seed=42, scenario='geometry'):
    if classes not in (2,3) or n < warmup+100 or warmup<20: raise ValueError('Require 2 or 3 classes, warmup >=20, n >= warmup+100')
    if drift not in ('static','abrupt','gradual','recurring'): raise ValueError('Unknown drift')
    if scenario not in ('geometry','sensors'): raise ValueError('Unknown scenario')
    if scenario=='sensors' and classes!=2: raise ValueError('Sensor stream is binary')
    rng=np.random.default_rng(seed); t0=warmup+(n-warmup)//3; t1=warmup+2*(n-warmup)//3; t=np.arange(n)
    mix=np.zeros(n)
    if drift=='abrupt': mix[t>=t0]=1
    if drift=='gradual': mix=np.clip((t-t0)/max(t1-t0,1),0,1)
    if drift=='recurring': mix[(t>=t0)&(t<t1)]=1
    labels=rng.integers(classes,size=n); labels[:classes]=np.arange(classes)
    switched=rng.random(n)<mix
    if scenario=='sensors':
        # Same marginal sensor distributions; predictive feature changes, plus noise.
        X=rng.choice([-1.,1.],size=(n,3))*1.6+rng.normal(0,.35,size=(n,3))
        index=np.arange(n); X[index,switched.astype(int)]=1.6*(2*labels-1)+rng.normal(0,.35,n)
        X[:,2]=rng.normal(0,1,n)
    else:
        old=np.array([[-2.,-1.2],[2.,1.2]]) if classes==2 else np.array([[-2.,-1.4],[2.,-1.4],[0.,2.]])
        X=old[(labels+switched.astype(int))%classes]+rng.normal(0,.45,size=(n,2))
        X+=mix[:,None]*np.array([.65,-.35])
    return X,labels,mix,(t0,t1)
