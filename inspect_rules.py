"""Read-only inspection of evolvingfuzzysystems 0.1.5 internals.
Never replaces the library's prediction or training methods.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Snapshot:
    t: int
    ids: tuple
    centers: np.ndarray
    sigmas: np.ndarray
    weights: np.ndarray
    support: np.ndarray
    params: np.ndarray
    W: np.ndarray
    modes: tuple
    counts: np.ndarray


class RuleTracker:
    """External identities for rules surviving between observations.
    Holds old object references until the next check to avoid Python id reuse.
    Does not see rules born and pruned within the same upstream update.
    """
    def __init__(self):
        self.previous = {}
        self.next_id = 1
        self.events = []

    def observe(self, model, t):
        current = {}
        for rule in model.rules:
            key = id(rule)
            if key in self.previous:
                rid = self.previous[key][1]
            else:
                rid = self.next_id
                self.next_id += 1
                self.events.append((t,rid,'appeared'))
            current[key] = (rule,rid)
        for key, (_,rid) in self.previous.items():
            if key not in current:
                self.events.append((t,rid,'disappeared'))
        self.previous = current
        return tuple(rid for _,rid in current.values())

    def snapshot(self, model, t):
        ids = tuple(self.previous[id(r)][1] for r in model.rules)
        return Snapshot(t,ids,np.stack([r.center.copy() for r in model.rules]),
                        np.array([r.sigma for r in model.rules]),
                        np.stack([r.w.copy() for r in model.rules]),
                        np.array([r.support for r in model.rules]),
                        np.array([[r.g1,r.g2,r.z] for r in model.rules]),model.W.copy(),
                        tuple(getattr(r,"mode","MEAN") for r in model.rules),
                        np.stack([r.class_counts.copy() for r in model.rules]))


def explain(model,x,ids):
    """Exact local decomposition, using the active upstream rule outputs."""
    x=np.asarray(x,float).ravel()
    if len(ids)!=len(model.rules): raise ValueError('Rule IDs not aligned.')
    firing=np.asarray(model._compute_rule_outputs(x))
    bias=model.W[0].copy()
    contributions=firing[:,None]*model.W[1:]
    scores=np.asarray(model._forward_scores(x))
    np.testing.assert_allclose(bias+contributions.sum(axis=0),scores,atol=1e-10)
    prediction=model.predict_one(x)
    assert prediction==int(np.argmax(scores))
    a=np.stack([np.exp(-.5*((x-r.center)/max(r.sigma,1e-6))**2) for r in model.rules])
    w=np.stack([r.w for r in model.rules]); modes=[getattr(r,'mode','MEAN') for r in model.rules]
    if all(m=='MEAN' for m in modes):
        den=w.sum(axis=1,keepdims=True)
        raw_parts=np.divide(a*w,den,out=np.zeros_like(a),where=den>0)
        raw=raw_parts.sum(axis=1); expected=raw/raw.sum() if raw.sum()>0 else raw
    else:
        from enfs_uni0_revised import uninull
        expected=np.array([uninull(aa,ww,r.mode,r.z) for aa,ww,r in zip(a,w,model.rules)])
        raw=expected
    np.testing.assert_allclose(expected,firing,atol=1e-10)
    return dict(ids=list(ids),x=x.tolist(),prediction=int(prediction),scores=scores.tolist(),
                firing=firing.tolist(),bias=bias.tolist(),contributions=contributions.tolist(),
                memberships=a.tolist(),weights=w.tolist(),modes=modes,raw_firing=raw.tolist())


def degree_change(before,after,rid):
    """Paper-inspired max Gaussian intersection + product t-norm.
    Width-only changes at identical centers are invisible to this metric.
    """
    i=before.ids.index(rid); j=after.ids.index(rid)
    d=(before.centers[i]-after.centers[j])/(before.sigmas[i]+after.sigmas[j])
    return float(-np.expm1(-.5*np.dot(d,d)))


def linguistic_terms(X_initial):
    """Fixed, descriptive cut points in standardized coordinates (not learned fuzzy sets)."""
    return np.quantile(np.asarray(X_initial), [1/3, 2/3], axis=0)


def describe_rules(snap, min_weight=0.0, cuts=None, names=None):
    """Faithful numerical antecedents plus optional descriptive linguistic labels.

    We never label the active weighted mean as logical AND or OR. All numerical
    weights and signed coefficients retain their original upstream meanings.
    """
    d=snap.centers.shape[1]
    names=names or [f'x{j+1}' for j in range(d)]
    output=[]
    for i,rid in enumerate(snap.ids):
        antecedents=[]
        for j,(c,w) in enumerate(zip(snap.centers[i],snap.weights[i])):
            if w < min_weight: continue
            term='near' if cuts is None else ('Low' if c<cuts[0,j] else 'High' if c>cuts[1,j] else 'Medium')
            antecedents.append(dict(feature=names[j],term=term,center=float(c),sigma=float(snap.sigmas[i]),weight=float(w)))
        coefs=snap.W[i+1]
        output.append(dict(rule_id=int(rid),antecedents=antecedents,hidden=d-len(antecedents),
                           coefficients=coefs.tolist(),preferred_class=int(np.argmax(coefs)),
                           support=int(snap.support[i]),stored_g1_g2_z=snap.params[i].tolist(),
                           mode=snap.modes[i], class_counts=snap.counts[i].tolist()))
    return output


def rule_text(snap, min_weight=0.0, cuts=None, names=None):
    upstream=all(m=='MEAN' for m in snap.modes)
    lines=[f'Rule base at t={snap.t} | display threshold={min_weight:.2f}',
           'Upstream: normalized weighted means, not AND/OR.' if upstream else 'Experimental revision: weighted fuzzy logical connectives; parameters (g,u,beta).',
           'Low/Medium/High are descriptive labels from fixed initial terciles; numeric Gaussian parameters are authoritative.',
           'Random fixed feature weights.' if upstream else 'Incremental class-separability weights shared by all rules.',
           'Signed consequent coefficients are not probabilities; class counts are descriptive, not model scores.',
           'Coordinates standardized using warm-up data only.', '']
    for r in describe_rules(snap,min_weight,cuts,names):
        parts=[f"({a['feature']} is {a['term']}; center={a['center']:+.3f}, sigma={a['sigma']:.3f}, impact={a['weight']:.3f})" for a in r['antecedents']]
        if not parts: parts=['[all antecedents hidden by display threshold]']
        mode=r['mode']; join={'AND':' AND ', 'OR':' OR ', 'MIXED':' AND/OR ', 'MEAN':' ; '}[mode]
        coeff=', '.join(f'C{j}: {v:+.4f}' for j,v in enumerate(r['coefficients']))
        lines += [f"R{r['rule_id']:03d}", '  IF '+join.join(parts),
                  f"  AGGREGATION: {mode}; (g,u,beta)={r['stored_g1_g2_z']}" if mode!='MEAN' else '  AGGREGATION: normalized weighted mean; stored operator parameters inactive',
                  f"  THEN score coefficients [{coeff}] | coefficient preference: C{r['preferred_class']}",
                  f"  Cloud support={r['support']} | recorded class counts={r['class_counts']} | hidden terms={r['hidden']}", '']
    lines.append('Bias: '+str(snap.W[0].tolist()))
    lines.append('Display filtering does not change model predictions. MIXED denotes a region-dependent operator, not a fixed Boolean expression.')
    return '\n'.join(lines)+'\n'
