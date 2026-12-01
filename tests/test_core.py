import unittest
import numpy as np
from enfs_uni0_revised import ENFS_Uni0_Revised,uninull,ordinal_pair,Separability,adpa_initial
from inspect_rules import RuleTracker,explain,degree_change,rule_text,linguistic_terms
from demo import run

class TestOperators(unittest.TestCase):
 def test_endpoints(self):
  self.assertAlmostEqual(uninull([.3,.7],[1,1],'AND'),.21)
  self.assertAlmostEqual(uninull([.3,.7],[1,1],'OR'),.79)
 def test_zero_weight_endpoint(self):
  for mode in ('AND','OR'):
   self.assertAlmostEqual(uninull([.3,.7],[1,0],mode),.3)
 def test_interior_neutrals_absorber(self):
  for x in np.linspace(0,1,11):
   self.assertAlmostEqual(ordinal_pair(x,.5),.5)
   self.assertAlmostEqual(ordinal_pair(x,0 if x<=.5 else 1),x)
 def test_interior_associative_commutative_monotone(self):
  g=np.linspace(0,1,11)
  for x in g:
   for y in g:
    self.assertAlmostEqual(ordinal_pair(x,y),ordinal_pair(y,x))
    z=[ordinal_pair(x,v) for v in g];self.assertTrue(np.all(np.diff(z)>=-1e-12))
    for t in g:self.assertAlmostEqual(ordinal_pair(ordinal_pair(x,y),t),ordinal_pair(x,ordinal_pair(y,t)))

class TestLearning(unittest.TestCase):
 def test_separability(self):
  rng=np.random.default_rng(42); s=Separability(3)
  for i in range(300):
   y=i%2; s.update(np.array([2*(2*y-1),0.,0.])+rng.normal(0,.3,3),y)
  w=s.compute();self.assertAlmostEqual(w[0],1);self.assertLess(max(w[1:]),.1)
 def test_class_mismatch_birth(self):
  m=ENFS_Uni0_Revised(2,2,bootstrap=0,connective='AND');m.learn_one([0.,0.],0);m.learn_one([0.,0.],1)
  self.assertEqual(m.n_rules_,2);self.assertTrue(np.array_equal(m.rules[1].class_counts,[0,1]))
 def test_budget_and_dimensions(self):
  m=ENFS_Uni0_Revised(2,2,max_rules=3)
  for i in range(30):
   m.learn_one([float(i),float(i%2)],i%2); self.assertLessEqual(m.n_rules_,3);self.assertEqual(m.W.shape,(m.n_rules_+1,2));self.assertEqual(m.P.shape,(m.n_rules_+1,)*2);self.assertTrue(np.allclose(m.P,m.P.T));self.assertTrue(np.isfinite(m.W).all())
 def test_adpa_degenerate(self):
  c,i=adpa_initial(np.ones((10,2)));self.assertEqual(c.shape,(1,2));self.assertTrue(np.all(i==0))
 def test_fit_and_explanation(self):
  rng=np.random.default_rng(42); X=rng.normal(size=(80,2)); y=(X[:,0]>0).astype(int);m=ENFS_Uni0_Revised(2,2,max_rules=8);m.fit(X,y)
  tr=RuleTracker();ids=tr.observe(m,80);s=tr.snapshot(m,80);w=m.W.copy();k=m.K;ex=explain(m,X[0],ids)
  self.assertTrue(np.allclose(np.array(ex['bias'])+np.array(ex['contributions']).sum(0),ex['scores']));self.assertEqual(m.K,k);self.assertTrue(np.array_equal(w,m.W))
  self.assertEqual(degree_change(s,s,ids[0]),0);self.assertIn('THEN',rule_text(s,cuts=linguistic_terms(X)))
 def test_reproducibility(self):
  a=run(n=180,warmup=50,scenario='sensors',seed=42);b=run(n=180,warmup=50,scenario='sensors',seed=42);self.assertEqual(a['summary'],b['summary']);self.assertEqual([x['pred'] for x in a['rows']],[x['pred'] for x in b['rows']])
 def test_multiclass(self):
  r=run(n=180,warmup=50,classes=3,variant='revised');self.assertEqual(len(r['rows']),130);self.assertTrue(all(0<=x['pred']<3 for x in r['rows']))
 def test_upstream_comparison(self):
  try: from evolvingfuzzysystems.classification import ENFS_Uni0
  except ImportError: self.skipTest('Install optional pinned upstream package')
  r=run(n=180,warmup=50,variant='upstream');self.assertEqual(len(r['rows']),130);self.assertTrue(all(v=='MEAN' for v in r['snaps'][-1].modes))
if __name__=='__main__':unittest.main()
