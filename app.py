"""Interactive inspection of actual historical rule states; Streamlit is optional."""
import streamlit as st
import pandas as pd
import numpy as np
from demo import run
from inspect_rules import describe_rules,rule_text,degree_change
st.set_page_config(page_title='ENFS-Uni0 Interpretability Playground',layout='wide')
st.title('ENFS-Uni0 | Evolving rule knowledge')
st.caption('Experimental reconstruction • Neurocomputing 2021 • [Paper](https://doi.org/10.1016/j.neucom.2021.04.065) • [Upstream library](https://github.com/kaikerochaalves/evolvingfuzzysystems)')
with st.sidebar:
 variant=st.selectbox('Implementation',['revised','upstream']); scenario=st.selectbox('Scenario',['sensors','geometry']); classes=2 if scenario=='sensors' else st.selectbox('Classes',[2,3]); drift=st.selectbox('Concept drift',['gradual','abrupt','recurring','static']); seed=st.number_input('Seed',min_value=0,value=42); cap=st.slider('Rule budget',3,20,10); ff=st.slider('Forgetting factor',.95,1.,.99,.01); mode=st.selectbox('Connective policy',['endpoints','AND','OR','MIXED']); weighting=st.selectbox('Feature weighting',['lofo','single']); go=st.button('Run stream',type='primary')
if go or 'result' not in st.session_state:
 try: st.session_state.result=run(classes=classes,variant=variant,scenario=scenario,drift=drift,seed=int(seed),max_rules=cap,lambda_ff=ff,connective=mode,weighting=weighting)
 except ImportError as e: st.error(f'Optional dependency unavailable: {e}. Install requirements-upstream.txt.');st.stop()
r=st.session_state.result; s=r['summary']; st.write(f"Displayed run: {s['variant']} | {s['scenario']} | {s['classes']} classes | seed {s['seed']}")
a,b,c=st.columns(3);a.metric('Prequential accuracy',f"{s['accuracy']:.1%}");b.metric('Frozen accuracy',f"{s['frozen_accuracy']:.1%}");c.metric('Final rules',s['final_rules'])
if s['variant']=='upstream':st.warning('Upstream uses normalized weighted means and fixed random rule weights; its stored logical parameters are inactive.')
else: st.info('Experimental revision: logical neurons, incremental feature weights, supervised cloud evolution and Bolasso. Not a published-result replication.')
tabs=st.tabs(['Fuzzy rules','Feature relevance','Rule evolution','Memberships','Local explanations','Performance'])
ss=r['snaps']; snap=ss[st.slider('Historical state index (post-update)',0,len(ss)-1,len(ss)-1)];st.caption(f'State after {snap.t} observations')
with tabs[0]:
 threshold=st.slider('Minimum displayed feature impact',0.,1.,.2,.05); st.text(rule_text(snap,threshold,cuts=r['cuts'],names=r['names']));st.download_button('Export displayed rules',rule_text(snap,threshold,cuts=r['cuts'],names=r['names']),'rules.txt')
with tabs[1]:
 df=pd.DataFrame(r['rows']).set_index('t');st.line_chart(df[[f'w{i}' for i in range(len(r['names']))]].rename(columns={f'w{i}':v for i,v in enumerate(r['names'])}));st.caption('Upstream: mean over currently active fixed random weights. Revision: global incremental separability weights.')
with tabs[2]:
 st.line_chart(df[['rules','max_change']]); rid=st.selectbox('Rule identity',list(snap.ids)); series=[]
 for old in ss:
  if rid in old.ids:
   i=old.ids.index(rid);series.append({'t':old.t,**{f'Class {j}':v for j,v in enumerate(old.W[i+1])}})
 st.line_chart(pd.DataFrame(series).set_index('t'));st.dataframe(pd.DataFrame(r['events'],columns=['t','rule_id','event']))
with tabs[3]:
 j=st.selectbox('Feature',list(range(len(r['names']))),format_func=lambda i:r['names'][i]); xx=np.linspace(r['X'][:,j].min(),r['X'][:,j].max(),200); vals={f'R{rid:03}':np.exp(-.5*((xx-snap.centers[i,j])/snap.sigmas[i])**2) for i,rid in enumerate(snap.ids)};st.line_chart(pd.DataFrame(vals,index=xx));st.caption('Standardized coordinates; no future data used for scaling.')
with tabs[4]:
 t=st.selectbox('Prediction observation',list(r['explanations'])); e=r['explanations'][t]; cls=e['prediction'];st.write(f"Predicted C{cls}; true C{e['true']}; model state t={e['state_t']}");st.bar_chart(pd.DataFrame({'contribution':[e['bias'][cls]]+[v[cls] for v in e['contributions']]},index=['Bias']+[f'R{i:03}' for i in e['ids']]));st.json(e,expanded=False);st.caption('Contributions plus bias reconstruct the signed score, not a probability.')
with tabs[5]:
 st.line_chart(pd.DataFrame({'evolving':df.correct.expanding().mean(),'frozen':df.frozen_correct.expanding().mean(),'rolling':df.correct.rolling(75).mean()}));st.json(s)
