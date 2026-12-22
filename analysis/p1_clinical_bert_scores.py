"""Paper 1: scores for the clinical BERT predictions written by p1_clinical_bert_colab.ipynb (run on a GPU)."""
import pandas as pd,numpy as np,json
from sklearn.metrics import roc_auc_score
p=pd.read_csv('../supplement/p1_clinicalbert_predictions.csv'); y=p.y.values; w=p.w.values; v=p.maker.values
def f1(y,q,w): a=(w*(y&q)).sum(); return float(2*a/max(2*a+(w*((1-y)&q)).sum()+(w*(y&(1-q))).sum(),1e-9))
def boot(fn,n=2000):
    rng=np.random.RandomState(4); u,ix=np.unique(v,return_inverse=True); z=[fn(np.bincount(rng.randint(0,len(u),len(u)),minlength=len(u))[ix]) for _ in range(n)]
    return [round(fn(np.ones(len(y))),3),round(float(np.percentile(z,2.5)),3),round(float(np.percentile(z,97.5)),3)]
fa=np.ones(len(y),int); res={}
for s in('random','device','vendor'):
    q=(p['prob_'+s].values>=.5).astype(int)
    res[s]={'f1_capped':boot(lambda b:f1(y,q,w*b)),'f1_uncapped':round(f1(y,q,np.ones(len(y))),3),'auc_capped':round(float(roc_auc_score(y,p['prob_'+s],sample_weight=w)),3)}
    if s=='vendor': res['vendor_minus_flag_all']=boot(lambda b:f1(y,q,w*b)-f1(y,fa,w*b))
qv=(p.prob_vendor.values>=.5).astype(int); pos=sorted(set(v[y==1])); neg=sorted(set(v)-set(pos))
res['companies_found_new_maker']=[int(sum(((v==c)&(y==1)&(qv==1)).any() for c in pos)),len(pos)]; res['false_alarm_companies']=[int(sum(((v==c)&(qv==1)).any() for c in neg)),len(neg)]
print(res); json.dump(res,open('out/clinicalbert.json','w'),indent=1)
