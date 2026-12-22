"""Paper 1, wider cohort: other devices with the same FDA product codes (newest 1,000 reports per code), same target, same model, same three kinds of folds."""
import sys,json,re,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from common import flatten,vendor_root
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
WRONG=set(eval(re.search(r'WRONG=(\[.*?\])\n',open('p1_codes.py').read()).group(1)))
raw=json.load(open('out/code_reports.json'))['results']; r=flatten(raw).fillna(''); r['code']=[z['_code'] for z in raw]; r=r.drop_duplicates('mdr_report_key'); n0=len(r)
AI=set(pd.read_csv('data/devices.csv').submission); r=r[~r.submission.isin(AI)]; n1=len(r)
r=r[(r.text.str.len()>=20)&(r.product_problems!='')].reset_index(drop=True)
r['v']=r.manufacturer.map(vendor_root); r['v']=np.where(r.v=='',r.manufacturer.str.lower(),r.v); r['g']=np.where(r.submission!='',r.submission,(r.brand_name.str.lower().str.strip()+' | '+r.v))
y=r.product_problems.str.split('; ').map(lambda c:int(any(x in WRONG for x in c))).values; T=(r.event_text+' '+r.mfr_text).str.lower().values; g=r.g.values; v=r.v.values
nd=r.groupby('g').g.transform('size').values; wt=np.minimum(1,25/nd); one=np.ones(len(y)); fa=np.ones(len(y),int)
res={'downloaded':n0,'not_on_ai_list':n1,'n':len(r),'pos':int(y.sum()),'devices':int(len(set(g))),'makers':int(len(set(v))),'pos_makers':int(len(set(v[y==1]))),'pos_devices':int(len(set(g[y==1]))),'codes':int(r.code.nunique()),'years':[int(r.year.min()),int(r.year.max())],'top_maker_share':round(float(pd.Series(v).value_counts().iloc[0]/len(v)),3),'one_sided_devices':int((pd.Series(y).groupby(g).nunique()==1).sum())}; print(res,flush=True)
mk=lambda:make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=20000),LogisticRegression(C=10,class_weight='balanced',max_iter=2000))
def f1(y,p,w): a=(w*(y&p)).sum(); return float(2*a/max(2*a+(w*((1-y)&p)).sum()+(w*(y&(1-p))).sum(),1e-9))
def boot(fn,grp,n=1000):
    rng=np.random.RandomState(4); u,ix=np.unique(grp,return_inverse=True); z=[fn(np.bincount(rng.randint(0,len(u),len(u)),minlength=len(u))[ix]) for _ in range(n)]
    return [round(float(fn(np.ones(len(ix)))),3),round(float(np.percentile(z,2.5)),3),round(float(np.percentile(z,97.5)),3)]
P={}
for s in('random','device','vendor'):
    sp=StratifiedKFold(5,shuffle=True,random_state=0).split(T,y) if s=='random' else StratifiedGroupKFold(5,shuffle=True,random_state=0).split(T,y,g if s=='device' else v); p=np.zeros(len(y),int); lk=np.zeros(len(y),int)
    for a,b in sp:
        c=mk(); c.fit(T[a],y[a]); p[b]=c.predict(T[b])
        if s=='random': m=pd.Series(y[a]).groupby(g[a]).mean(); lk[b]=(pd.Series(g[b]).map(m).fillna(0).values>.5)
    P[s]=p; res[s]={'cap':boot(lambda q:f1(y,p,wt*q),v),'all':round(f1(y,p,one),3)}; print(s,res[s],flush=True)
    if s=='random': res['lookup']={'cap':round(f1(y,lk,wt),3),'all':round(f1(y,lk,one),3)}
res['flag']={'cap':round(f1(y,fa,wt),3),'all':round(f1(y,fa,one),3)}; res['vendor_minus_flag']=boot(lambda q:f1(y,P['vendor'],wt*q)-f1(y,fa,wt*q),v); res['random_minus_vendor']=boot(lambda q:f1(y,P['random'],wt*q)-f1(y,P['vendor'],wt*q),v); res['random_minus_device']=boot(lambda q:f1(y,P['random'],wt*q)-f1(y,P['device'],wt*q),v)
json.dump(res,open('out/ext.json','w'),indent=1); r[['mdr_report_key','code','g','v','year']].assign(y=y,w=wt.round(4),lr_random=P['random'],lr_device=P['device'],lr_vendor=P['vendor']).to_csv('out/ext_predictions.csv',index=False); print(res)
