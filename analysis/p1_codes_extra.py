"""Product-lookup baseline (never reads the text) and the study without repeated narratives. Uses out/codes_predictions.csv."""
import re,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
r=pd.read_csv('data/reports.csv',dtype=str).fillna(''); P=pd.read_csv('out/codes_predictions.csv',dtype={'mdr_report_key':str,'submission':str}).merge(r[['mdr_report_key','event_text','mfr_text']],on='mdr_report_key')
y=P.wrong_result_code.values; g=P.submission.values; v=P.v.values; w=P.weight_capped.values; T=(P.event_text.fillna('')+' '+P.mfr_text.fillna('')).str.lower().values
def f1(y,p,w): a=(w*(y&p)).sum(); return 2*a/(2*a+(w*((1-y)&p)).sum()+(w*(y&(1-p))).sum())
res={}
z=[]
for s in range(5):
    p=np.zeros(len(y),int)
    for a,b in StratifiedKFold(5,shuffle=True,random_state=s).split(T,y):
        m=pd.Series(y[a]).groupby(g[a]).mean(); p[b]=(pd.Series(g[b]).map(m).fillna(0).values>.5).astype(int)
    z.append((f1(y,p,np.ones(len(y))),f1(y,p,w)))
res['lookup_random']={'all':round(np.mean([q[0] for q in z]),3),'cap':round(np.mean([q[1] for q in z]),3)}
nt=pd.Series([' '.join(re.sub(r'\([a-z]\)\(\d+\)|\d+|[^a-z ]',' ',q).split()) for q in T]); k=~nt.duplicated().values; n=pd.Series(g[k]).map(pd.Series(g[k]).value_counts()).values; wk=np.minimum(1,25/n); res['n_unique']=int(k.sum())
mk=lambda:make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=20000),LogisticRegression(C=10,class_weight='balanced',max_iter=2000))
X,Y,G,V=T[k],y[k],g[k],v[k]
for name,gr in(('random',None),('device',G),('vendor',V)):
    o=[]
    for s in range(5):
        sp=StratifiedKFold(5,shuffle=True,random_state=s).split(X,Y) if gr is None else StratifiedGroupKFold(5,shuffle=True,random_state=s).split(X,Y,gr); p=np.zeros(len(Y),int)
        for a,b in sp: c=mk(); c.fit(X[a],Y[a]); p[b]=c.predict(X[b])
        o.append((f1(Y,p,np.ones(len(Y))),f1(Y,p,wk)))
    res['unique_'+name]={'all':round(np.mean([q[0] for q in o]),3),'cap':round(np.mean([q[1] for q in o]),3)}
d=P.groupby('submission').wrong_result_code.agg(['mean','size']); res['devices_one_sided']=int(((d['mean']==0)|(d['mean']==1)).sum()); m=d['size']>=10; res['ge10']={'n':int(m.sum()),'over90_or_under10':int(((d['mean'][m]>=.9)|(d['mean'][m]<=.1)).sum())}
json.dump(res,open('out/codes_extra.json','w'),indent=1); print(res)
