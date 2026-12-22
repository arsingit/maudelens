"""Label-free study: predict from the narrative whether the filed problem codes say that the device gave a wrong result. No hand or AI label is used."""
import re,json,numpy as np,pandas as pd,warnings,spacy; warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
WRONG=["Incorrect, Inadequate or Imprecise Result or Readings","High Readings","Low Readings","False Negative Result","False Positive Result","Incorrect Or Inadequate Test Results","High Test Results","Low Test Results","Incorrect Measurement","Missing Test Results","Unable to Obtain Readings","Inaccurate Information","Application Program Problem: Parameter Calculation Error","Application Program Problem: Dose Calculation Error","False Reading From Device Non-Compliance"]
SOFT=r"Software|Algorithm|Application Program|Program"
KW=r"algorithm|artificial intelligence|\bai\b|machine learning|deep learning|misclassif|misidentif|mis-identif|false[- ](?:negative|positive)|fail(?:ed|ure)? to (?:detect|identify|recogni[sz]e)|not (?:detected|identified|recogni[sz]ed) by the (?:software|device|system)|incorrect(?:ly)? (?:identif|classif|segment|contour|calculat)|auto(?:matic|mated)?[- ]?(?:segment|contour|measure|detect)"
r=pd.read_csv('data/reports.csv',dtype=str).fillna(''); dev=pd.read_csv('data/devices.csv',dtype=str)
r=r.merge(dev[['submission','device','vendor_root']],on='submission',how='left'); N0=len(r)
r=r[(r.text.str.len()>=20)&(r.product_problems!='')].reset_index(drop=True); r['v']=np.where(r.vendor_root.fillna('')=='',r.submission,r.vendor_root); r['year']=r.year.astype(int)
codes=r.product_problems.str.split('; '); W=set(WRONG); y=codes.map(lambda c:int(any(x in W for x in c))).values; ysw=r.product_problems.str.contains(SOFT).astype(int).values
T=(r.event_text+' '+r.mfr_text).str.lower().values; g=r.submission.values; v=r.v.values; nd=r.groupby('submission').submission.transform('size').values; wt=np.minimum(1,25/nd); one=np.ones(len(r)); kw=r.text.str.lower().str.contains(KW).astype(int).values
res={'n_all':N0,'n':len(r),'pos':int(y.sum()),'pos_devices':int(pd.Series(g[y==1]).nunique()),'devices':int(len(set(g))),'vendors':int(len(set(v))),'soft':int(ysw.sum()),'prevalence':round(y.mean(),3),'prevalence_capped':round((wt*y).sum()/wt.sum(),3),'eff_n_capped':round(wt.sum(),0),'mixed_devices':int((pd.Series(y).groupby(g).nunique()==2).sum())}
nlp=spacy.load('en_core_web_md'); tok=lambda t:re.findall(r"[a-z']+",t)
E=np.array([(lambda a:np.mean(a,0) if len(a) else np.zeros(300))([nlp.vocab.get_vector(w) for w in tok(t) if nlp.vocab.has_vector(w) and not nlp.vocab[w].is_stop]) for t in T])
tf=lambda:TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=20000)
M={'lr':(T,lambda:make_pipeline(tf(),LogisticRegression(C=10,class_weight='balanced',max_iter=2000))),'svm':(T,lambda:make_pipeline(tf(),LinearSVC(C=1,class_weight='balanced'))),'cnb':(T,lambda:make_pipeline(tf(),ComplementNB(alpha=.5))),'vec':(E,lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=3000)))}
def P(y,p,w):
    a=(w*(y&p)).sum();b=(w*((1-y)&p)).sum();c=(w*(y&(1-p))).sum(); return dict(p=round(float(a/max(a+b,1e-9)),3),r=round(float(a/max(a+c,1e-9)),3),f1=round(float(2*a/max(2*a+b+c,1e-9)),3))
def S(o,y,w): z=[P(y,p,w) for p in o]; return {k:round(float(np.mean([q[k] for q in z])),3) for k in('p','r','f1')}|{'sd':round(float(np.std([q['f1'] for q in z])),3)}
F=[]
def oof(m,yy,split,X=None,save=False):
    X0,mk=M[m]; X=X0 if X is None else X; o=[]
    for s in range(5):
        if split=='random': sp=StratifiedKFold(5,shuffle=True,random_state=s).split(X,yy)
        else: sp=StratifiedGroupKFold(5,shuffle=True,random_state=s).split(X,yy,g if split=='device' else v)
        p=np.zeros(len(yy),int)
        for f,(a,b) in enumerate(sp):
            c=mk(); c.fit(X[a],yy[a]); p[b]=c.predict(X[b])
            if save: F.extend((split,s,f,k) for k in r.mdr_report_key.values[b])
        o.append(p)
    return np.array(o)
def boot(yy,A,B,w,grp,n=2000):
    rng=np.random.RandomState(4); u,ix=np.unique(grp,return_inverse=True)
    def cnt(ps): return np.array([[np.bincount(ix,w*(yy&p),len(u)),np.bincount(ix,w*((1-yy)&p),len(u)),np.bincount(ix,w*(yy&(1-p)),len(u))] for p in ps])
    a=cnt(A);b=None if B is None else cnt(B)
    def f(c,q): s=c@q; return (2*s[:,0]/np.maximum(2*s[:,0]+s[:,1]+s[:,2],1e-9)).mean()
    d=lambda q:f(a,q)-(0 if b is None else f(b,q)); z=[d(np.bincount(rng.randint(0,len(u),len(u)),minlength=len(u))) for _ in range(n)]
    return [round(float(d(np.ones(len(u)))),3),round(float(np.percentile(z,2.5)),3),round(float(np.percentile(z,97.5)),3)]
O={}
for m in M:
    for s in('random','device','vendor'):
        O[m,s]=oof(m,y,s,save=(m=='lr')); res[f'{m}|{s}']={'all':S(O[m,s],y,one),'cap':S(O[m,s],y,wt)}
res['kw']={'all':P(y,kw,one),'cap':P(y,kw,wt)}; fa=np.ones(len(y),int); res['flag_all']={'all':P(y,fa,one),'cap':P(y,fa,wt)}
for m in('lr','vec'):
    res[f'ci_{m}']={s:boot(y,O[m,s],None,wt,v) for s in('random','device','vendor')}
    res[f'gap_{m}']={'random-device':boot(y,O[m,'random'],O[m,'device'],wt,g),'random-vendor':boot(y,O[m,'random'],O[m,'vendor'],wt,v),'device-vendor':boot(y,O[m,'device'],O[m,'vendor'],wt,v),'random-vendor_all':boot(y,O[m,'random'],O[m,'vendor'],one,v)}
res['vec-lr_vendor']=boot(y,O['vec','vendor'],O['lr','vendor'],wt,v); res['lr_vendor-flagall']=boot(y,O['lr','vendor'],np.array([fa]),wt,v); res['vec_vendor-flagall']=boot(y,O['vec','vendor'],np.array([fa]),wt,v)
# software-code target
for s in('random','device','vendor'): o=oof('lr',ysw,s); res[f'soft_lr|{s}']={'all':S(o,ysw,one),'cap':S(o,ysw,wt)}
# masking and duplicates
gen=set("system systems software analysis ultrasound image imaging medical device monitor monitoring blood glucose cardiac series robotic navigation platform application and for with the cranial surgical patch wearable insertable diagnostic automated external sensor pro plus next max index prediction version cellular radiography detection smart coulter health healthcare care heart right left brain lung one all view digital rapid alignment spine trauma images table not applicable unknown".split())
t=set()
for a in('device','brand_name','manufacturer'):
    for s in r[a].unique(): t|={q for q in re.split(r'[^a-z0-9]+',s.lower()) if len(q)>2 and q not in gen and not q.isdigit()}
rx=re.compile(r'\b('+'|'.join(sorted(map(re.escape,t),key=len,reverse=True))+r')\b'); X2=np.array([re.sub(r'\b(?=\w*\d)[\w./-]+\b',' num ',rx.sub(' prod ',q)) for q in T]); res['masked_tokens']=len(t)
for s in('random','device','vendor'): o=oof('lr',y,s,X2); res[f'mask_lr|{s}']={'all':S(o,y,one),'cap':S(o,y,wt)}
nt=pd.Series([' '.join(re.sub(r'\([a-z]\)\(\d+\)|\d+|[^a-z ]',' ',q).split()) for q in T]); dup=nt.duplicated(); res['exact_repeats']=int(dup.sum())
# temporal split
tr=(r.year<=2024).values; te=~tr; tm={'train':int(tr.sum()),'test':int(te.sum())}
sd=np.isin(g,g[tr]); sv=np.isin(v,v[tr])
for m in('lr','vec'):
    X,mk=M[m]; c=mk(); c.fit(X[tr],y[tr]); p=c.predict(X[te])
    for n,k in(('all',te),('seen device',te&sd),('new device, seen manufacturer',te&~sd&sv),('new manufacturer',te&~sv)):
        i=k[te]; tm[f'{m}|{n}']=dict(n=int(k.sum()),pos=int(y[k].sum()),devices=len(set(g[k])),**P(y[k],p[i],one[k]),cap=P(y[k],p[i],wt[k])['f1'],flag_all=P(y[k],np.ones(k.sum(),int),one[k])['f1'])
res['temporal']=tm
# per manufacturer
q=[]
for u in pd.Series(v).value_counts().index[:12]:
    i=v==u; q.append(dict(v=u,n=int(i.sum()),pos=int(y[i].sum()),devices=len(set(g[i])),rand=S(O['lr','random'][:,i],y[i],one[i]),vend=S(O['lr','vendor'][:,i],y[i],one[i]),vec=S(O['vec','vendor'][:,i],y[i],one[i])))
res['per_vendor']=q
json.dump(res,open('out/codes_results.json','w'),indent=1); pd.DataFrame(F,columns=['split','seed','fold','mdr_report_key']).to_csv('out/codes_folds.csv',index=False)
r[['mdr_report_key','submission','v','year']].assign(wrong_result_code=y,software_code=ysw,keyword=kw,weight_capped=wt.round(4),**{f'{m}_{s}':O[m,s].mean(0) for m,s in O}).to_csv('out/codes_predictions.csv',index=False)
for k,x in res.items(): print(k,json.dumps(x))
