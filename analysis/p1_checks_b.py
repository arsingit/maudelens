"""Second-round checks, part 2: fixed test sets, near-duplicates, identity left after masking, target variants, temporal split with both weightings."""
import re,json,numpy as np,pandas as pd
exec(open('p1_setup.py',encoding='utf8').read()); res={}
# A. fixed test set, equal training size: with and without reports of the same manufacturer / device
z=[]
for k in range(5):
    pF,pS,pD=[np.zeros(len(y),int) for _ in range(3)]; rng=np.random.RandomState(k)
    for a,b in folds('vendor',k):
        h=list(StratifiedKFold(2,shuffle=True,random_state=k).split(b,y[b]))
        for i,j in h:
            te=b[j]; same=b[i]                      # same = the other half of the held-out companies' reports
            c=mk(); far=rng.permutation(a)[:len(a)-0]; n=len(a)
            keep=rng.permutation(a)[:max(n-len(same),1)]          # replace part of the far training data
            c.fit(T[a],y[a]); pF[te]=c.predict(T[te])
            tr=np.r_[keep,same]; c=mk(); c.fit(T[tr],y[tr]); pS[te]=c.predict(T[te])
    z.append([f1(y,pF,wt),f1(y,pS,wt),f1(y,pF,one),f1(y,pS,one)]); 
    if k==0: res['fixed_ci']=boot(lambda q:f1(y,pS,wt*q)-f1(y,pF,wt*q),v)
res['fixed_test']={n:round(float(x),3) for n,x in zip(('other_makers_cap','with_same_makers_cap','other_makers_all','with_same_makers_all'),np.mean(z,0))}; print(res,flush=True)
# B. near-duplicate narratives: word 5-gram Jaccard >= 0.7, single link
nt=[' '.join(re.sub(r'\([a-z]\)\(\d+\)|\d+|[^a-z ]',' ',q).split()) for q in T]
from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse.csgraph import connected_components
X=CountVectorizer(ngram_range=(5,5),binary=True,token_pattern=r'\S+').fit_transform(nt).astype(np.float32); s=np.asarray(X.sum(1)).ravel(); I=(X@X.T).tocoo(); J=I.data/(s[I.row]+s[I.col]-I.data); 
from scipy.sparse import coo_matrix
for th in(.7,.5):
    e=J>=th; nc,lab=connected_components(coo_matrix((np.ones(e.sum()),(I.row[e],I.col[e])),shape=I.shape),directed=False)
    k=~pd.Series(lab).duplicated().values; n=pd.Series(g[k]).map(pd.Series(g[k]).value_counts()).values; wk=np.minimum(1,25/n); o={'groups':int(nc),'pos':int(y[k].sum()),'devices':len(set(g[k])),'flag':round(f1(y[k],fa[k],wk),3),'cross_maker_groups':int((pd.Series(v).groupby(lab).nunique()>1).sum())}
    for sp in('random','device','vendor'):
        w=[]
        for sd in range(5):
            p=np.zeros(k.sum(),int)
            for a,b in folds(sp,sd,T[k],y[k],(g if sp=='device' else v)[k]): c=mk(); c.fit(T[k][a],y[k][a]); p[b]=c.predict(T[k][b])
            w.append(f1(y[k],p,wk))
        o[sp]=round(np.mean(w),3)
    # same test reports as random folds, but training reports from the same near-duplicate group removed
    w=[]
    for sd in range(5):
        p=np.zeros(len(y),int)
        for a,b in folds('random',sd): a=a[~np.isin(lab[a],lab[b])]; c=mk(); c.fit(T[a],y[a]); p[b]=c.predict(T[b])
        w.append(f1(y,p,wt))
    o['random_no_template_in_training']=round(np.mean(w),3); res[f'near_dup_{th}']=o; print(o,flush=True)
# C. what is left after masking: predict the manufacturer from the masked text (makers with >=10 reports)
gen=eval(re.search(r'gen=(set\(".*?"\.split\(\)\))',src).group(1)); t=set()
for a in('device','brand_name','manufacturer'):
    for q in r[a].unique(): t|={x for x in re.split(r'[^a-z0-9]+',q.lower()) if len(x)>2 and x not in gen and not x.isdigit()}
rx=re.compile(r'\b('+'|'.join(sorted(map(re.escape,t),key=len,reverse=True))+r')\b'); Xm=np.array([re.sub(r'\b(?=\w*\d)[\w./-]+\b',' num ',rx.sub(' prod ',q)) for q in T])
vc=pd.Series(v).value_counts(); k=np.isin(v,vc.index[vc>=10]); from sklearn.metrics import balanced_accuracy_score as BA
for nm,Z in(('plain',T),('masked',Xm)):
    p=np.empty(k.sum(),object); 
    for a,b in StratifiedKFold(5,shuffle=True,random_state=0).split(Z[k],v[k]): c=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=20000),LinearSVC(class_weight='balanced')); c.fit(Z[k][a],v[k][a]); p[b]=c.predict(Z[k][b])
    res['maker_from_'+nm]={'makers':int((vc>=10).sum()),'reports':int(k.sum()),'acc':round(float((p==v[k]).mean()),3),'balanced_acc':round(BA(v[k],p),3),'majority':round(float(vc.max()/k.sum()),3)}
# residual names in 200 random masked narratives: any capitalised brand/company word (3+ letters) not masked
full=[re.split(r'[^a-z0-9]+',(a+' '+b+' '+c).lower()) for a,b,c in zip(r.device,r.brand_name,r.manufacturer)]
left=[any(x in set(m.split()) for x in f if len(x)>2 and x not in gen and not x.isdigit()) for f,m in zip(full,[re.sub(r'[^a-z0-9 ]',' ',q) for q in Xm])]; res['masked_reports_with_own_name_word_left']=int(sum(left)); print({a:b for a,b in res.items() if 'maker' in a or 'masked' in a},flush=True)
# D. target variants
C=r.product_problems.str.split('; '); W15=eval(re.search(r'WRONG=(\[.*?\])\n',src).group(1))
var={'readings only (high, low, incorrect result)':[c for c in W15 if 'Reading' in c or 'Result' in c and 'Missing' not in c],'without the largest code':[c for c in W15 if not c.startswith('Incorrect, Inad')],'without missing or unavailable results':[c for c in W15 if c not in('Missing Test Results','Unable to Obtain Readings')]}
for nm,L in var.items():
    yy=C.map(lambda c:int(any(x in set(L) for x in c))).values; o={'codes':len(L),'pos':int(yy.sum()),'flag':round(f1(yy,fa,wt),3)}
    for sp in('random','device','vendor'):
        w=[]
        for sd in range(5):
            p=np.zeros(len(yy),int)
            for a,b in folds(sp,sd,T,yy): c=mk(); c.fit(T[a],yy[a]); p[b]=c.predict(T[b])
            w.append(f1(yy,p,wt))
        o[sp]=round(np.mean(w),3)
    res['target: '+nm]=o; print(nm,o,flush=True)
# E. temporal
tr=(r.year<=2024).values; te=~tr; sd=np.isin(g,g[tr]); sv=np.isin(v,v[tr]); c=mk(); c.fit(T[tr],y[tr]); s=c.predict_proba(T)[:,1]; p=(s>.5).astype(int); ndt=pd.Series(g[te]).value_counts(); wte=np.minimum(1,25/pd.Series(g).map(ndt).fillna(1).values)
for nm,k in(('all',te),('known',te&sd),('new device known maker',te&~sd&sv),('new maker',te&~sv)):
    res['time: '+nm]=dict(n=int(k.sum()),pos=int(y[k].sum()),devices=len(set(g[k])),makers=len(set(v[k])),pos_makers=len(set(v[k&(y==1)])),top_pos_maker=pd.Series(v[k&(y==1)]).value_counts().head(3).to_dict(),f1_all=round(f1(y[k],p[k],one[k]),3),f1_cap=round(f1(y[k],p[k],wt[k]),3),f1_cap_test=round(f1(y[k],p[k],wte[k]),3),flag_all=round(f1(y[k],fa[k],one[k]),3),flag_cap=round(f1(y[k],fa[k],wt[k]),3),auc=round(AUC(y[k],s[k]),3)); print(nm,res['time: '+nm])
json.dump(res,open('out/p1x_b.json','w'),indent=1,default=str)
