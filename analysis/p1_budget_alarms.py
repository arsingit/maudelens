import json,numpy as np,pandas as pd
exec(open('p1_setup.py',encoding='utf8').read()); res={}
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata
L=dict(zip(('random','device','vendor'),np.load('out/lr_scores.npy'))); M=np.load('out/roberta_mean.npy')
F=[]
for k in range(5):
    p=np.zeros(len(y))
    for a,b in folds('vendor',k): c=make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',max_iter=3000)); c.fit(M[a],y[a]); p[b]=c.predict_proba(M[b])[:,1]
    F.append(p)
F=np.array(F); np.save('out/frozen_scores_vendor.npy',F)
def rk(P,sp): # rank within the test fold
    o=np.zeros_like(P)
    for k in range(5):
        for a,b in folds(sp,k): o[k,b]=rankdata(P[k,b])/len(b)
    return o
def bud(sc,w,share): o=np.argsort(-sc,kind='stable'); k=o[np.cumsum(w[o])<=share*w.sum()]; return (w[k]*y[k]).sum()/(w*y).sum()
sh=(wt*kw).sum()/wt.sum(); kr=(wt*y*kw).sum()/(wt*y).sum(); res['keyword recall']=round(float(kr),3)
for n,P in(('lr',L['vendor']),('roberta',F)):
    Q=rk(P,'vendor'); res[n+' auc pooled, within-fold rank']=[round(np.mean([AUC(y,p,sample_weight=wt) for p in X]),3) for X in(P,Q)]
    res[n+' mean of fold auc']=round(np.mean([AUC(y[b],P[k][b],sample_weight=wt[b]) for k in range(5) for a,b in folds('vendor',k)]),3)
    for lab,X in(('pooled',P),('rank',Q)):
        res[f'{n} recall at keyword budget, {lab}']=round(float(np.mean([bud(p,wt,sh) for p in X])),3)
        def d(q,X=X): w=wt*q+1e-12; s_=(w*kw).sum()/w.sum(); return np.mean([bud(p,w,s_) for p in X])-(w*y*kw).sum()/(w*y).sum()
        res[f'{n} minus keyword recall, {lab}']=boot(d,v,1000)
# company level at matched false alarms: a company is scored by its highest report
C=sorted(set(v)); pos=np.array([y[v==u].any() for u in C]); n=np.array([(v==u).sum() for u in C]); res['companies']=[int(pos.sum()),int((~pos).sum())]
def comp(P): return np.array([[p[v==u].max() for u in C] for p in P])
S={'TF-IDF random':comp(L['random']),'TF-IDF new maker':comp(L['vendor']),'RoBERTa new maker':comp(F),'number of reports':np.array([n]*5,float)}
for m,X in S.items():
    o={'auc':round(float(np.mean([AUC(pos,x) for x in X])),3)}
    for fa_ in(2,5,7,10):
        o[fa_]=round(float(np.mean([(x[pos]>np.sort(x[~pos])[::-1][fa_]).sum() for x in X])),1)
    r_=np.random.RandomState(1); z=[]
    for _ in range(2000):
        i=r_.randint(0,len(C),len(C)); 
        if 0<pos[i].sum()<len(C): z.append(np.mean([AUC(pos[i],x[i]) for x in X]))
    o['auc_ci']=[round(float(np.percentile(z,q)),3) for q in(2.5,97.5)]; res['company '+m]=o
k=np.array([kw[v==u].any() for u in C]); res['keyword any flag']=[int(k[pos].sum()),int(k[~pos].sum())]
# refits with 80% of the training manufacturers
z=[]
for s in range(20):
    rng=np.random.RandomState(s); p=np.zeros(len(y),int)
    for a,b in folds('vendor',0): u=np.array(sorted(set(v[a]))); keep=rng.permutation(u)[:int(.8*len(u))]; a2=a[np.isin(v[a],keep)]; c=mk(); c.fit(T[a2],y[a2]); p[b]=c.predict(T[b])
    z.append(f1(y,p,wt))
res['refit_80pct_makers']=[round(float(x),3) for x in(np.mean(z),np.std(z),min(z),max(z))]
# new makers after 2024 without the main one
tr=(r.year<=2024).values; c=mk(); c.fit(T[tr],y[tr]); nm=~tr&~np.isin(v,v[tr]); p=c.predict(T); q=nm&(v!='mazor'); res['time new maker, all / without largest']=[[int(nm.sum()),int(y[nm].sum()),round(f1(y[nm],p[nm],one[nm]),3)],[int(q.sum()),int(y[q].sum()),round(f1(y[q],p[q],one[q]),3)]]; res['time new maker ci']=boot(lambda w:f1(y[nm],p[nm],one[nm]*w),v[nm])
# manufacturer-level summary
D=(L['vendor']>.5).astype(int); rc=[np.mean([D[k][(v==u)&(y==1)].mean() for k in range(5)]) for u in C if y[v==u].any()]; fr=[np.mean([D[k][(v==u)].mean() for k in range(5)]) for u in C if not y[v==u].any()]
D2=(L['random']>.5).astype(int); rc2=[np.mean([D2[k][(v==u)&(y==1)].mean() for k in range(5)]) for u in C if y[v==u].any()]; res['mean over companies: recall new maker, recall random, flagged share without positives']=[round(float(np.mean(x)),3) for x in(rc,rc2,fr)]
json.dump(res,open('out/y.json','w'),indent=1)
for k_,x in res.items(): print(k_,json.dumps(x))
