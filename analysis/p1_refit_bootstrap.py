"""Bootstrap of whole manufacturers WITH refitting: resample companies, redo the manufacturer-disjoint cross-validation, score."""
import sys,json,numpy as np
exec(open('p1_setup.py',encoding='utf8').read())
seed=int(sys.argv[1]); n=int(sys.argv[2]); rng=np.random.RandomState(1000+seed); U=np.array(sorted(set(v))); ix={u:np.where(v==u)[0] for u in U}; out=[]
for b in range(n):
    d=rng.choice(U,len(U)); m=dict(zip(*np.unique(d,return_counts=True))); I=np.where(np.isin(v,list(m)))[0]; M=np.array([m[u] for u in v[I]],float); G=v[I]; Y=y[I]; W=wt[I]*M; X=T[I]
    if Y.sum()==0: continue
    p=np.zeros(len(I),int)
    try:
        for a,t in StratifiedGroupKFold(5,shuffle=True,random_state=b).split(X,Y,G):
            if Y[a].min()==Y[a].max(): p[t]=Y[a][0]; continue
            c=mk(); c.fit(X[a],Y[a],logisticregression__sample_weight=M[a]); p[t]=c.predict(X[t])
    except ValueError: continue
    out.append((f1(Y,p,W),f1(Y,np.ones(len(I),int),W)))
    if b%20==0: print(b,flush=True)
json.dump(out,open(f'out/refit2_{seed}.json','w'))
