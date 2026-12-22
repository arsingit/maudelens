import json,numpy as np
exec(open('p1_setup.py',encoding='utf8').read())
F=dict(zip(('random','device','vendor'),np.load('out/roberta_frozen_pred.npy').astype(int))); L=np.load('out/lr_scores.npy'); D=dict(zip(F,(L>.5).astype(int))); m=lambda P,q:np.mean([f1(y,p,wt*q) for p in P]); res={}
for s in F: res['frozen '+s]=boot(lambda q:m(F[s],q),v); res['pr '+s]=[round(float(np.mean([pr(y,p,wt)[i] for p in F[s]])),3) for i in(0,1)]
res['frozen random-vendor']=boot(lambda q:m(F['random'],q)-m(F['vendor'],q),v); res['frozen vendor-flag']=boot(lambda q:m(F['vendor'],q)-f1(y,fa,wt*q),v); res['frozen vendor-lr']=boot(lambda q:m(F['vendor'],q)-m(D['vendor'],q),v)
import os
for s in F:
    f=f'out/roberta_ft_{s}.npy'
    if os.path.exists(f): p=(np.load(f)>.5).astype(int); res['tuned '+s]=boot(lambda q:f1(y,p,wt*q),v); res['tuned pr '+s]=pr(y,p,wt); res['tuned '+s+'-flag']=boot(lambda q:f1(y,p,wt*q)-f1(y,fa,wt*q),v)
json.dump(res,open('out/trf_ci.json','w'),indent=1)
for k,x in res.items(): print(k,x)
