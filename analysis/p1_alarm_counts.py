"""Company-level alert: does the monitor flag at least one / the first wrong-result report of a company, and how many pass before."""
import json,numpy as np
exec(open('p1_setup.py',encoding='utf8').read())
L=np.load('out/lr_scores.npy'); D=dict(zip(('random','device','vendor'),(L>.5).astype(int))); D['frozen']=np.load('out/roberta_frozen_pred.npy').astype(int)[2]
D['keyword']=np.array([kw]*5); d=r.date_received.astype(str).values; o=np.argsort(d,kind='stable'); res={}
mk_=sorted(set(v[y==1])); res['companies']=len(mk_); res['n_pos']={u:int(y[v==u].sum()) for u in mk_}
for m,P in D.items():
    hit=[];first=[];w5=[];miss=[]
    for p in P:
        h=f=w=0; ms=[]
        for u in mk_:
            i=[k for k in o if v[k]==u and y[k]==1]; z=p[i]; h+=z.any(); f+=z[0]; w+=z[:5].any(); ms.append(int(np.argmax(z)) if z.any() else len(z))
        hit.append(h);first.append(f);w5.append(w);miss.append(sum(ms))
    neg=[u for u in set(v) if u not in mk_]; fa_=np.mean([sum(p[v==u].any() for u in neg) for p in P])
    res[m]=dict(any=float(np.mean(hit)),first=float(np.mean(first)),within5=float(np.mean(w5)),range_any=[int(min(hit)),int(max(hit))],missed_before_first=float(np.mean(miss)),false_alert_companies=[round(float(fa_),1),len(neg)])
json.dump(res,open('out/alert.json','w'),indent=1)
for k,x in res.items(): print(k,x)
