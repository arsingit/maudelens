"""Third-round checks: which exposure helps (label-matched swaps, repeated draws), matched false alarms, matched budget, refits."""
import json,numpy as np,time
exec(open('p1_setup.py',encoding='utf8').read()); res={}
from scipy.stats import rankdata
md=lambda z:[round(float(np.mean(z)),3),round(float(np.min(z)),3),round(float(np.max(z)),3)]
def fit(tr,te): c=mk(); c.fit(T[tr],y[tr]); return c.predict(T[te])
def swap(base,add,rng):
    """put add into base, taking out the same number of positives and of negatives"""
    out=[]; short=0
    for l in(0,1):
        b=rng.permutation(base[y[base]==l]); a=rng.permutation(add[y[add]==l]); k=min(len(a),max(len(b)-1,0)); short+=len(a)-k; out+=[b[k:],a[:k]]
    return np.concatenate(out).astype(int),short
# A. manufacturer in or out, label balance fixed, ten draws
z={'out':[],'in':[]}; ze={'out':[],'in':[]}; sh=[]; B0=[]
for s in range(10):
    p={k:np.zeros(len(y),int) for k in z}
    for a,b in folds('vendor',s):
        rng=np.random.RandomState(100+s)
        for i,j in StratifiedKFold(2,shuffle=True,random_state=s).split(b,y[b]):
            te=b[j]; p['out'][te]=fit(a,te); tr,q=swap(a,b[i],rng); sh.append(q); assert len(tr)==len(a) and y[tr].sum()==y[a].sum(); p['in'][te]=fit(tr,te); B0.append(y[a].mean())
    for k in z: z[k].append(f1(y,p[k],wt)); ze[k].append(f1(y,p[k],one))
    if s==0: res['A_ci_draw0']=boot(lambda q:f1(y,p['in'],wt*q)-f1(y,p['out'],wt*q),v)
res['A_capped']={k:md(z[k]) for k in z}; res['A_uncapped']={k:md(ze[k]) for k in ze}; res['A_diff']=md(np.array(z['in'])-np.array(z['out'])); res['A_not_swapped']=[int(sum(sh)),int(max(sh))]; res['A_pos_share']=md(B0); print(res,flush=True)
# B. which exposure: other products of the maker, or other reports of the same product
arms=('neither','other products','same product','both'); mp={u for u in set(v) if len(set(g[v==u]))>1}; el=np.isin(v,list(mp)); Z={k:[] for k in arms}; Zall={k:[] for k in arms}; sh=[]; addn=[]
for s in range(10):
    p={k:np.zeros(len(y),int) for k in arms}; ok=np.zeros(len(y),bool)
    for a,b in folds('device',s):
        rng=np.random.RandomState(200+s); mkrs=set(v[b]); inm=np.isin(v[a],list(mkrs)); far=a[~inm]; oth=a[inm]
        for i,j in StratifiedKFold(2,shuffle=True,random_state=s).split(b,y[b]):
            te=b[j]; same=b[i]; ok[te]=np.isin(v[te],list(set(v[oth])))
            for k,add in zip(arms,(np.array([],int),oth,same,np.r_[oth,same])):
                tr,q=swap(far,add,rng) if len(add) else (far,0); sh.append(q/max(len(add),1)); p[k][te]=fit(tr,te)
            addn.append((len(far),len(oth),len(same)))
    for k in arms: Z[k].append(f1(y[ok],p[k][ok],wt[ok])); Zall[k].append(f1(y,p[k],wt))
    if s==0:
        for n,(k1,k0) in {'other-neither':('other products','neither'),'same-neither':('same product','neither'),'same-other':('same product','other products')}.items(): res['B_ci '+n]=boot(lambda q:f1(y[ok],p[k1][ok],(wt*1)[ok]*q)-f1(y[ok],p[k0][ok],wt[ok]*q),v[ok])
        res['B_eligible']=dict(reports=int(ok.sum()),pos=int(y[ok].sum()),makers=len(set(v[ok])),pos_makers=len(set(v[ok&(y==1)])),flag=round(f1(y[ok],fa[ok],wt[ok]),3))
    print(s,{k:round(Z[k][-1],3) for k in arms},flush=True)
res['B_multi_product_makers']={k:md(Z[k]) for k in arms}; res['B_all']={k:md(Zall[k]) for k in arms}; res['B_share_not_swapped_max']=round(max(sh),3); res['B_sizes_mean']=[int(x) for x in np.mean(addn,0)]
json.dump(res,open('out/x_a.json','w'),indent=1)
for k,q in res.items(): print(k,json.dumps(q))
