"""Fixed test by product (as in p1_fixed_test.py, second part), scored on test reports whose FDA product code also occurs in training from another manufacturer."""
import json,numpy as np
exec(open('p1_setup.py',encoding='utf8').read())
md=lambda z:[round(float(np.mean(z)),3),round(float(np.min(z)),3),round(float(np.max(z)),3)]
def fit(tr,te): c=mk(); c.fit(T[tr],y[tr]); return c.predict(T[te])
def swap(base,add,rng):
    out=[]
    for l in(0,1): b=rng.permutation(base[y[base]==l]); a=rng.permutation(add[y[add]==l]); k=min(len(a),max(len(b)-1,0)); out+=[b[k:],a[:k]]
    return np.concatenate(out).astype(int)
arms=('neither','other products','same product'); Z={k:[] for k in arms}; info=[]
for s in range(10):
    p={k:np.zeros(len(y),int) for k in arms}; ok=np.zeros(len(y),bool)
    for a,b in folds('device',s):
        rng=np.random.RandomState(200+s); inm=np.isin(v[a],list(set(v[b]))); far=a[~inm]; oth=a[inm]
        for i,j in StratifiedKFold(2,shuffle=True,random_state=s).split(b,y[b]):
            te=b[j]; same=b[i]; ok[te]=np.isin(v[te],list(set(v[oth])))&np.isin(pc[te],list(set(pc[far])))
            for k,add in zip(arms,(np.array([],int),oth,same)): p[k][te]=fit(swap(far,add,rng) if len(add) else far,te)
    for k in arms: Z[k].append(f1(y[ok],p[k][ok],wt[ok]))
    info.append((int(ok.sum()),int(y[ok].sum()),len(set(v[ok])),len(set(v[ok&(y==1)])))); print(s,{k:round(Z[k][-1],3) for k in arms},info[-1],flush=True)
res={'f1':{k:md(Z[k]) for k in arms},'reports_pos_makers_posmakers':info[0]}; json.dump(res,open('out/swap_pc.json','w'),indent=1); print(res)
