"""Paper 1: fold make-up, ranking and review budget, weighting, mixed devices, lookup coverage, product categories."""
exec(open('p1_setup.py',encoding='utf8').read())
res={}
# fold make-up
fd={}
for s in('random','device','vendor'):
    z=[(len(b),int(y[b].sum()),len(set(g[b])),len(set(v[b])),len(set(g[b][y[b]==1])),len(set(v[b][y[b]==1]))) for k in range(5) for a,b in folds(s,k)]
    fd[s]={n:[int(min(c)),int(max(c))] for n,c in zip(('reports','positive','devices','manufacturers','positive_devices','positive_manufacturers'),zip(*z))}
res['folds']=fd; res['positive_manufacturers']=len(set(v[y==1]))
# scores (probabilities) for ranking
SC={}
for s in('random','device','vendor'):
    o=[]
    for k in range(5):
        p=np.zeros(len(y))
        for a,b in folds(s,k): c=mk(); c.fit(T[a],y[a]); p[b]=c.predict_proba(T[b])[:,1]
        o.append(p)
    SC[s]=np.array(o); print(s,flush=True)
np.save('out/lr_scores.npy',np.array([SC[s] for s in('random','device','vendor')]))
D={s:(SC[s]>.5).astype(int) for s in SC}
res['check_f1_cap']={s:round(np.mean([f1(y,p,wt) for p in D[s]]),3) for s in D}
def budget(sc,w,share):  # recall and precision when the top share of (weighted) reports is read
    o=np.argsort(-sc); c=np.cumsum(w[o]); k=o[c<=share*w.sum()]; return (w[k]*y[k]).sum()/(w*y).sum(),(w[k]*y[k]).sum()/w[k].sum()
rk={}
for s in SC:
    rk[s]={'ap_cap':round(np.mean([AP(y,p,sample_weight=wt) for p in SC[s]]),3),'auc_cap':round(np.mean([AUC(y,p,sample_weight=wt) for p in SC[s]]),3),'ap_all':round(np.mean([AP(y,p) for p in SC[s]]),3),'auc_all':round(np.mean([AUC(y,p) for p in SC[s]]),3)}
    for b in(.1,.2,.3): rk[s][f'top{int(b*100)}']=[round(float(x),3) for x in np.mean([budget(p,wt,b) for p in SC[s]],0)]
    rk[s]['auc_ci']=boot(lambda q:np.mean([AUC(y,p,sample_weight=wt*q+1e-12) for p in SC[s][:1]]),v,1000)
res['ranking']=rk; res['prevalence_cap']=round(float((wt*y).sum()/wt.sum()),3)
res['kw_flags_share_cap']=round(float((wt*kw).sum()/wt.sum()),3); res['kw']=pr(y,kw,wt)
sh=res['kw_flags_share_cap']; res['lr_at_kw_budget']={s:[round(float(x),3) for x in np.mean([budget(p,wt,sh) for p in SC[s]],0)] for s in SC}
# paired differences
for s in('device','vendor'):
    res[f'lr-{s}_minus_kw']=boot(lambda q:np.mean([f1(y,p,wt*q) for p in D[s]])-f1(y,kw,wt*q),v); res[f'lr-{s}_minus_flag']=boot(lambda q:np.mean([f1(y,p,wt*q) for p in D[s]])-f1(y,fa,wt*q),v)
# cap sensitivity, all models from saved seed-mean predictions of LR; flags alongside
res['cap']={str(c):{**{s:round(np.mean([f1(y,p,W(c)) for p in D[s]]),3) for s in D},'flag':round(f1(y,fa,W(c)),3),'kw':round(f1(y,kw,W(c)),3)} for c in(1,5,10,25,50,100,10**6)}
wm=1/pd.Series(v).map(pd.Series(v).value_counts()).values; res['equal_manufacturer']={**{s:round(np.mean([f1(y,p,wm) for p in D[s]]),3) for s in D},'flag':round(f1(y,fa,wm),3)}
# leave one manufacturer out of the scoring
z={u:np.mean([f1(y[v!=u],p[v!=u],wt[v!=u]) for p in D['vendor']]) for u in set(v[y==1])}|{u:np.mean([f1(y[v!=u],p[v!=u],wt[v!=u]) for p in D['vendor']]) for u in set(v)}
q=sorted(z.items(),key=lambda t:t[1]); res['leave_one_out']={'low':[q[0][0],round(q[0][1],3)],'high':[q[-1][0],round(q[-1][1],3)]}
# mixed devices
m=pd.Series(y).groupby(g).transform('nunique').values==2; w2=wt[m]
res['mixed']={'devices':len(set(g[m])),'reports':int(m.sum()),'pos':int(y[m].sum()),**{s:round(np.mean([f1(y[m],p[m],w2) for p in D[s]]),3) for s in D},'flag':round(f1(y[m],fa[m],w2),3),'auc':{s:round(np.mean([AUC(y[m],p[m],sample_weight=w2) for p in SC[s]]),3) for s in SC},'ci_random':boot(lambda q:np.mean([f1(y[m],p[m],w2*q) for p in D['random']]),v[m]),'ci_vendor':boot(lambda q:np.mean([f1(y[m],p[m],w2*q) for p in D['vendor']]),v[m])}
# lookup coverage and same-subset comparison
z=[]
for k in range(5):
    p=np.zeros(len(y),int); cov=np.zeros(len(y),bool)
    for a,b in folds('random',k): M=pd.Series(y[a]).groupby(g[a]).mean(); x=pd.Series(g[b]).map(M); cov[b]=x.notna(); p[b]=(x.fillna(0).values>.5)
    z.append(((~cov).sum(),f1(y[cov],p[cov],wt[cov]),f1(y[cov],D['random'][k][cov],wt[cov]),len(set(g[~cov]))))
res['lookup']={'uncovered_reports':[int(min(q[0] for q in z)),int(max(q[0] for q in z))],'mean_uncovered':round(np.mean([q[0] for q in z]),1),'lookup_f1_covered':round(np.mean([q[1] for q in z]),3),'lr_f1_covered':round(np.mean([q[2] for q in z]),3)}
z=[]
for k in range(5):
    p=np.zeros(len(y),int)
    for a,b in folds('device',k): M=pd.Series(y[a]).groupby(v[a]).mean(); p[b]=(pd.Series(v[b]).map(M).fillna(0).values>.5)
    z.append((f1(y,p,wt),f1(y,p,one)))
res['maker_lookup_on_device_folds']=[round(float(x),3) for x in np.mean(z,0)]
# category matched: is the FDA product code / specialty of the test report present in training from another manufacturer
z={}
for nm,cat in(('product_code',pc),('specialty',spec)):
    has=np.array([len(set(v[(cat==cat[i])&(v!=v[i])]))>0 for i in range(len(y))])
    for lab,k in(('shared',has),('not_shared',~has)): z[f'{nm}_{lab}']=dict(n=int(k.sum()),pos=int(y[k].sum()),pos_devices=len(set(g[k&(y==1)])),makers=len(set(v[k])),lr=round(np.mean([f1(y[k],p[k],wt[k]) for p in D['vendor']]),3),lr_random=round(np.mean([f1(y[k],p[k],wt[k]) for p in D['random']]),3),flag=round(f1(y[k],fa[k],wt[k]),3),auc=round(np.mean([AUC(y[k],p[k],sample_weight=wt[k]) for p in SC['vendor']]),3))
res['category']=z
json.dump(res,open('out/p1x_a.json','w'),indent=1)
for k,x in res.items(): print(k,json.dumps(x))
