"""Paper 1: coverage of the fixed-test swap, and companies found when two false alarms are allowed (a wrong-result report must lie above the threshold)."""
import json,numpy as np
exec(open('p1_setup.py',encoding='utf8').read())
cv=[];cd=[];nm=[]
for s in range(10):
    for a,b in folds('vendor',s):
        for i,j in StratifiedKFold(2,shuffle=True,random_state=s).split(b,y[b]): te=b[j]; sw=b[i]; cv.append(np.isin(v[te],v[sw]).mean()); cd.append(np.isin(g[te],g[sw]).mean()); nm.append(len(sw)/len(a))
res={'test reports with maker in training after swap':round(float(np.mean(cv)),3),'with device in training':round(float(np.mean(cd)),3),'share of training replaced (min, max)':[round(float(min(nm)),3),round(float(max(nm)),3)]}
L=np.load('out/lr_scores.npy'); F=np.load('out/frozen_scores_vendor.npy'); C=sorted(set(v)); pos=np.array([y[v==u].any() for u in C])
for n,P in(('TF-IDF random',L[0]),('TF-IDF new maker',L[2]),('RoBERTa new maker',F)):
    f=[]
    for p in P: x=np.array([p[v==u].max() for u in C]); xp=np.array([p[(v==u)&(y==1)].max() if y[v==u].any() else -1 for u in C]); f.append(int((xp[pos]>np.sort(x[~pos])[::-1][2]).sum()))
    res['found at 2 false alarms, '+n]=round(float(np.mean(f)),1)
json.dump(res,open('out/swap_alarm_details.json','w'),indent=1); print(res)
