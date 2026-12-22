"""Paper 2: paired comparison of the matched cohort (run after p2_nonai_cohort.py)."""
import pandas as pd,numpy as np,json
M=pd.read_csv('out/nonai_matched.csv'); dev=pd.read_csv('data/devices.csv'); rep=pd.read_csv('data/reports.csv',dtype=str)
DD=pd.Timestamp('2026-12-09'); rep['dt']=pd.to_datetime(rep.date_received)
d=dev.set_index('submission'); M['adec']=pd.to_datetime(M.ai.map(d.decision_date)); M['dec']=pd.to_datetime(M.date)
M['a_any']=M.ai.isin(set(rep.submission)).astype(int); M['n_any']=(M.n_reports>0).astype(int)
mm=rep.merge(M[['ai','adec']],left_on='submission',right_on='ai'); mm['lag']=(mm.dt-mm.adec).dt.days; M['alag']=M.ai.map(mm[mm.lag>=0].groupby('ai').lag.min())
M['a12']=(M.alag<=365).astype(int); M['n12']=((M.lag>=0)&(M.lag<=365)).astype(int)
def paired(a,n,grp):
    rng=np.random.RandomState(0); u,ix=np.unique(grp,return_inverse=True); x=(a-n).values; z=[]
    for _ in range(2000):
        w=np.bincount(rng.randint(0,len(u),len(u)),minlength=len(u))[ix]; z.append((w*x).sum()/w.sum()*100)
    return dict(n=len(a),ai=int(a.sum()),non=int(n.sum()),both=int(((a==1)&(n==1)).sum()),ai_only=int(((a==1)&(n==0)).sum()),non_only=int(((a==0)&(n==1)).sum()),diff_pp=round(float((a-n).mean()*100),1),ci=[round(float(np.percentile(z,2.5)),1),round(float(np.percentile(z,97.5)),1)])
res={'all_time':paired(M.a_any,M.n_any,M.code)}
e=M[((DD-M.adec).dt.days>=365)&((DD-M.dec).dt.days>=365)]; res['12m_both_complete']=paired(e.a12,e.n12,e.code)
s=M[M.year==M.ai_year]; res['same_year_only']=paired(s.a_any,s.n_any,s.code)
print(res); json.dump(res,open('out/nonai_paired.json','w'),indent=1)
