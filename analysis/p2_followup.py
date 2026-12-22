"""Paper 2: who has a report, cohort ratio, fixed follow-up windows, cumulative share with a first report."""
import json,numpy as np,pandas as pd
from scipy.stats import fisher_exact
from collections import Counter
dev=pd.read_csv('data/devices.csv',parse_dates=['decision_date']); rep=pd.read_csv('data/reports.csv',dtype=str).fillna('')
q=dev[~dev.is_supplement].copy(); DD=pd.Timestamp('2026-12-09'); res={}
print(dev[dev.is_supplement][['submission','device','vendor_root','vendor_has_advisory']])
rep['dt']=pd.to_datetime(rep.date_received); r=rep.merge(q[['submission','decision_date','decision_year','device']],on='submission')
r['lag']=(r.dt-r.decision_date).dt.days
res['reports_received_before_decision']={'reports':int((r.lag<0).sum()),'devices':int(r[r.lag<0].submission.nunique()),'min':int(r.lag.min())}
raw=json.load(open('data/maude_ai_reports_part01.json'))['results']; ev={z['mdr_report_key']:z.get('date_of_event','') for z in raw}
r['ev']=pd.to_datetime(r.mdr_report_key.map(ev),errors='coerce',format='%Y%m%d'); r['evlag']=(r.ev-r.decision_date).dt.days
res['events_dated_before_decision']={'dated':int(r.ev.notna().sum()),'reports':int((r.evlag<0).sum()),'devices':int(r[r.evlag<0].submission.nunique()),'devices_only_pre':0}
print(r[r.lag<0].groupby('device').size())
res['sub_versions']=dict(Counter(len([t for t in z.get('type_of_report',[]) if t=='Followup'])>0 for z in raw))
q['any']=q.n_reports>0
A=q[q.decision_year<2022]; B=q[q.decision_year>=2024]
def rr(a,n,b,m):
    e=(a/n)/(b/m); s=np.sqrt(1/a-1/n+1/b-1/m); return [round(e,2),round(e*np.exp(-1.96*s),2),round(e*np.exp(1.96*s),2)]
res['H4_rr']=rr(A['any'].sum(),len(A),B['any'].sum(),len(B))
# cluster by company bootstrap
rng=np.random.RandomState(3)
def bootrr(X,Y,col,B_=4000):
    Z=pd.concat([X.assign(c=1),Y.assign(c=0)]); gp=Z.groupby(['vendor_root','c'])[col].agg(['sum','size']).unstack(fill_value=0); a=gp['sum'].values;n=gp['size'].values
    v=[]
    for _ in range(B_):
        w=np.bincount(rng.randint(0,len(a),len(a)),minlength=len(a)); s=w@a; t=w@n
        if s[0]>0: v.append((s[1]/t[1])/(s[0]/t[0]))
    return [round(float(np.percentile(v,2.5)),2),round(float(np.percentile(v,97.5)),2)]
res['H4_rr_company_boot']=bootrr(A,B,'any')
first=r[r.lag>=0].groupby('submission').lag.min(); q['lag']=q.submission.map(first); q['fu']=(DD-q.decision_date).dt.days
coh={'before_2022':q.decision_year<2022,'2022_2023':q.decision_year.isin([2022,2023]),'2024_2026':q.decision_year>=2024,'2019_2021':q.decision_year.between(2019,2021)}
res['window']={}
for d in (365,730):
    o={}
    for c,m in coh.items():
        s=q[m&(q.fu>=d)]; e=int((s.lag<=d).sum()); o[c]=[e,len(s),round(100*e/max(len(s),1),1)]
    a,b=o['before_2022'],o['2024_2026']; o['rr_old_vs_new']=rr(a[0],a[1],b[0],b[1]); 
    z=q[q.fu>=d].assign(w=lambda t:(t.lag<=d).astype(int)); o['rr_company_boot']=bootrr(z[z.decision_year<2022],z[z.decision_year>=2024],'w'); a2=o['2019_2021']; o['rr_2019_21_vs_new']=rr(a2[0],a2[1],b[0],b[1])
    res['window'][d]=o
def km(s,ts):
    t=np.where(s.lag.notna(),s.lag,s.fu); e=s.lag.notna().values; S=1; out={}; 
    for u in sorted(set(t[e])):
        S*=1-((t==u)&e).sum()/(t>=u).sum()
        out[u]=S
    return [round(100*(1-min([v for k,v in out.items() if k<=x] or [1])),1) for x in ts]
res['km_365_730_1095_1460']={c:km(q[m],[365,730,1095,1460]) for c,m in coh.items()}
# MAUDE coverage for pre-2010 decisions etc
res['calendar_first_reports']=r.groupby('submission').dt.min().dt.year.value_counts().sort_index().to_dict()
# end of shared part
json.dump(res,open('out/p2a.json','w'),indent=1,default=str)
for k,v in res.items(): print(k,json.dumps(v,default=str))
