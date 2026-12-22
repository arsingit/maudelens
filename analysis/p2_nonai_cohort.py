"""Paper 2: a matched cohort of 510(k) devices that are not on the FDA AI list (same product code, nearest decision year), run through the same MAUDE and CISA linkage."""
import json,time,urllib.request,urllib.error,urllib.parse,sys,re,numpy as np,pandas as pd
from common import vendor_root
def get(url):
    for a in range(4):
        try:
            with urllib.request.urlopen(url,timeout=90) as f: return json.load(f)
        except urllib.error.HTTPError as e:
            if e.code==404: return {'results':[],'meta':{'results':{'total':0}}}
            print('HTTP',e.code,flush=True); time.sleep(15)
        except Exception as e: print('err',e,flush=True); time.sleep(5)
    return None
dev=pd.read_csv('data/devices.csv'); ai=dev[~dev.is_supplement&dev.submission.str.startswith('K')].copy(); AI=set(dev.submission); codes=sorted(set(ai.product_code.dropna())); pool=[]
for i,c in enumerate(codes):
    j=get(f'https://api.fda.gov/device/510k.json?search=product_code:{c}+AND+decision_date:[2010-01-01+TO+2026-09-30]&sort=decision_date:desc&limit=500')
    if j is None: print('failed',c); continue
    for z in j['results']:
        if z['k_number'] not in AI: pool.append(dict(k=z['k_number'],code=c,year=int(z['decision_date'][:4]),date=z['decision_date'],device=z.get('device_name',''),company=z.get('applicant','')))
    if i%20==0: print(i,c,j['meta']['results']['total'],len(pool),flush=True)
    time.sleep(.3)
Pn=pd.DataFrame(pool).drop_duplicates('k'); Pn.to_csv('out/nonai_pool.csv',index=False); print('pool',len(Pn),Pn.code.nunique())
rng=np.random.RandomState(20261223); used=set(); M=[]
for r in ai.sample(frac=1,random_state=1).itertuples():
    c=Pn[(Pn.code==r.product_code)&~Pn.k.isin(used)]
    if not len(c): continue
    d=(c.year-r.decision_year).abs(); c=c[d==d.min()]
    if d.min()>2: continue
    x=c.sample(1,random_state=rng).iloc[0]; used.add(x.k); M.append(dict(ai=r.submission,k=x.k,code=x.code,year=x.year,ai_year=r.decision_year,device=x.device,company=x.company,date=x.date))
M=pd.DataFrame(M); M.to_csv('out/nonai_matched.csv',index=False); print('matched',len(M),'of',len(ai))
cnt={}; first={}
ks=list(M.k)
for i in range(0,len(ks),100):
    q='https://api.fda.gov/device/event.json?search=pma_pmn_number:('+'+'.join(ks[i:i+100])+')&sort=date_received:asc&limit=500'; sk=0
    while True:
        j=get(q+f'&skip={sk}')
        if j is None: print('failed',i,sk); break
        for z in j.get('results',[]):
            k=(z.get('pma_pmn_number') or '').split(' ')[0]; cnt[k]=cnt.get(k,0)+1; first.setdefault(k,z['date_received'])
        t=j['meta']['results']['total']; sk+=500; print(i,t,sk,flush=True)
        if sk>=min(t,25000): break
        time.sleep(.4)
json.dump({'cnt':cnt,'first':first},open('out/nonai_counts.json','w'))
M['n_reports']=M.k.map(cnt).fillna(0).astype(int); A=ai[ai.submission.isin(M.ai)]
res={'ai_510k_devices':len(ai),'matched':len(M),'same_year':int((M.year==M.ai_year).sum()),'codes':int(M.code.nunique()),'nonai_with_report':int((M.n_reports>0).sum()),'nonai_share':round(100*(M.n_reports>0).mean(),1),'ai_with_report_matched':int((A.n_reports>0).sum()),'ai_share_matched':round(100*(A.n_reports>0).mean(),1),'nonai_reports':int(M.n_reports.sum()),'ai_reports_matched':int(A.n_reports.sum()),'nonai_top6_share':round(100*M.n_reports.sort_values(ascending=False).head(6).sum()/max(M.n_reports.sum(),1),1),'ai_top6_share_matched':round(100*A.n_reports.sort_values(ascending=False).head(6).sum()/max(A.n_reports.sum(),1),1)}
DD=pd.Timestamp('2026-12-09'); M['dec']=pd.to_datetime(M.date); M['fr']=pd.to_datetime(M.k.map(first),errors='coerce'); M['lag']=(M.fr-M.dec).dt.days; M['fu']=(DD-M.dec).dt.days
e=M[M.fu>=365]; res['nonai_12m']=[int(((e.lag>=0)&(e.lag<=365)).sum()),len(e)]
rep=pd.read_csv('data/reports.csv',dtype=str); rep['dt']=pd.to_datetime(rep.date_received); A2=A.copy(); A2['dec']=pd.to_datetime(A2.decision_date); mm=rep.merge(A2[['submission','dec']],on='submission'); mm['lag']=(mm.dt-mm.dec).dt.days; A2['lag']=A2.submission.map(mm[mm.lag>=0].groupby('submission').lag.min()); A2['fu']=(DD-A2.dec).dt.days; e2=A2[A2.fu>=365]; res['ai_12m']=[int((e2.lag<=365).sum()),len(e2)]
# CISA: same rules as p2 levels (cisa3.py)
M['vr']=M.company.map(vendor_root); C=pd.read_csv('out/csaf_products.csv').fillna(''); C['vr']=C.vendor.map(vendor_root); sv=(set(dev.vendor_root)&set(C.vr))-{'','oxford'}
def level(vr,d,y):
    d=d.lower()
    if vr=='ge':
        for fam in('vivid','logiq','voluson','venue','versana'):
            if fam in d and not d.startswith('echopac') and not d.startswith('vscan'):
                if fam=='versana' and 'essential' not in d: return 'family'
                return 'in scope' if y<='2024-05-16' else 'family'
        if 'xeleris' in d: return 'in scope' if y<='2020-12-08' else 'family'
        for fam in('signa','revolution','discovery mi','definium'):
            if fam in d: return 'family'
    if vr=='philips' and re.search('epiq|affiniti|sparq',d): return 'family'
    if vr=='infinitt' and 'pacs' in d: return 'family'
    return ''
M['level']=[level(a,b,c) for a,b,c in zip(M.vr,M.device,M.date)]; allv=(set(M.vr)&set(C.vr))-{'','oxford'}
res.update({'nonai_vendor_in_advisories_same_groups':int(M.vr.isin(sv).sum()),'nonai_vendor_in_any_advisory_group':int(M.vr.isin(allv).sum()),'nonai_family':int((M.level!='').sum()),'nonai_in_scope':int((M.level=='in scope').sum())})
L=pd.read_csv('out/cisa_links_judged.csv'); la=L[L.submission.isin(M.ai)]; res.update({'ai_matched_family':int(la.submission.nunique()),'ai_matched_in_scope':int(la[la.level=='in scope'].submission.nunique()),'ai_matched_vendor':int(A.vendor_root.isin(sv).sum())})
M.to_csv('out/nonai_matched.csv',index=False); json.dump(res,open('out/nonai.json','w'),indent=1); print(res)
