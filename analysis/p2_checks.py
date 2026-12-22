"""Second-round checks for Paper 2."""
import re,json,glob,os,sys,numpy as np,pandas as pd
src=open('p2_followup.py',encoding='utf8').read(); pre=src.split("# end of shared part")[0]; import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(pre)
R={}
# projection of the audit
def wil(k,n,z=1.96): p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-h,c+h
a=116/1705; b=1589/1705
for nm,k in(('any report of name and company',10),('with a report after the decision',6)): lo,hi=wil(k,149); R['projected share, '+nm]=[round(100*(a+b*x),1) for x in(k/149,lo,hi)]
# same eligible devices: crude and fixed window
q['anyr']=q['any'].astype(int); q['rad']=q.specialty.astype(str) if 'specialty' in q else q.panel.astype(str)
print(q.rad.value_counts().head(4).to_dict())
def two(Z,d):
    s=Z[Z.fu>=d]; o=s[s.decision_year<2022]; n=s[s.decision_year>=2024]; s=s.assign(w=(s.lag<=d).astype(int)); o=s[s.decision_year<2022]; n=s[s.decision_year>=2024]
    f=lambda c:[int(o[c].sum()),len(o),int(n[c].sum()),len(n)]+rr(o[c].sum(),len(o),n[c].sum(),len(n))+bootrr(o,n,c)
    return {'crude':f('anyr'),'window':f('w')}
for d in(365,730): R[f'eligible_{d}']=two(q,d)
R['radiology_365']=two(q[q.rad.str.startswith('Radiology')],365); R['other_365']=two(q[~q.rad.str.startswith('Radiology')],365)
R['radiology_crude_all']=[int(x) for x in (q[(q.decision_year<2022)&q.rad.str.startswith('Radiology')]['any'].sum(),)]
# numbers at risk
R['at_risk']={c:[int((np.where(q[m].lag.notna(),q[m].lag,q[m].fu)>=t).sum()) for t in(0,365,730,1095,1460)] for c,m in coh.items()}
R['reports_by_year_2024on']=rep[rep.date_received.str[:4].astype(int)>=2024].date_received.str[:4].value_counts().to_dict()
# stated scope by original date of the advisory
L=pd.read_csv('out/cisa_links_judged.csv'); S=L[L.level=='in scope'].copy(); first={'ICSMA-20-049-02':'2020-02-18','ICSMA-20-343-01':'2020-12-08'}
S['orig']=S.advisory.map(first); k=S[S.decision_date.str[:10]<=S.orig]; R['scope_last_revision']=S.submission.nunique(); R['scope_original_release']=[k.submission.nunique(),k.device.str[:40].tolist()]
fam=L[~((L.advisory=='ICSMA-20-343-01')&(L.level=='family'))]; R['family_no_siblings']=[fam.submission.nunique(),int(fam.drop_duplicates('submission').n_reports.sum())]
# general industrial series: same screen, vendors shared with the FDA list
from common import vendor_root
rows=[]
def walk(br,ven=None):
    for x in br or []:
        v2=x['name'] if x.get('category')=='vendor' else ven
        if x.get('category')=='product_name': rows.append((i,ti,v2,x['name']))
        walk(x.get('branches'),v2)
nf=0
for f in glob.glob('csaf/csaf_files/OT/**/icsa-*.json',recursive=True):
    try: j=json.load(open(f,encoding='utf8'))
    except Exception as e: print('bad',f,e); continue
    nf+=1; i=j['document']['tracking']['id']; ti=j['document']['title']; walk(j.get('product_tree',{}).get('branches'))
G=pd.DataFrame(rows,columns=['id','title','vendor','product']).drop_duplicates(); G['vr']=G.vendor.fillna('').map(vendor_root); G.to_csv('out/general_series_products.csv',index=False)
sv=set(q.vendor_root)&set(G.vr)-{'','oxford'}; print(nf,'general advisories; vendor groups shared',sorted(sv))
MED=r'health|medic|imaging|pacs|dicom|syngo|patient|hospital|clinic|radiolog|ultrasound|tomograph|x-ray|mri\b|teamplay|picture archiv|diagnos'
h=G[(G['product'].str.contains(MED,case=False)|G.title.str.contains(MED,case=False))]; print(len(h),h.id.nunique()); print(h[h.vr.isin(set(q.vendor_root))].drop_duplicates(['id','product'])[['id','vendor','product']].to_string()[:7000])
json.dump(R,open('out/p2x.json','w'),indent=1,default=str)
for a_,b_ in R.items(): print(a_,json.dumps(b_,default=str))
