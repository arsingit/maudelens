"""Audit of missed MAUDE links: random sample of 150 listed devices without a submission-number hit, searched by brand name."""
import re,json,pandas as pd,numpy as np
from api import *
dev=pd.read_csv('data/devices.csv',parse_dates=['decision_date']); q_=dev[~dev.is_supplement]; Z=q_[q_.n_reports==0].sample(150,random_state=20261222)
stop=set('system systems software the for and with of device application'.split()); out=[]
for r in Z.itertuples():
    name=re.split(r'[;,/(]',r.device)[0].strip(); name=re.sub(r'\b(v|version|va|vb|vd)?\s*\d+(\.\w+)+\w*\b','',name,flags=re.I).strip(); name=re.sub(r'[^\w\s.\-&+]',' ',name); name=re.sub(r'\s+',' ',name).strip()
    co=[t for t in re.split(r'[^A-Za-z0-9]+',r.company) if len(t)>2 and t.lower() not in ('inc','ltd','llc','corp','the','medical','systems','healthcare','technologies','limited','gmbh','company')][:1]
    s=f'device.brand_name:"{name.replace(" ","+")}"'
    a=q(s,limit=5); n=a.get('meta',{}).get('results',{}).get('total')
    s2=s+(f'+AND+device.manufacturer_d_name:{co[0]}' if co else ''); b=q(s2,limit=20) if n else {'results':[]}; m=b.get('meta',{}).get('results',{}).get('total',0) if n else 0
    ex=[(z['device'][0].get('brand_name'),z['device'][0].get('manufacturer_d_name'),z.get('pma_pmn_number'),z['date_received'],z['device'][0].get('device_report_product_code')) for z in b.get('results',[])]
    out.append(dict(submission=r.submission,device=r.device[:80],company=r.company[:40],decided=str(r.decision_date)[:10],code=r.product_code,query=name,brand_hits=n,brand_company_hits=m,examples=json.dumps(sorted(set(map(tuple,ex)))[:8])))
O=pd.DataFrame(out); O.to_csv('out/maude_nonmatch_audit_raw.csv',index=False); print(O.brand_hits.isna().sum(),(O.brand_hits>0).sum(),(O.brand_company_hits>0).sum())
for r in O[O.brand_hits>0].itertuples(): print(r.submission,r.device[:45],'|',r.company[:22],'|',r.decided,r.code,'| q=',r.query,'|',r.brand_hits,r.brand_company_hits,'|',r.examples[:420])
