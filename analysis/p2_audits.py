import re,json,pandas as pd,numpy as np
from api import *
res={}
S=pd.read_csv('out/security_control.csv').fillna(''); S=S[S.text.str.len()>20]; low=S.text.str.lower()
SEC=r"cyber|hack|malware|ransomware|unauthori[sz]ed access|vulnerabilit|security (?:patch|breach|incident|update|flaw)|data breach|phishing|\bvirus\b|intrusion|\bcve-|exploit"
BR=SEC+r"|\bsecurity\b|attacker|penetration test|unauthori[sz]ed|spyware|encrypt|password|tamper|remote(?:ly)? (?:access|controlled)|someone (?:else )?(?:is |was |may be |has been )?(?:controlling|manipulating|accessing)"
def wil(k,n):
    z=1.96;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return [round(100*(c-h),1),round(100*(c+h),1)]
a=low.str.contains(SEC); b=low.str.contains(BR); res['control']={'coded_reports':798,'with_text':len(S),'fixed':int(a.sum()),'fixed_pct':round(100*a.mean(),1),'broad':int(b.sum()),'broad_pct':round(100*b.mean(),1),'by_code':{c:[int(S.codes.str.contains(c).sum()),round(100*a[S.codes.str.contains(c)].mean(),1),round(100*b[S.codes.str.contains(c)].mean(),1)] for c in('Computer System Security Problem','Unauthorized Access')}}
rep=pd.read_csv('data/reports.csv',dtype=str).fillna(''); t=rep.text.str.lower(); h=rep[t.str.contains(BR)]; res['broad_hits_target']=len(h)
for r in h.itertuples():
    m=re.search(BR,r.text.lower()); print(r.mdr_report_key,r.brand_name[:30],'|',m.group(0),'|',re.sub(r'\s+',' ',r.text[max(0,m.start()-130):m.end()+110]))
# audit detail
A=pd.read_csv('out/maude_nonmatch_audit_raw.csv').fillna({'brand_company_hits':0}); print(A[A.brand_hits.isna()][['submission','query']])
det=[]
for r in A[A.brand_company_hits>0].itertuples():
    s=f'device.brand_name:"{r.query.replace(" ","+")}"'; co=[x for x in re.split(r'[^A-Za-z0-9]+',r.company) if len(x)>2][0]; 
    rows=[];sk=0
    while True:
        j=q(s+f'+AND+device.manufacturer_d_name:{co}',limit=100,skip=sk); rows+=j['results']; sk+=100
        if len(j['results'])<100: break
    d=r.decided.replace('-',''); num=[(z.get('pma_pmn_number') or '').split(' ')[0] for z in rows]; aft=[z['date_received']>=d for z in rows]
    x=dict(submission=r.submission,device=r.device[:45],decided=r.decided,reports=len(rows),after=sum(aft),after_blank=sum(1 for n,f in zip(num,aft) if f and not n),after_other=sum(1 for n,f in zip(num,aft) if f and n),numbers=sorted(set(num))[:5]); det.append(x); print(x)
pd.DataFrame(det).to_csv('out/maude_nonmatch_audit_found.csv',index=False)
bad=A[A.brand_hits.isna()]
n=len(A)-len(bad); k=len(det); ka=sum(x['after']>0 for x in det); kb=sum(x['after_blank']>0 for x in det)
res['audit']={'sample':len(A),'usable':n,'found_family':k,'pct':round(100*k/n,1),'ci':wil(k,n),'with_reports_after_decision':ka,'ci_after':wil(ka,n),'after_blank':kb}
json.dump(res,open('out/p2b.json','w'),indent=1); print(json.dumps(res))
print('blank numbers in MAUDE overall',T('_missing_:pma_pmn_number'),q('event_type:Malfunction')['meta']['results']['total'])
