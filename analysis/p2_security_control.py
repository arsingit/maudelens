import re,json,pandas as pd
from api import *
SEC=r"cyber|hack|malware|ransomware|unauthori[sz]ed access|vulnerabilit|security (patch|breach|incident|update|flaw)|data breach|phishing|\bvirus\b|intrusion|\bcve-|exploit"
rows={}
for code in ("Computer System Security Problem","Unauthorized Access to Computer System"):
    sk=0
    while True:
        j=q(f'product_problems:"{code}"',limit=100,skip=sk); r=j['results']
        for z in r:
            t=' '.join(m.get('text') or '' for m in (z.get('mdr_text') or [])); d=(z.get('device') or [{}])[0]
            rows.setdefault(z['mdr_report_key'],dict(key=z['mdr_report_key'],date=z['date_received'],codes='; '.join(z.get('product_problems') or []),brand=d.get('brand_name'),mfr=d.get('manufacturer_d_name'),pma=z.get('pma_pmn_number'),text=t))
        sk+=100
        if len(r)<100: break
S=pd.DataFrame(rows.values()); S['hit']=S.text.str.lower().str.contains(SEC); S['len']=S.text.str.len(); S.to_csv('out/security_control.csv',index=False)
print(len(S),S.hit.sum(),(S.len>20).sum(),S[S.len>20].hit.mean()); print(S.codes.str.contains('Security').sum())
for c in ('Computer System Security Problem','Unauthorized Access to Computer System'):
    m=S.codes.str.contains(c)&(S.len>20); print(c,m.sum(),round(S[m].hit.mean(),3)); print(S[m].brand.value_counts().head(10))
print(S.date.str[:4].value_counts().sort_index().to_dict())
for lab,sub in (('MISS',S[(S.len>20)&~S.hit]),('HIT',S[S.hit])):
    print('=====',lab,len(sub))
    for _,r in sub.sample(min(14,len(sub)),random_state=1).iterrows(): print('-',r.brand,'|',r.codes[:70],'|',re.sub(r'\s+',' ',r.text)[:330])
fda=set(pd.read_csv('data/devices.csv').submission); print('listed',S[S.pma.fillna('').str.split(' ').str[0].isin(fda)][['key','brand','codes']])
