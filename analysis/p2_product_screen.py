import sys,re,json,pandas as pd
from common import vendor_root
C=pd.read_csv('out/csaf_products.csv').fillna(''); dev=pd.read_csv('data/devices.csv'); q=dev[~dev.is_supplement].copy()
C['vr']=C.vendor.map(vendor_root); 
GEN=set("""system systems software application applications version versions update suite platform solution solutions series analysis medical device devices imaging image images with from that this and for pro plus view viewer mobile digital automatic automated assist assisted detection diagnostic diagnosis ultrasound scanner monitor monitoring patient cardiac heart lung brain breast chest spine dental workstation station module option options family portable vulnerability vulnerabilities multiple products product enterprise information management server client portal health care clinical edition premium advanced intelligent smart model models mode node unit units kit pack general electric healthcare philips siemens medtronic abbott fujifilm stryker carestream roche change infinitt alivecor boston scientific becton dickinson johnson biosense webster depuy covidien all software using only prior running based cloud data tool tools remote service services network access control wireless tomography computed magnetic resonance angiography radiography xray ray rays fluoroscopy mammography planning therapy treatment surgical navigation
""".split())
tk=lambda s:{t for t in re.split(r'[^a-z0-9]+',s.lower()) if len(t)>=3 and t not in GEN and not t.isdigit()}
P=C.drop_duplicates(['id','vendor','product']); rows=[]
F=[(f.submission,f.device,f.vendor_root,f.company,str(f.decision_date)[:10],tk(f.device)) for f in q.itertuples()]
from collections import Counter
df=Counter(t for f in F for t in f[5])
for p in P.itertuples():
    ts=tk(p.product)|tk(re.sub(r'^ICSMA-[\w-]+_?','',p.title))
    for f in F:
        c=ts&f[5]
        if not c: continue
        same=p.vr==f[2] and p.vr!=''
        if same or (max(len(t) for t in c)>=5 and min(df[t] for t in c)<=6):
            rows.append(dict(same_vendor=same,advisory=p.id,title=p.title[:60],adv_vendor=p.vendor[:25],adv_product=p.product[:60],submission=f[0],device=f[1][:70],company=f[3][:30],decided=f[4],shared=' '.join(sorted(c))))
X=pd.DataFrame(rows); X.to_csv('out/cisa_product_screen.csv',index=False)
s=X[X.same_vendor]; print('same vendor pairs',len(s),s.groupby(['advisory','submission']).ngroups,s.submission.nunique(),s.advisory.nunique())
for (a,t,sh),g in s.groupby(['advisory','title','shared']): print(a,'|',t,'|',sorted(set(g.adv_product))[:4],'|',sh,'->',[(d[:45],y[:4]) for d,y in sorted(set(zip(g.device,g.decided)))][:6],len(set(g.submission)))
print('CROSS'); z=X[~X.same_vendor]
for (a,t,sh),g in z.groupby(['advisory','title','shared']): print(a,'|',t[:45],'|',sorted(set(g.adv_product))[:2],'|',sh,'->',[(d[:35],c[:18]) for d,c in sorted(set(zip(g.device,g.company)))][:3],len(set(g.submission)))
# verify packaged vs primary
o=pd.read_csv('data/cisa_medical_advisories.csv'); n=lambda s:re.match(r'ICSMA-\d\d-\d{3}-\d\d',s.upper()).group(0)
m=C.drop_duplicates('id').set_index(C.drop_duplicates('id').id.map(n)); o['k']=o.advisory_id.map(n)
print('title same',sum(str(m.title[k]).strip()==str(t).strip() for k,t in zip(o.k,o.title)),'date same',sum(m.release[k]==d for k,d in zip(o.k,o.initial_release)),len(o))
sv=set(q.vendor_root)&set(C.vr)-{'','oxford'}; print('shared vendors with primary',sorted(sv)); new=C[~C.id.map(n).isin(o.k)].drop_duplicates(['id','vendor']); print(new[['id','title','vendor','vr','release']].to_string())
print({v:sorted(set(q[q.vendor_root==v].company))[:4] for v in sv})
nov=sorted(set(C.vendor[~C.vr.isin(sv)])); print(nov)
