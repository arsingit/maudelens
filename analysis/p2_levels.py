import sys,re,json,pandas as pd
from common import vendor_root
X=pd.read_csv('out/cisa_product_screen.csv').fillna(''); dev=pd.read_csv('data/devices.csv'); q=dev[~dev.is_supplement].copy(); res={}
rows=[]
def add(sub,adv,level,why): rows.append((sub,adv,level,why))
for r in q.itertuples():
    d=r.device.lower(); y=str(r.decision_date)[:10]
    if r.vendor_root=='ge':
        for fam in('vivid','logiq','voluson','venue','versana'):
            if fam in d and not d.startswith('echopac') and not d.startswith('vscan'):
                if fam=='versana' and 'essential' not in d: add(r.submission,'ICSMA-20-049-02','family','Versana Essential is named, listed model differs')
                elif y<='2024-05-16': add(r.submission,'ICSMA-20-049-02','in scope','whole family, all versions; decided before last revision')
                else: add(r.submission,'ICSMA-20-049-02','family','whole family named; decided after last revision')
                break
        if 'xeleris' in d: add(r.submission,'ICSMA-20-343-01','in scope' if y<='2020-12-08' else 'family','Xeleris, all versions')
        for fam in ('signa','revolution','discovery mi','definium'):
            if fam in d: add(r.submission,'ICSMA-20-343-01','family','sibling models of the family are named')
    if r.vendor_root=='philips' and re.search('epiq|affiniti|sparq',d): add(r.submission,'ICSMA-20-177-01','family','EPIQ/Affiniti up to VM5.0; listed version not public')
    if r.submission=='K150817': add(r.submission,'ICSMA-25-058-01','family','phone app and server of the same product line')
    if r.vendor_root=='infinitt' and 'pacs' in d: add(r.submission,'ICSMA-25-100-01','family','System Manager component')
L=pd.DataFrame(rows,columns=['submission','advisory','level','why']).merge(q[['submission','device','company','decision_date','n_reports']],on='submission'); L.to_csv('out/cisa_links_judged.csv',index=False)
rank=L.assign(r=(L.level=='in scope')).groupby('submission').agg(r=('r','max'),n=('n_reports','first'),device=('device','first'))
res['devices_family_or_better']=len(rank); res['in_scope']=int(rank.r.sum()); res['with_reports']=int((rank.n>0).sum()); res['reports']=int(rank.n.sum()); res['in_scope_reports']=int(rank[rank.r].n.sum()); res['in_scope_with_reports']=int((rank[rank.r].n>0).sum()); res['by_adv']=L.groupby(['advisory','level']).submission.nunique().to_string()
C=pd.read_csv('out/csaf_products.csv').fillna(''); C['vr']=C.vendor.map(vendor_root); sv=(set(q.vendor_root)&set(C.vr))-{'','oxford'}; g=q[q.vendor_root.isin(sv)|(q.submission=='K150817')]
res['vendor_groups_197']=len(sv)+1; res['vendor_devices_197']=len(g); res['vendor_devices_with_report']=int((g.n_reports>0).sum()); res['adv_from_shared_197']=int(C[C.vr.isin(sv)|(C.vendor=='Dario Health')].id.nunique()); res['same_vendor_pairs']=int(X[X.same_vendor].groupby(['advisory','submission']).ngroups); res['cross_pairs']=int(X[~X.same_vendor].groupby(['advisory','submission']).ngroups); res['excl_9_new']={'advisories':197,'late':9}
top=q.sort_values('n_reports',ascending=False).head(6); res['top6_named']=[(r.device[:35],r.n_reports,r.submission in set(L.submission), L[L.submission==r.submission].level.tolist()) for r in top.itertuples()]
# excluding sibling families in 20-343-01 (sensitivity)
Z=L[~((L.advisory=='ICSMA-20-343-01')&(L.level=='family'))]; res['strict_family_devices']=Z.submission.nunique(); res['strict_reports']=int(Z.drop_duplicates('submission').n_reports.sum()); res['strict_with_reports']=int((Z.drop_duplicates('submission').n_reports>0).sum())
json.dump(res,open('out/cisa_links.json','w'),indent=1); 
for k,v in res.items(): print(k,v)
print(L[L.level=='in scope'][['submission','device','decision_date','n_reports']].to_string())
