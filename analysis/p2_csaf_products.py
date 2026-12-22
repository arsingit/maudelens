"""Read vendor, product and version from every ICSMA file of CISA's CSAF repository into out/csaf_products.csv."""
import json,glob,pandas as pd
def walk(b,path=()):
    out=[]
    for x in b:
        p=path+((x.get('category'),x.get('name')),)
        if 'product' in x: out.append(p)
        out+=walk(x.get('branches',[]),p)
    return out
rows=[]
for f in glob.glob('csaf/csaf_files/OT/white/**/icsma*.json',recursive=True):
    d=json.load(open(f)); t=d['document']['tracking']
    for p in walk(d.get('product_tree',{}).get('branches',[])):
        q=dict(p); rows.append(dict(id=t['id'],title=d['document']['title'],release=t['initial_release_date'][:10],vendor=q.get('vendor'),product=q.get('product_name'),version=q.get('product_version_range') or q.get('product_version')))
C=pd.DataFrame(rows); C.to_csv('out/csaf_products.csv',index=False); print(C.id.nunique(),len(C))
