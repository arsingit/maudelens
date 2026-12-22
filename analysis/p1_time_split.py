import json,re,numpy as np,collections
exec(open('p1_setup.py',encoding='utf8').read())
raw={z['mdr_report_key']:z for z in json.load(open('data/maude_ai_reports_part01.json'))['results']}
D=json.load(open('out/suppl_dates.json'))
def late(z):
    if 'Followup' not in (z.get('type_of_report') or []) or z['mdr_report_key'] not in D: return 'none'
    ys=[int(x) for x in re.findall(r'/(\d{4})',' '.join(D[z['mdr_report_key']][:2]))]
    return 'late' if any(x>2024 for x in ys) else 'early'
K=np.array([late(raw[k]) for k in r.mdr_report_key]); tr=(r.year<=2024).values; print(collections.Counter(K[tr])); print([raw[k].get('suppl_dates_fda_received') for k in r.mdr_report_key[tr][:400] if raw[k].get('suppl_dates_fda_received')][:5])
res={'train_all':int(tr.sum()),'train_by_followup':dict(collections.Counter(K[tr]))}
te=~tr; sv=np.isin(v,v[tr]); sd=np.isin(g,g[tr])
for nm,keep in(('all records',tr),('no follow-up dated after 2024',tr&(K!='late')&(K!='followup_undated')),('no follow-up at all',tr&(K=='none'))):
    c=mk(); c.fit(T[keep],y[keep]); p=c.predict(T); o={'n_train':int(keep.sum())}
    for lab,k in(('all',te),('known',te&sd),('new device known maker',te&~sd&sv),('new maker',te&~sv)): o[lab]=[round(f1(y[k],p[k],wt[k]),3),round(f1(y[k],p[k],one[k]),3)]
    res[nm]=o; print(nm,o)
json.dump(res,open('out/time.json','w'),indent=1,default=int)
