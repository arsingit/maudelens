import json,re,numpy as np,pandas as pd,collections
from api import *
exec(open('p1_setup.py',encoding='utf8').read())
raw={z['mdr_report_key']:z for z in json.load(open('data/maude_ai_reports_part01.json'))['results']}
tr=(r.year<=2024).values; keys=[k for k in r.mdr_report_key[tr] if 'Followup' in (raw[k].get('type_of_report') or [])]; D={}
for i in range(0,len(keys),40):
    j=q('mdr_report_key:('+'+OR+'.join(keys[i:i+40])+')',limit=100)
    if 'error' in j: print('ERR',j); break
    for z in j['results']: D[z['mdr_report_key']]=[z.get('suppl_dates_fda_received') or '',z.get('suppl_dates_mfr_received') or '',z.get('date_changed') or '']
json.dump(D,open('out/suppl_dates.json','w')); print(len(keys),len(D)); print(list(D.items())[:6]); print(collections.Counter(bool(a) for a,b,c in D.values()),collections.Counter(c[:4] for a,b,c in D.values()))
