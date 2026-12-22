"""Reports on other devices with the same FDA product codes as the study devices (newest 1,000 per code)."""
import json,time,urllib.request,urllib.error,pandas as pd,sys
from fetch_maude import trim
r=pd.read_csv('data/reports.csv',dtype=str).fillna(''); d=pd.read_csv('data/devices.csv',dtype=str).fillna('')
codes=sorted(set(r.report_product_code)-{''}); print(len(codes),'codes',flush=True); out=[]; log=[]
def get(q,skip):
    u=f'https://api.fda.gov/device/event.json?search={q}&sort=date_received:desc&limit=500&skip={skip}'
    for a in range(4):
        try:
            with urllib.request.urlopen(u,timeout=90) as f: j=json.load(f); return j['meta']['results']['total'],j['results']
        except urllib.error.HTTPError as e:
            if e.code==404: return 0,[]
            print('HTTP',e.code,flush=True); time.sleep(15)
        except Exception as e: print('err',e,flush=True); time.sleep(5)
    return None,[]
for i,c in enumerate(codes):
    t,res=get('device.device_report_product_code:'+c,0)
    if t is None: log.append((c,'failed')); continue
    rows=[trim(x) for x in res]
    if t>500: rows+=[trim(x) for x in get('device.device_report_product_code:'+c,500)[1]]
    for x in rows: x['_code']=c
    out+=rows; log.append((c,t,len(rows))); print(i,c,t,len(rows),len(out),flush=True); time.sleep(.3)
json.dump({'results':out},open('out/code_reports.json','w')); json.dump(log,open('out/code_log.json','w'))
