"""Download the MAUDE reports for every queryable submission number on the FDA list, through openFDA.
usage: python fetch_maude.py data/aiml-devices-csv.csv data
Writes data/maude_ai_reports_part01.json and data/maude_download_log.json. No API key is needed for pages of 500."""
import sys,os,json,time,urllib.request,urllib.error
from common import load_fda_list
API='https://api.fda.gov/device/event.json'; PAGE=500; CHUNK=100; MAXSKIP=25000
TOP=['report_number','mdr_report_key','event_type','date_received','date_of_event','date_report','pma_pmn_number','product_problems','product_problem_flag','adverse_event_flag','report_source_code','source_type','type_of_report','remedial_action','reporter_occupation_code','health_professional','manufacturer_name','number_devices_in_event','number_patients_in_event','event_location']
DEV=['brand_name','generic_name','manufacturer_d_name','device_report_product_code','model_number','device_operator','device_evaluated_by_manufacturer']; OFD=['device_name','device_class','medical_specialty_description','regulation_number']
pick=lambda o,ks:{k:o[k] for k in ks if k in o and o[k]!=''}
def trim(r):
    t=pick(r,TOP); t['device']=[]
    for d in r.get('device') or []:
        x=pick(d,DEV)
        if d.get('openfda'): x['openfda']=pick(d['openfda'],OFD)
        t['device'].append(x)
    t['patient']=[pick(p,['patient_problems','sequence_number_outcome','sequence_number_treatment']) for p in r.get('patient') or []]
    t['mdr_text']=[pick(m,['text_type_code','text']) for m in r.get('mdr_text') or []]; return t
def get(q,skip):
    u=f'{API}?search={q}&sort=date_received:desc&limit={PAGE}&skip={skip}'
    for a in range(1,6):
        try:
            with urllib.request.urlopen(u,timeout=90) as f: j=json.load(f); return j['meta']['results']['total'],j['results'],j['meta'].get('last_updated')
        except urllib.error.HTTPError as e:
            if e.code==404: return 0,[],None
        except Exception: pass
        time.sleep(4*a)
    raise SystemExit('request failed five times: '+u)
out=[]; chunks=[]; updated=None
def take(ids):
    global updated
    q='pma_pmn_number:('+'+'.join(ids)+')'; total,res,up=get(q,0); updated=up or updated; time.sleep(.7)
    if total>MAXSKIP+PAGE and len(ids)>1: h=(len(ids)+1)//2; take(ids[:h]); take(ids[h:]); return
    out.extend(trim(r) for r in res)
    for s in range(PAGE,min(total,MAXSKIP+PAGE),PAGE): out.extend(trim(r) for r in get(q,s)[1]); time.sleep(.7)
    chunks.append({'first_id':ids[0],'n_ids':len(ids),'total':total})
if __name__=='__main__':
    fda=load_fda_list(sys.argv[1]); ids=list(fda[~fda.is_supplement].submission); folder=sys.argv[2]
    for i in range(0,len(ids),CHUNK): take(ids[i:i+CHUNK]); print(min(i+CHUNK,len(ids)),'numbers,',len(out),'reports',flush=True)
    json.dump({'results':out},open(os.path.join(folder,'maude_ai_reports_part01.json'),'w'))
    json.dump({'downloaded_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'api':API,'openfda_last_updated':updated,'ids_queried':len(ids),'reports_saved':len(out),'chunks':chunks},open(os.path.join(folder,'maude_download_log.json'),'w'))
