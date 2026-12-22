import json,urllib.parse,urllib.request,time
def q(search,limit=1,count=None,skip=0):
    u='https://api.fda.gov/device/event.json?search='+urllib.parse.quote(search,safe='+:"()[]*.')+(f'&count={count}' if count else f'&limit={limit}&skip={skip}')
    for t in range(4):
        try:
            with urllib.request.urlopen(u,timeout=60) as r: time.sleep(.3); return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code==404: return {'results':[],'meta':{'results':{'total':0}}}
            if e.code==429: time.sleep(20); continue
            time.sleep(2); err=e
        except Exception as e: err=e; time.sleep(2)
    return {'error':str(err)}
T=lambda s:q(s).get('meta',{}).get('results',{}).get('total')
