"""Opt-in live-server acceptance test; only writes explicitly synthetic demo data."""
import json,time,urllib.request
BASE='http://127.0.0.1:8765'
def call(path,body=None):
    req=urllib.request.Request(BASE+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json','X-PEO-Client':'local-ui'})
    return json.load(urllib.request.urlopen(req,timeout=30))
def job(path,body):
    jid=call(path,body)['job_id']
    for _ in range(600):
        result=call('/api/job?id='+jid)
        if result['status']=='error':raise RuntimeError(result)
        if result['status']=='done':return result['result']
        time.sleep(.1)
    raise TimeoutError('job timeout')
if __name__=='__main__':
    for ds in ['literature','demo']:
        s=call('/api/summary?dataset='+ds);print(ds,s['count'],len(s['versions']))
        rows=call('/api/data?dataset='+ds)
        r=call('/api/predict',{'dataset':ds,'rows':[rows[0]]});assert r['results'];print('prediction supported',r['supported'])
    r=job('/api/inverse',{'dataset':'demo','targets':{'thickness_um':[40,60]},'population':12,'generations':2,'swarm_steps':2})
    assert r['candidates'];print('inverse',r['inverse_method'],len(r['candidates']))
    r=job('/api/recommend',{'dataset':'demo','targets':{'thickness_um':[40,60]},'batch':2,'pool':128})
    assert r['candidates'];print('recommend',len(r['candidates']))
    sid=r['candidates'][0]['process']['sample_id']
    r=call('/api/feedback',{'dataset':'demo','sample_id':sid,'outputs':{'thickness_um':48.2},'study_group':'SYNTHETIC-acceptance-'+str(time.time_ns()),'protocol':'模拟端到端验收，非真实实验'})
    assert r['data_kind']=='synthetic';print('feedback',sid)
    r=job('/api/train',{'dataset':'demo','evolve':True,'epochs':60})
    assert isinstance(r['promoted'],bool);assert 'test' not in r;print('evolution',r['promoted'],r['comparison'])
    print('HTTP acceptance passed')
