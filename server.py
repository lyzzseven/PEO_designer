#!/usr/bin/env python3
"""Local-only HTTP UI. Uploads accept JSON data, never executable checkpoints."""
import argparse
import json
import re
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import numpy as np
from peo.workflow import Workflow
from peo.data import make_demo,validate,digest
from peo.design import Designer,Space
from peo.config import save_config,load_config

BASE=Path(__file__).resolve().parent
JOBS={};MUTEX=threading.Lock()

def plain(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)

def check_dataset(value):
    if not isinstance(value,str) or not re.fullmatch('[a-zA-Z0-9_-]{1,40}',value):raise ValueError('数据集名称只能含字母数字下划线和短横线')
    return value

def start_job(fn):
    if not MUTEX.acquire(blocking=False):raise ValueError('已有任务运行，请等待完成')
    jid=uuid.uuid4().hex;JOBS[jid]={'status':'running'}
    def run():
        try:JOBS[jid]={'status':'done','result':fn()}
        except Exception as exc:
            traceback.print_exc();JOBS[jid]={'status':'error','error':str(exc)}
        finally:MUTEX.release()
    threading.Thread(target=run,daemon=True).start();return {'job_id':jid}

class Handler(BaseHTTPRequestHandler):
    workflow=None
    def json(self,value,status=200):
        data=json.dumps(value,ensure_ascii=False,default=plain,allow_nan=False).encode()
        self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    def do_GET(self):
        try:
            u=urlparse(self.path);q=parse_qs(u.query);w=self.workflow
            if u.path=='/':
                data=(BASE/'static/index.html').read_bytes();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(data)
            elif u.path=='/api/job':self.json(JOBS.get(q.get('id',[''])[0],{'status':'error','error':'任务不存在'}))
            elif u.path=='/api/config':self.json(w.c)
            elif u.path=='/api/summary':self.json(w.summary(check_dataset(q.get('dataset',['literature'])[0])))
            elif u.path=='/api/data':self.json(w.store.rows(check_dataset(q.get('dataset',['literature'])[0])))
            elif u.path=='/api/example':self.json(make_demo(w.c,n=1)[0])
            else:self.json({'error':'Not found'},404)
        except Exception as exc:self.json({'error':str(exc)},400)
    def do_POST(self):
        try:
            # Custom header prevents cross-origin form POSTs to the local server.
            if self.headers.get('X-PEO-Client')!='local-ui':raise ValueError('缺少本地请求头')
            if self.headers.get('Host') not in [f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}']:raise ValueError('非法 Host')
            origin=self.headers.get('Origin')
            if origin and origin not in [f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}']:raise ValueError('非法 Origin')
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=20_000_000:raise ValueError('请求大小须小于 20MB')
            b=json.loads(self.rfile.read(size));w=self.workflow;p=urlparse(self.path).path
            dataset=check_dataset(b.get('dataset','literature'))
            if p=='/api/train':
                source=b.get('source_rows')
                if b.get('demo_pretrain'):
                    if dataset!='demo':raise ValueError('模拟预训练仅可用于 demo 数据集')
                    source=make_demo(w.c,n=256,seed=17,domain='source')
                self.json(start_job(lambda:w.train(dataset,b.get('epochs'),source,b.get('evolve',False))))
            elif p=='/api/optimize':self.json(start_job(lambda:Designer(w.model(dataset)).optimize(objectives=b.get('objectives'),targets=b.get('targets'),population=int(b.get('population',48)),generations=int(b.get('generations',12)),swarm_steps=int(b.get('swarm_steps',10)))))
            elif p=='/api/inverse':self.json(start_job(lambda:w.inverse(dataset,b['targets'],objectives=b.get('objectives'),population=int(b.get('population',48)),generations=int(b.get('generations',12)),swarm_steps=int(b.get('swarm_steps',10)))))
            elif p=='/api/recommend':
                def recommend():
                    pending=[r['process'] for r in w.store.pending(dataset)]
                    r=Designer(w.model(dataset)).recommend(w.store.rows(dataset),pending,batch=int(b.get('batch',5)),pool=int(b.get('pool',512)),targets=b.get('targets'),objectives=b.get('objectives'))
                    w.store.propose(dataset,r);return r
                self.json(start_job(recommend))
            elif p=='/api/predict':
                rows=b['rows'];validate(rows,w.c,training=False);model=w.model(dataset);pred=model.predict(rows)
                self.json({'supported':model.meta['supported'],'results':[Designer(model).result(r,pred,i,None,None,Space(model.c).hard_violation([r])[0]<=1e-10) for i,r in enumerate(rows)],'synthetic':'synthetic' in model.meta['data_kind']})
            elif p=='/api/import':
                if MUTEX.locked():raise ValueError('请等待当前任务完成再导入')
                w.store.add(dataset,b['rows']);self.json(w.summary(dataset))
            elif p=='/api/feedback':
                if MUTEX.locked():raise ValueError('请等待当前任务完成再回流')
                path=w.store.latest(dataset)
                if path:
                    splits=w.model(dataset).meta['splits']
                    if splits.get(b['study_group']) in ['validation','test']:raise ValueError('反馈批次与保留验证/测试分组冲突，请使用真实的新实验批次')
                self.json(w.store.feedback(dataset,b['sample_id'],b['outputs'],b['study_group'],b['protocol']))
            elif p=='/api/config':
                if MUTEX.locked():raise ValueError('请等待任务完成再修改配置')
                c=b['config'];default=load_config()
                if set(c)!=set(default):raise ValueError('配置顶层字段必须完整')
                if not 2<=c['ensemble_size']<=12 or c['width']%4 or not 8<=c['width']<=256:raise ValueError('集成数量 2–12，宽度 8–256 且为 4 的倍数')
                for collection in ['stage_bounds','chemistry_bounds']:
                    for k,(a,z) in c[collection].items():
                        if not np.isfinite([a,z]).all() or a<0 or a>=z:raise ValueError(f'{k} 的范围无效')
                for k,v in c['hardware'].items():
                    if not np.isfinite(v) or v<=0:raise ValueError('设备上限须为正数')
                for k,(lo,hi) in c['targets'].items():
                    if k not in c['outputs'] or (lo is not None and hi is not None and lo>hi):raise ValueError('目标约束无效')
                save_config(w.config_path,c);w.c=c;w.store.c=c;self.json({'saved':True,'retrain_required':True})
            else:self.json({'error':'Not found'},404)
        except Exception as exc:self.json({'error':str(exc)},400)
    def log_message(self,format,*args):pass

def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);p.add_argument('--home',type=Path,default=BASE/'data');p.add_argument('--open',action='store_true');args=p.parse_args()
    w=Workflow(args.home);w.initialize(BASE.parent);Handler.workflow=w
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'PEO 智能设计程序：http://127.0.0.1:{server.server_port}',flush=True)
    if args.open:
        import webbrowser
        threading.Timer(.5,lambda:webbrowser.open(f'http://127.0.0.1:{server.server_port}')).start()
    try:server.serve_forever()
    except KeyboardInterrupt:server.server_close()
if __name__=='__main__':main()
