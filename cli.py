#!/usr/bin/env python3
"""Command-line access to the same persistent workflow as the UI."""
import argparse,json
from pathlib import Path
from peo.workflow import Workflow
from peo.design import Designer
from peo.data import make_demo

BASE=Path(__file__).resolve().parent

def read(path):return json.loads(Path(path).read_text())
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['init','summary','import','train','predict','inverse','optimize','recommend','feedback']);p.add_argument('--dataset',default='literature');p.add_argument('--home',type=Path,default=BASE/'data');p.add_argument('--input',type=Path);p.add_argument('--source',type=Path);p.add_argument('--demo-pretrain',action='store_true');p.add_argument('--evolve',action='store_true');p.add_argument('--epochs',type=int);p.add_argument('--output',type=Path);a=p.parse_args()
    w=Workflow(a.home)
    if a.action=='init':result=w.initialize(BASE.parent)
    elif a.action=='summary':result=w.summary(a.dataset)
    elif a.action=='import':
        obj=read(a.input);w.store.add(a.dataset,obj if isinstance(obj,list) else obj['rows']);result=w.summary(a.dataset)
    elif a.action=='train':
        source=read(a.source) if a.source else None
        if a.demo_pretrain:
            if a.dataset!='demo':p.error('--demo-pretrain 仅用于 demo')
            source=make_demo(w.c,n=256,seed=17,domain='source')
        result=w.train(a.dataset,epochs=a.epochs,source_rows=source,evolve=a.evolve)
    elif a.action=='predict':
        obj=read(a.input);rows=obj if isinstance(obj,list) else [obj];from peo.data import validate
        validate(rows,w.c,training=False);model=w.model(a.dataset);pred=model.predict(rows)
        result={'supported':model.meta['supported'],'candidates':[Designer(model).result(r,pred,i,None,None,None) for i,r in enumerate(rows)]}
    elif a.action in ['inverse','optimize']:
        opts=read(a.input) if a.input else {}
        result=w.inverse(a.dataset,**opts) if a.action=='inverse' else Designer(w.model(a.dataset)).optimize(**opts)
    elif a.action=='recommend':
        opts=read(a.input) if a.input else {};pending=[v['process'] for v in w.store.pending(a.dataset)]
        result=Designer(w.model(a.dataset)).recommend(w.store.rows(a.dataset),pending,**opts);w.store.propose(a.dataset,result)
    else:
        obj=read(a.input);result=w.store.feedback(a.dataset,obj['sample_id'],obj['outputs'],obj['study_group'],obj['protocol'])
    text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if a.output:a.output.write_text(text)
    else:print(text)
if __name__=='__main__':main()
