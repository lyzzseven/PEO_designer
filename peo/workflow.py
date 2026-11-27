import json
import time
from pathlib import Path
from .config import load_config,save_config
from .data import import_literature,make_demo,validate,digest
from .model import Ensemble
from .design import Designer
from .diffusion import ProcessDDPM
from .store import Store

class Workflow:
    def __init__(self,home):
        self.home=Path(home).resolve();self.home.mkdir(parents=True,exist_ok=True)
        self.config_path=self.home/'config.json'
        if not self.config_path.exists():save_config(self.config_path,load_config())
        self.c=load_config(self.config_path);self.store=Store(self.home/'experiments.sqlite',self.c);self.cache={}
    def model(self,dataset):
        path=self.store.latest(dataset)
        if not path:raise ValueError('当前数据集尚未训练模型')
        if path not in self.cache:self.cache[path]=Ensemble.load(path)
        model=self.cache[path]
        if {k:v for k,v in model.c.items() if k!='epochs'}!={k:v for k,v in self.c.items() if k!='epochs'}:raise ValueError('配置已改变，请重新训练模型后再预测或设计')
        return model
    def initialize(self,root):
        if not self.store.rows('literature') and (Path(root)/'literature_agent/datasets/peo_thickness_v1/training.csv').exists():
            self.store.add('literature',import_literature(root))
        if not self.store.rows('demo'):self.store.add('demo',make_demo(self.c))
        return self.summary('literature')
    def summary(self,dataset):
        rows=self.store.rows(dataset);coverage={k:sum(r.get('outputs',{}).get(k) is not None for r in rows) for k in self.c['outputs']}
        from collections import Counter
        return {'dataset':dataset,'count':len(rows),'groups':len({r['study_group'] for r in rows}),
                'coverage':coverage,'data_kind':sorted({r['data_kind'] for r in rows}),
                'pending':self.store.pending(dataset),'versions':self.store.versions(dataset),
                'protocol_inventory':self.protocol_inventory(),
                'alloy_counts':dict(Counter(r['alloy'] for r in rows))}
    def protocol_inventory(self):
        root=Path(__file__).resolve().parents[2]
        path=root/'literature_agent/datasets/peo_database_v1/export/model_candidates.csv'
        if not path.exists():return []
        import pandas as pd
        df=pd.read_csv(path);return [{'metric':str(k[0]),'protocol':str(k[1]),'count':len(g)} for k,g in df.groupby(['metric','protocol_id'])]
    def train(self,dataset,epochs=None,source_rows=None,evolve=False):
        c=load_config(self.config_path)
        if epochs is not None:
            if not 3<=int(epochs)<=1000:raise ValueError('epochs 范围 3–1000')
            c['epochs']=int(epochs)
        # Epoch count is saved as part of the reproducible config and reused downstream.
        self.c=c;save_config(self.config_path,c);self.store.c=c
        rows=self.store.rows(dataset)
        previous=None
        if evolve:
            path=self.store.latest(dataset)
            if not path:raise ValueError('模型进化需要已训练的基准版本')
            previous=Ensemble.load(path)
            comparison_old=dict(previous.c);comparison_new=dict(c)
            comparison_old.pop('epochs');comparison_new.pop('epochs')
            if comparison_old!=comparison_new:raise ValueError('进化时不能改变模型或工艺配置；请进行独立训练')
            oldids=set(previous.meta.get('sample_ids',[r['sample_id'] for r in previous.meta['training_rows']]))
            if not any(r['sample_id'] not in oldids and previous.meta['splits'].get(r['study_group'],'train')=='train' for r in rows):
                raise ValueError('尚无来自新实验批次的回流数据，请先录入实验结果')
            # Existing validation/test groups remain isolated, even if more rows arrive from them.
        model=Ensemble(c).train(rows,source=source_rows,previous=previous)
        score=model.meta['validation']['score'];promote=True;comparison=None
        if previous:
            val=[r for r in rows if previous.meta['splits'].get(r['study_group'])=='validation']
            supported=set(previous.meta['supported'])
            oldmetrics=previous.evaluate(val)['metrics'];newmetrics=model.evaluate(val)['metrics']
            common=supported & set(oldmetrics) & set(newmetrics)
            if not common:promote=False;comparison={'reason':'固定验证集没有可比较标签'}
            else:
                old=sum(oldmetrics[k]['mae']/c['outputs'][k][0] for k in common)/len(common)
                new=sum(newmetrics[k]['mae']/c['outputs'][k][0] for k in common)/len(common)
                promote=new<=old;comparison={'previous_validation':old,'challenger_validation':new,'metrics':sorted(common)}
        version=f'{dataset}-{time.time_ns()}';folder=self.home/'models';folder.mkdir(exist_ok=True);path=folder/(version+'.pt');model.save(path)
        # The inverse model evolves using training groups only, never validation/test examples.
        ddpm_info='未训练：缺少完整三阶段工艺数据'
        try:
            inverse=ProcessDDPM(c).fit(model.meta['training_rows'],epochs=max(60,c['epochs']*2))
            inverse.save(folder/(version+'-ddpm.pt'));ddpm_info='条件工艺 DDPM 已训练（非 SEM 图像生成）'
        except ValueError as exc:ddpm_info=str(exc)
        report={k:v for k,v in model.meta.items() if k not in ['training_rows','histories','source_history']}
        report.update(version=version,promoted=promote,comparison=comparison,ddpm=ddpm_info)
        (folder/(version+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2))
        self.store.register(version,dataset,path,score,promote,report)
        self.cache.clear();return report
    def inverse(self,dataset,targets,**kwargs):
        model=self.model(dataset);designer=Designer(model);designer.setup(targets=targets)
        path=Path(self.store.latest(dataset));inverse_path=path.with_name(path.stem+'-ddpm.pt');seeds=None
        if inverse_path.exists():
            conditions={k:((lo+hi)/2 if lo is not None and hi is not None else lo if lo is not None else hi) for k,(lo,hi) in targets.items() if lo is not None or hi is not None}
            seeds=ProcessDDPM.load(inverse_path).sample(conditions)
        result=designer.optimize(targets=targets,seeds=seeds,**kwargs)
        result['inverse_method']='conditional_process_DDPM_then_NSGA_II_MOPSO' if seeds is not None else 'surrogate_constrained_NSGA_II_MOPSO_no_DDPM_data'
        return result
