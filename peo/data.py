import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from .config import load_config


def finite(x):
    try: return x is not None and math.isfinite(float(x))
    except (ValueError,TypeError): return False


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def validate(rows,c, training=True):
    ids=set()
    for r in rows:
        sid=r.get('sample_id')
        if not sid or sid in ids: raise ValueError('sample_id 必须非空且唯一')
        ids.add(sid)
        if not r.get('study_group'): raise ValueError(f'{sid}: 缺少 study_group')
        if r.get('data_kind') not in ['synthetic','literature','experimental']: raise ValueError('需要明确 data_kind')
        if r.get('alloy') not in c['alloys']: raise ValueError(f'{sid}: 未配置的合金 {r.get("alloy")}')
        stages=r.get('stages',[])
        if not 1<=len(stages)<=3: raise ValueError('工艺路径须有 1–3 个真实阶段；不补造时序')
        for s in stages:
            for k,v in s.items():
                if k not in c['stage_bounds']: raise ValueError(f'未知阶段字段 {k}')
                if v is not None and (not finite(v) or float(v)<0): raise ValueError(f'非法工艺数值 {k}')
        for k,v in r.get('chemistry_g_l',{}).items():
            if k not in c['chemistry_bounds']: raise ValueError(f'未配置的化学组分 {k}')
            if v is not None and (not finite(v) or float(v)<0): raise ValueError('浓度须为非负有限值')
        for k,v in r.get('outputs',{}).items():
            if k not in c['outputs']: raise ValueError(f'未知指标 {k}')
            if v is not None and (not finite(v) or not c['outputs'][k][1]<=float(v)<=c['outputs'][k][2]):
                raise ValueError(f'{sid}: {k} 超出物理有效域')
        if training and not any(finite(v) for v in r.get('outputs',{}).values()): raise ValueError(f'{sid}: 没有有效标签')
    return rows


class Codec:
    """Missing values encoded as midpoint plus explicit presence flag; no label filling."""
    def __init__(self,c):
        self.c=c; self.stage=list(c['stage_bounds']); self.salts=list(c['chemistry_bounds']); self.outputs=list(c['outputs'])
        self.static_dim=2*len(self.salts)+len(c['alloys'])+len(c['families'])
        self.seq_dim=2*len(self.stage)+1
    def encode(self,rows):
        seq=np.zeros((len(rows),3,self.seq_dim),np.float32)
        static=np.zeros((len(rows),self.static_dim),np.float32)
        for i,r in enumerate(rows):
            for t,s in enumerate(r['stages']):
                seq[i,t,-1]=1
                for j,k in enumerate(self.stage):
                    if finite(s.get(k)):
                        a,b=self.c['stage_bounds'][k]; seq[i,t,j]=(float(s[k])-a)/(b-a);seq[i,t,j+len(self.stage)]=1
            for j,k in enumerate(self.salts):
                v=r.get('chemistry_g_l',{}).get(k)
                if finite(v):
                    a,b=self.c['chemistry_bounds'][k];static[i,j]=(float(v)-a)/(b-a);static[i,j+len(self.salts)]=1
            offset=2*len(self.salts)
            static[i,offset+self.c['alloys'].index(r['alloy'])]=1
            family=r.get('electrolyte_family','other'); family=family if family in self.c['families'] else 'other'
            static[i,offset+len(self.c['alloys'])+self.c['families'].index(family)]=1
        return seq,static
    def labels(self,rows):
        y=np.full((len(rows),len(self.outputs)),np.nan,np.float32)
        for i,r in enumerate(rows):
            for j,k in enumerate(self.outputs):
                v=r.get('outputs',{}).get(k)
                if finite(v): y[i,j]=float(v)/self.c['outputs'][k][0]
        return y
    def flat(self,rows):
        a,b=self.encode(rows);return np.concatenate([a.reshape(len(rows),-1),b],axis=1)


def split_groups(rows,seed=42,previous=None):
    if previous:
        mapping=dict(previous)
        for r in rows: mapping.setdefault(r['study_group'],'train')
        return mapping
    groups=sorted({r['study_group'] for r in rows})
    if len(groups)<5: raise ValueError('至少需要 5 个独立 study_group 以隔离训练、验证、测试')
    np.random.default_rng(seed).shuffle(groups)
    n=max(1,int(len(groups)*.2));return {g:('test' if i<n else 'validation' if i<2*n else 'train') for i,g in enumerate(groups)}


def import_literature(root):
    """Import only reviewed thickness labels; preserve provenance and missing parameters."""
    path=Path(root)/'literature_agent/datasets/peo_thickness_v1/training.csv'
    df=pd.read_csv(path,encoding='utf-8-sig');rows=[]
    for _,r in df.iterrows():
        stage={}
        for src,dst in [('duration_s','duration_s'),('frequency_hz','frequency_hz'),('duty_pct','duty_pct'),('current_setpoint_a_cm2','current_a_cm2')]:
            if finite(r.get(src)):stage[dst]=float(r[src])
        # Peak current is deliberately not reinterpreted as setpoint current.
        chemistry=json.loads(r['electrolyte_components'])
        rows.append({'sample_id':str(r['study_group'])+'::'+str(r['sample_id']), 'study_group':r['study_group'],
            'data_kind':'literature','alloy':r['substrate_grade'],'electrolyte_family':r['electrolyte_family'],
            'stages':[stage],'chemistry_g_l':chemistry,'outputs':{'thickness_um':float(r['thickness_um'])},
            'provenance':{'doi':r['doi'],'url':r['source_url'],'locator':r['thickness_locator'],
                          'process_locator':r['process_locator'],'current_peak_a_cm2':None if not finite(r.get('current_peak_a_cm2')) else r['current_peak_a_cm2']}})
    return rows


def make_demo(c,n=144,seed=42,domain='target'):
    rng=np.random.default_rng(seed);rows=[]
    for i in range(n):
        stages=[{k:float(rng.uniform(a,b)) for k,(a,b) in c['stage_bounds'].items()} for _ in range(3)]
        chemistry={k:0. for k in c['chemistry_bounds']}
        for k in c['design_salts']:chemistry[k]=float(rng.uniform(0,12))
        v=np.mean([s['voltage_v'] for s in stages]);t=sum(s['duration_s'] for s in stages)
        z=chemistry['ZrO2'];p=np.clip(12-.5*z+.008*(v-300)+rng.normal(0,.6),.1,25)
        h=np.clip(12+.018*t+.02*(v-300)+rng.normal(0,2),1,110)
        outputs={'thickness_um':h,'porosity_pct':p,'hardness_hv':650+38*z+3*h+rng.normal(0,25),
          'salt_spray_h':max(10,180+22*h+30*z-30*p+rng.normal(0,40)),
          'adhesion_mpa':max(1,35+.6*h+2*z-.5*p+rng.normal(0,3)),
          'thermal_cycles':max(1,70+4*z+.7*h-2*p+rng.normal(0,5)),
          'wear_rate_mm3_nm':float(1e-5*(1+p/10)/(1+z/8)), 'log10_icorr_a_cm2':-5-.04*h-.08*z+.08*p,
          'inner_um':h*.15,'transition_um':h*.55,'outer_um':h*.30}
        rows.append({'sample_id':f'SYNTHETIC-{domain}-{seed}-{i}', 'study_group':f'SYNTHETIC-{domain}-batch-{i%12}',
          'data_kind':'synthetic','alloy':str(rng.choice(c['design_alloys'])), 'electrolyte_family':'silicate_phosphate',
          'stages':stages,'chemistry_g_l':chemistry,'outputs':outputs})
    return rows
