import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .data import Codec,validate,split_groups,digest
from .physics import faraday_um

torch.set_num_threads(2)

class Hybrid(nn.Module):
    def __init__(self,codec,width=32):
        super().__init__()
        self.cnn=nn.Sequential(nn.Conv1d(codec.seq_dim,width,1),nn.GELU(),nn.Conv1d(width,width,1),nn.GELU())
        self.lstm=nn.LSTM(width,width,batch_first=True)
        self.attention=nn.MultiheadAttention(width,4,batch_first=True)
        self.static=nn.Sequential(nn.Linear(codec.static_dim,width),nn.GELU())
        self.head=nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,len(codec.outputs)*2))
        self.nout=len(codec.outputs)
    def forward(self,s,x):
        mask=s[:,:,-1]>0
        z=self.cnn(s.transpose(1,2)).transpose(1,2);z,_=self.lstm(z)
        z,_=self.attention(z,z,z,key_padding_mask=~mask,need_weights=False)
        z=(z*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
        z=self.head(torch.cat([z,self.static(x)],1));return z[:,:self.nout],z[:,self.nout:].clamp(-7,3)


def physics_loss(mean,rows,c,keys,supported):
    loss=mean.sum()*0
    for j,k in enumerate(keys):
        if k in supported:
            scale,lo,hi=c['outputs'][k]
            loss=loss+(torch.relu(lo/scale-mean[:,j])**2+torch.relu(mean[:,j]-hi/scale)**2).mean()
    layers=['inner_um','transition_um','outer_um']
    if all(k in supported for k in layers+['thickness_um']):
        summed=sum(mean[:,keys.index(k)]*c['outputs'][k][0] for k in layers)
        loss=loss+((summed-mean[:,keys.index('thickness_um')]*c['outputs']['thickness_um'][0])/60).square().mean()
    p=c['physics']
    if p['faraday_enabled'] and 'thickness_um' in supported:
        indices=[];upper=[]
        for i,r in enumerate(rows):
            if r.get('current_basis')!='time_averaged_measured':continue
            if all('current_a_cm2' in s and 'duration_s' in s for s in r['stages']):
                indices.append(i);upper.append(sum(float(faraday_um(s['current_a_cm2'],s['duration_s'],p['efficiency_upper'],p['molar_mass_g_mol'],p['electrons'],p['density_g_cm3'])) for s in r['stages']))
        if indices:
            upper=torch.tensor(upper,dtype=torch.float32)
            loss=loss+torch.relu(mean[indices,keys.index('thickness_um')]-upper/c['outputs']['thickness_um'][0]).square().mean()
    return loss


def fit_one(model,rows,c,epochs,phases=False):
    codec=Codec(c);s,x=map(torch.from_numpy,codec.encode(rows));y=torch.from_numpy(codec.labels(rows))
    mask=torch.isfinite(y);y=torch.nan_to_num(y)
    supported=[k for j,k in enumerate(codec.outputs) if mask[:,j].any()]
    if not mask.any():raise ValueError('训练集无标签')
    history=[]
    schedules=[('attention',max(1,epochs//3),2e-3),('lstm',max(1,epochs//3),7e-4),('all',max(1,epochs-2*(epochs//3)),2e-4)] if phases else [('all',epochs,2e-3)]
    for phase,count,lr in schedules:
        for name,p in model.named_parameters():
            p.requires_grad_(phase=='all' or (not name.startswith(('cnn','lstm')) if phase=='attention' else not name.startswith('cnn')))
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.01)
        model.train()
        for _ in range(count):
            opt.zero_grad();mu,lv=model(s,x)
            nll=(.5*(lv+(mu-y).square()*torch.exp(-lv)))[mask].mean()
            phys=physics_loss(mu,rows,c,codec.outputs,supported)
            loss=nll+c['physics']['weight']*phys
            if not torch.isfinite(loss):raise ValueError('训练损失非有限值，请检查数据单位')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            history.append({'phase':phase,'loss':float(loss.detach()),'physics':float(phys.detach())})
    model.eval();return history


class Ensemble:
    def __init__(self,c):self.c=c;self.codec=Codec(c);self.models=[];self.meta={}
    def train(self,rows,source=None,previous=None):
        validate(rows,self.c)
        kinds={r['data_kind'] for r in rows}
        if 'synthetic' in kinds and len(kinds)>1:raise ValueError('真实数据与模拟数据禁止混合训练')
        if source:
            validate(source,self.c)
            if ('synthetic' in {r['data_kind'] for r in source}) != ('synthetic' in kinds):raise ValueError('演示预训练权重不能迁入真实数据模型')
            target_groups={r['study_group'] for r in rows}
            if any(r['study_group'] in target_groups for r in source):raise ValueError('源域和目标域的研究分组重叠，存在泄漏')
        splits=split_groups(rows,self.c['seed'],previous.meta['splits'] if previous else None)
        train=[r for r in rows if splits[r['study_group']]=='train'];val=[r for r in rows if splits[r['study_group']]=='validation']
        y=self.codec.labels(train)
        supported=[k for j,k in enumerate(self.codec.outputs) if np.isfinite(y[:,j]).sum()>=3]
        if not supported:raise ValueError('没有指标在训练集拥有至少 3 个标签')
        # Mask sparse heads, including from pretraining, so they never become advertised predictions.
        train=copy.deepcopy(train)
        for r in train:r['outputs']={k:v for k,v in r['outputs'].items() if k in supported}
        base=None;source_history=[]
        if source:
            torch.manual_seed(self.c['seed']);base=Hybrid(self.codec,self.c['width'])
            source_history=fit_one(base,source,self.c,self.c['epochs']);base=copy.deepcopy(base.state_dict())
        histories=[];rng=np.random.default_rng(self.c['seed'])
        # Cluster bootstrap preserves correlated samples within a paper/batch.
        groups=sorted({r['study_group'] for r in train})
        for i in range(self.c['ensemble_size']):
            torch.manual_seed(self.c['seed']+i+1);m=Hybrid(self.codec,self.c['width'])
            if previous:m.load_state_dict(previous.models[i%len(previous.models)].state_dict())
            elif base is not None:
                m.load_state_dict(base)
                # Independent head jitter prevents identical starting ensembles.
                with torch.no_grad():
                    for p in m.head.parameters():p.add_(torch.randn_like(p)*.005)
            picked=rng.choice(groups,len(groups),replace=True)
            boot=[r for g in picked for r in train if r['study_group']==g]
            # Ensure every advertised head receives labels in every member.
            for k in supported:
                if not any(r.get('outputs',{}).get(k) is not None for r in boot):
                    boot.extend(r for r in train if r.get('outputs',{}).get(k) is not None)
            histories.append(fit_one(m,boot,self.c,self.c['epochs'],phases=(source is not None or previous is not None)))
            self.models.append(m)
        self.meta={'supported':supported,'splits':splits,'data_kind':sorted(kinds),'n':len(rows),
          'sample_ids':[r['sample_id'] for r in rows],'fingerprint':digest(rows),'source_count':len(source or []),'histories':histories,'source_history':source_history,
          'training_rows':train,'config_hash':digest(self.c),'transfer':bool(source or previous),
          'note':'集成概率为未校准代理分布估计；不是工程安全保证。'}
        self.meta['validation']=self.evaluate(val)
        if not previous:self.meta['test']=self.evaluate([r for r in rows if splits[r['study_group']]=='test'])
        return self
    def predict(self,rows):
        if not self.models:raise ValueError('请先训练模型')
        s,x=map(torch.from_numpy,self.codec.encode(rows))
        with torch.no_grad():pred=[m(s,x) for m in self.models]
        mu=np.stack([a.numpy() for a,b in pred]);var=np.stack([b.exp().numpy() for a,b in pred])
        scale=np.array([self.c['outputs'][k][0] for k in self.codec.outputs])
        mean=mu.mean(0)*scale;epi=mu.var(0)*scale**2;alea=var.mean(0)*scale**2
        trainflat=self.codec.flat(self.meta['training_rows']);flat=self.codec.flat(rows)
        distance=np.sqrt(((flat[:,None,:]-trainflat[None,:,:])**2).mean(2)).min(1)
        return {'mean':mean,'epistemic':np.sqrt(epi),'aleatoric':np.sqrt(alea),'std':np.sqrt(epi+alea),'members':mu*scale,'distance':distance}
    def evaluate(self,rows):
        if not rows:return {'score':None,'metrics':{}}
        p=self.predict(rows);y=self.codec.labels(rows);metrics={};scores=[]
        for j,k in enumerate(self.codec.outputs):
            good=np.isfinite(y[:,j])
            if k not in self.meta['supported'] or not good.any():continue
            actual=y[good,j]*self.c['outputs'][k][0];err=actual-p['mean'][good,j]
            mae=float(np.abs(err).mean());scores.append(mae/self.c['outputs'][k][0])
            coverage=float((np.abs(err)<=1.96*p['std'][good,j]).mean())
            metrics[k]={'n':int(good.sum()),'mae':mae,'rmse':float(np.sqrt((err**2).mean())),
                        'nominal_95_interval_coverage':coverage,'interval_calibrated':False}
        return {'score':float(np.mean(scores)) if scores else None,'metrics':metrics}
    def save(self,path):
        torch.save({'config':self.c,'meta':self.meta,'weights':[m.state_dict() for m in self.models]},path)
    @classmethod
    def load(cls,path):
        # Load only locally generated checkpoints; never expose this loader to uploads.
        raw=torch.load(path,map_location='cpu',weights_only=False);obj=cls(raw['config']);obj.meta=raw['meta']
        for state in raw['weights']:
            m=Hybrid(obj.codec,obj.c['width']);m.load_state_dict(state);m.eval();obj.models.append(m)
        return obj
