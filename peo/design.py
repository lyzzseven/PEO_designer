"""Constrained NSGA-II, Pareto-archive MOPSO and cost-normalized constrained EI."""
import copy
import numpy as np
from scipy.special import ndtr
from .data import Codec,digest

class Space:
    def __init__(self,c):
        self.c=c;self.stage=list(c['stage_bounds']);self.salts=c['design_salts']
        self.bounds=[c['stage_bounds'][k] for _ in range(3) for k in self.stage]+[c['chemistry_bounds'][k] for k in self.salts]
        self.dim=len(self.bounds)+1
    def decode(self,v):
        rows=[]
        for x in np.clip(v,0,1):
            values=[a+u*(b-a) for u,(a,b) in zip(x,self.bounds)];n=len(self.stage)
            stages=[dict(zip(self.stage,map(float,values[t*n:(t+1)*n]))) for t in range(3)]
            chem={k:0. for k in self.c['chemistry_bounds']};chem.update(dict(zip(self.salts,map(float,values[3*n:]))))
            alloy=self.c['design_alloys'][min(int(x[-1]*len(self.c['design_alloys'])),len(self.c['design_alloys'])-1)]
            r={'alloy':alloy,'electrolyte_family':'silicate_phosphate','stages':stages,'chemistry_g_l':chem,'study_group':'proposed','data_kind':'experimental','outputs':{}}
            r['sample_id']='proposal-'+digest(r)[:12];rows.append(r)
        return rows
    def encode(self,rows):
        result=[]
        for r in rows:
            if len(r['stages'])!=3 or r['alloy'] not in self.c['design_alloys']:continue
            raw=[s.get(k) for s in r['stages'] for k in self.stage]+[r.get('chemistry_g_l',{}).get(k) for k in self.salts]
            if any(x is None for x in raw):continue
            x=[(v-a)/(b-a) for v,(a,b) in zip(raw,self.bounds)]
            x.append((self.c['design_alloys'].index(r['alloy'])+.5)/len(self.c['design_alloys']))
            result.append(x)
        return np.clip(np.array(result).reshape(-1,self.dim),0,1)
    def hard_violation(self,rows):
        result=[];h=self.c['hardware']
        for r in rows:
            violation=0.
            for s in r['stages']:
                for k,(a,b) in self.c['stage_bounds'].items():
                    v=s.get(k)
                    if v is None:violation+=1
                    else:violation+=max(0,(a-v)/(b-a),(v-b)/(b-a))
                power=s.get('voltage_v',0)*s.get('current_a_cm2',0)
                violation+=max(0,power/h['max_power_w_cm2']-1)
            violation+=max(0,sum(s.get('duration_s',0) for s in r['stages'])/h['max_total_duration_s']-1)
            violation+=max(0,sum(r['chemistry_g_l'].values())/h['max_total_salt_g_l']-1)
            result.append(violation)
        return np.array(result)


def fronts(f,violation=None):
    n=len(f);v=np.zeros(n) if violation is None else violation
    dominates=[[] for _ in range(n)];counts=np.zeros(n,int)
    for i in range(n):
        for j in range(i+1,n):
            if v[i]<v[j]-1e-12:a,b=i,j
            elif v[j]<v[i]-1e-12:a,b=j,i
            elif np.all(f[i]<=f[j]) and np.any(f[i]<f[j]):a,b=i,j
            elif np.all(f[j]<=f[i]) and np.any(f[j]<f[i]):a,b=j,i
            else:continue
            dominates[a].append(b);counts[b]+=1
    result=[];current=list(np.flatnonzero(counts==0))
    while current:
        result.append(np.array(current));next_=[]
        for i in current:
            for j in dominates[i]:
                counts[j]-=1
                if counts[j]==0:next_.append(j)
        current=next_
    return result


def crowding(f):
    d=np.zeros(len(f))
    if len(f)<=2:return np.full(len(f),np.inf)
    for j in range(f.shape[1]):
        order=np.argsort(f[:,j]);span=np.ptp(f[:,j])
        if span<1e-12:continue
        d[order[[0,-1]]]=np.inf
        d[order[1:-1]]+=(f[order[2:],j]-f[order[:-2],j])/span
    return d


def select(f,v,n):
    indices=[]
    for front in fronts(f,v):
        if len(indices)+len(front)<=n:indices.extend(front)
        else:
            indices.extend(front[np.argsort(-crowding(f[front]))[:n-len(indices)]]);break
    return np.array(indices)


class Designer:
    def __init__(self,model):self.model=model;self.c=model.c;self.space=Space(self.c);self.keys=model.codec.outputs
    def setup(self,objectives=None,targets=None):
        supported=self.model.meta['supported']
        objectives=objectives or {k:v for k,v in self.c['objectives'].items() if k in supported}
        if not objectives:objectives={'thickness_um':'max'}
        if any(k not in supported for k in objectives):raise ValueError('优化目标包含尚未训练的指标')
        if any(v not in ['max','min'] for v in objectives.values()):raise ValueError('优化方向只能为 max/min')
        targets=targets if targets is not None else {k:v for k,v in self.c['targets'].items() if k in supported}
        if any(k not in supported for k in targets):raise ValueError('反向设计要求了缺少训练标签的指标')
        for k,(lo,hi) in targets.items():
            if lo is not None and hi is not None and lo>hi:raise ValueError('目标下限不能大于上限')
        return objectives,targets
    def evaluate(self,x,objectives,targets):
        rows=self.space.decode(x);p=self.model.predict(rows)
        f=np.stack([p['mean'][:,self.keys.index(k)]/self.c['outputs'][k][0]*(-1 if direction=='max' else 1) for k,direction in objectives.items()],1)
        hard=self.space.hard_violation(rows);violation=hard.copy()
        # Marginal Gaussian probabilities with explicit independence approximation.
        pof=np.ones(len(rows))
        ranges={k:[lo,hi] for k,(_,lo,hi) in self.c['outputs'].items() if k in self.model.meta['supported']}
        for k,(lo,hi) in targets.items():
            phy=ranges[k];ranges[k]=[max(phy[0],lo) if lo is not None else phy[0],min(phy[1],hi) if hi is not None else phy[1]]
        for k,(lo,hi) in ranges.items():
            j=self.keys.index(k);mu=p['mean'][:,j];std=np.maximum(p['std'][:,j],1e-12)
            prob=ndtr((hi-mu)/std)-ndtr((lo-mu)/std);pof*=np.clip(prob,0,1)
            scale=self.c['outputs'][k][0]
            violation+=np.maximum(0,lo-mu)/scale+np.maximum(0,mu-hi)/scale
        pof[hard>1e-10]=0
        return rows,p,f,violation,pof,hard
    def optimize(self,objectives=None,targets=None,population=48,generations=12,swarm_steps=10,seeds=None):
        objectives,targets=self.setup(objectives,targets)
        if not 8<=population<=256 or not 1<=generations<=100 or not 0<=swarm_steps<=100:raise ValueError('搜索规模超限')
        rng=np.random.default_rng(self.c['seed']);x=rng.random((population,self.space.dim))
        if seeds is not None and len(seeds):x[:min(len(seeds),population)]=seeds[:population]
        trace=[]
        for gen in range(generations):
            _,_,f,v,_,_=self.evaluate(x,objectives,targets)
            rank=np.zeros(len(x));crowd=np.zeros(len(x))
            for rankno,fr in enumerate(fronts(f,v)):rank[fr]=rankno;crowd[fr]=crowding(f[fr])
            parents=[]
            for _ in range(population):
                a,b=rng.integers(0,population,2);parents.append(a if (rank[a],-crowd[a])<(rank[b],-crowd[b]) else b)
            a=x[parents];b=a[rng.permutation(population)];u=rng.random(a.shape);eta=15
            beta=np.where(u<=.5,(2*u)**(1/(eta+1)),(1/(2*(1-u)))**(1/(eta+1)))
            child=.5*((1+beta)*a+(1-beta)*b);child=np.clip(child,0,1)
            # Polynomial mutation with bounded variables.
            u=rng.random(child.shape);delta1=child;delta2=1-child;eta=20
            delta=np.where(u<.5,(2*u+(1-2*u)*(1-delta1)**(eta+1))**(1/(eta+1))-1,
                           1-(2*(1-u)+2*(u-.5)*(1-delta2)**(eta+1))**(1/(eta+1)))
            child=np.clip(child+np.where(rng.random(child.shape)<1/self.space.dim,delta,0),0,1)
            combined=np.concatenate([x,child]);_,_,f,v,_,_=self.evaluate(combined,objectives,targets)
            x=combined[select(f,v,population)];trace.append({'generation':gen,'min_violation':float(v.min())})
        # MOPSO starts from the NSGA-II population, uses nondominated external leaders.
        velocity=np.zeros_like(x);personal=x.copy();archive=x.copy()
        for step in range(swarm_steps):
            _,_,af,av,_,_=self.evaluate(archive,objectives,targets);fr=fronts(af,av)[0]
            leaders=archive[fr];leader=leaders[rng.integers(0,len(leaders),len(x))]
            velocity=.5*velocity+1.5*rng.random(x.shape)*(personal-x)+1.5*rng.random(x.shape)*(leader-x)
            x=np.clip(x+np.clip(velocity,-.15,.15),0,1)
            _,_,f,v,_,_=self.evaluate(x,objectives,targets);_,_,pf,pv,_,_=self.evaluate(personal,objectives,targets)
            better=(v<pv-1e-12)|((np.abs(v-pv)<1e-12)&np.all(f<=pf,1)&np.any(f<pf,1));personal[better]=x[better]
            archive=np.unique(np.concatenate([archive,x]),axis=0)
            _,_,af,av,_,_=self.evaluate(archive,objectives,targets);archive=archive[select(af,av,population)]
        rows,p,f,v,pof,hard=self.evaluate(archive,objectives,targets)
        hardware_indices=np.flatnonzero(hard<=1e-10)
        feasible=np.flatnonzero((v<=1e-8)&(hard<=1e-10))
        indices=feasible[fronts(f[feasible])[0]] if len(feasible) else hardware_indices[np.argsort(v[hardware_indices])[:min(12,len(hardware_indices))]]
        result=[]
        for i in indices:
            result.append(self.result(rows[i],p,i,float(pof[i]),float(v[i]),bool(hard[i]<=1e-10)))
        return {'candidates':result,'trace':trace,'objectives':objectives,'targets':targets,
          'status':'predicted_feasible_pareto' if len(feasible) else 'feasibility_restoration',
          'unavailable_requirements':[k for k in self.c['targets'] if k not in self.model.meta['supported']],
          'probability_assumption':'各指标边缘正态分布与指标间独立近似；未校准',
          'synthetic':'synthetic' in self.model.meta['data_kind']}
    def result(self,row,p,i,pof,violation,hardware_ok):
        pred={k:{'mean':float(p['mean'][i,j]),'epistemic_std':float(p['epistemic'][i,j]),'aleatoric_std':float(p['aleatoric'][i,j]),'std':float(p['std'][i,j])} for j,k in enumerate(self.keys) if k in self.model.meta['supported']}
        return {'process':row,'prediction':pred,'pof':pof,'violation':violation,'hardware_ok':hardware_ok,
                'training_distance':float(p['distance'][i]),'extrapolation_warning':bool(p['distance'][i]>.25)}
    def recommend(self,observed,pending=None,batch=5,pool=512,targets=None,objectives=None):
        if not 1<=batch<=30 or not 32<=pool<=5000:raise ValueError('推荐批次或池大小超限')
        objectives,targets=self.setup(objectives,targets);rng=np.random.default_rng(self.c['seed']+len(observed))
        x=rng.random((pool,self.space.dim));rows,p,f,v,pof,hard=self.evaluate(x,objectives,targets)
        codec=self.model.codec;scales=np.array([self.c['outputs'][k][0] for k in self.keys])
        # A single positive-weight scalarization makes EI computable without claiming EHVI.
        weight=rng.dirichlet(np.ones(len(objectives)));indices=[self.keys.index(k) for k in objectives]
        signs=np.array([1 if d=='max' else -1 for d in objectives.values()])
        mu=((p['mean'][:,indices]/scales[indices])*signs*weight).sum(1)
        members=((p['members'][:,:,indices]/scales[indices])*signs*weight).sum(2)
        alea=((p['aleatoric'][:,indices]/scales[indices]*weight)**2).sum(1)
        sigma=np.sqrt(members.var(0)+alea).clip(1e-9)
        feasible_observed=[]
        for r in observed:
            values=r.get('outputs',{})
            if not all(k in values and values[k] is not None for k in set(objectives)|set(targets)):continue
            if any((lo is not None and values[k]<lo) or (hi is not None and values[k]>hi) for k,(lo,hi) in targets.items()):continue
            feasible_observed.append(sum(values[k]/self.c['outputs'][k][0]*signs[j]*weight[j] for j,k in enumerate(objectives)))
        restoration=not feasible_observed
        best=max(feasible_observed) if feasible_observed else float(mu.max())
        z=(mu-best)/sigma;ei=(mu-best)*ndtr(z)+sigma*np.exp(-z*z/2)/np.sqrt(2*np.pi)
        info=np.mean(p['epistemic'][:,indices]/scales[indices],1)
        info=info/max(float(info.max()),1e-9)
        durations=np.array([sum(s['duration_s'] for s in r['stages']) for r in rows]);cost=1+durations/600
        acquisition=pof*((np.ones(pool) if restoration else ei)+self.c['active']['exploration']*info)/cost
        acquisition[hard>1e-10]=0
        existing=codec.flat(observed+(pending or []));candidate_flat=codec.flat(rows)
        distances=np.sqrt(((candidate_flat[:,None,:]-existing[None,:,:])**2).mean(2)).min(1) if len(existing) else np.ones(pool)
        acquisition[distances<self.c['active']['min_distance']]=0
        chosen=[]
        for _ in range(batch):
            valid=(pof>=self.c['active']['min_pof'])&(acquisition>0)
            if not valid.any():break
            i=int(np.argmax(np.where(valid,acquisition,-np.inf)));item=self.result(rows[i],p,i,float(pof[i]),float(v[i]),True)
            item.update(acquisition=float(acquisition[i]),expected_improvement=float(ei[i]),information_score=float(info[i]),estimated_cost=float(cost[i]))
            chosen.append(item)
            d=np.sqrt(((candidate_flat-candidate_flat[i])**2).mean(1))
            acquisition*=np.minimum(1,d/.12);acquisition[d<self.c['active']['min_distance']]=0
        return {'candidates':chosen,'mode':'feasibility_restoration' if restoration else 'constrained_expected_improvement',
         'formula':'PoF × (EI + λ × normalized epistemic uncertainty) / estimated cost; batch diversity penalty',
         'unavailable_requirements':[k for k in self.c['targets'] if k not in self.model.meta['supported']],
         'probability_assumption':'边缘高斯及指标独立近似，尚未校准；推荐不等于实验验证',
         'synthetic':'synthetic' in self.model.meta['data_kind']}
