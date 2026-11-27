"""Conditional tabular DDPM for staged process paths, not an SEM image generator."""
import numpy as np
import torch
from torch import nn
from .design import Space

class Denoiser(nn.Module):
    def __init__(self,dim,cond):
        super().__init__();self.net=nn.Sequential(nn.Linear(dim+2*cond+2,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,dim))
    def forward(self,x,t,c,mask):
        return self.net(torch.cat([x,c,mask,torch.sin(t[:,None]*np.pi),torch.cos(t[:,None]*np.pi)],1))

class ProcessDDPM:
    def __init__(self,c,steps=40):
        self.c=c;self.steps=steps;self.keys=list(c['outputs']);self.space=Space(c)
        self.model=Denoiser(self.space.dim,len(self.keys));self.beta=torch.linspace(.0001,.18,steps)
        self.alpha=1-self.beta;self.bar=self.alpha.cumprod(0)
    def fit(self,rows,epochs=120):
        valid=[];vectors=[]
        for r in rows:
            x=self.space.encode([r])
            if len(x):valid.append(r);vectors.append(x[0])
        if len(valid)<20:raise ValueError('DDPM 至少需要 20 条具有完整三阶段工艺的训练样本；现有静态文献不能伪装成时序')
        torch.manual_seed(self.c['seed']);self.model=Denoiser(self.space.dim,len(self.keys))
        x=torch.tensor(np.array(vectors)*2-1,dtype=torch.float32);cond=torch.zeros(len(valid),len(self.keys));mask=torch.zeros_like(cond)
        for i,r in enumerate(valid):
            for j,k in enumerate(self.keys):
                v=r.get('outputs',{}).get(k)
                if v is not None:cond[i,j]=v/self.c['outputs'][k][0];mask[i,j]=1
        self.supported=[k for j,k in enumerate(self.keys) if mask[:,j].sum()>=3]
        opt=torch.optim.Adam(self.model.parameters(),lr=1e-3);self.history=[]
        for _ in range(epochs):
            t=torch.randint(0,self.steps,(len(x),));eps=torch.randn_like(x)
            noisy=self.bar[t,None].sqrt()*x+(1-self.bar[t,None]).sqrt()*eps
            # Random condition masking allows partially specified target windows at inference.
            keep=mask*(torch.rand_like(mask)>.2)
            loss=(self.model(noisy,t.float()/self.steps,cond*keep,keep)-eps).square().mean()
            opt.zero_grad();loss.backward();opt.step();self.history.append(float(loss.detach()))
        self.model.eval();return self
    def sample(self,target,n=48):
        if not hasattr(self,'supported'):raise ValueError('DDPM 尚未训练')
        if any(k not in self.supported for k in target):raise ValueError('DDPM 条件含未训练指标')
        cond=torch.zeros(n,len(self.keys));mask=torch.zeros_like(cond)
        for k,v in target.items():j=self.keys.index(k);cond[:,j]=v/self.c['outputs'][k][0];mask[:,j]=1
        gen=torch.Generator().manual_seed(self.c['seed']+7);x=torch.randn(n,self.space.dim,generator=gen)
        with torch.no_grad():
            for t in reversed(range(self.steps)):
                eps=self.model(x,torch.full((n,),t/self.steps),cond,mask)
                mean=(x-self.beta[t]*eps/(1-self.bar[t]).sqrt())/self.alpha[t].sqrt()
                posterior=self.beta[t]*(1-self.bar[t-1])/(1-self.bar[t]) if t>0 else 0
                x=mean+(posterior**.5)*torch.randn(x.shape,generator=gen) if t>0 else mean
                x=x.clamp(-3,3)
        return ((x.numpy()+1)/2).clip(0,1)
    def save(self,path):torch.save({'config':self.c,'steps':self.steps,'weights':self.model.state_dict(),'supported':self.supported,'history':self.history},path)
    @classmethod
    def load(cls,path):
        raw=torch.load(path,map_location='cpu',weights_only=False);obj=cls(raw['config'],raw['steps']);obj.model.load_state_dict(raw['weights']);obj.model.eval();obj.supported=raw['supported'];obj.history=raw['history'];return obj
