import copy
import json
import numpy as np
import pytest
from peo.config import load_config
from peo.data import Codec,make_demo,split_groups,import_literature,validate
from peo.model import Ensemble
from peo.design import fronts,crowding,Designer,Space
from peo.store import Store
from peo.workflow import Workflow
from peo.diffusion import ProcessDDPM
from peo.physics import faraday_um,pilling_bedworth,fick_second_residual

@pytest.fixture
def c():
    c=load_config();c.update(epochs=3,ensemble_size=2,width=16);return c

@pytest.fixture
def rows(c):return make_demo(c,n=60)

@pytest.fixture
def model(c,rows):return Ensemble(c).train(rows)

def test_group_isolation_and_incremental_assignment(rows):
    m=split_groups(rows);assert set(m.values())=={'train','validation','test'}
    r=copy.deepcopy(rows[0]);r['study_group']='new-batch'
    updated=split_groups(rows+[r],previous=m)
    assert all(updated[g]==v for g,v in m.items());assert updated['new-batch']=='train'

def test_missing_values_are_explicit_not_generated(c):
    r={'sample_id':'partial','study_group':'s','data_kind':'experimental','alloy':'AZ31B','stages':[{'duration_s':900}], 'outputs':{'thickness_um':30}}
    validate([r],c);codec=Codec(c);seq,static=codec.encode([r]);j=codec.stage.index('duration_s')
    assert seq[0,0,j+len(codec.stage)]==1
    assert seq[0,0,len(codec.stage)]==0
    assert list(seq[0,:,-1])==[1,0,0]
    labels=codec.labels([r]);assert np.isfinite(labels).sum()==1

def test_known_pareto_front_and_constraint_dominance():
    f=np.array([[1,3],[2,2],[3,1],[4,4]])
    assert set(fronts(f)[0])=={0,1,2}
    assert list(fronts(f,np.array([1,1,1,0]))[0])==[3]
    assert np.isinf(crowding(f[:3])).sum()>=2

def test_real_adapter_preserves_labels_and_missing(c):
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]
    rows=import_literature(root);validate(rows,c)
    assert len(rows)==55
    assert all(set(r['outputs'])=={'thickness_um'} for r in rows)
    assert all(len(r['stages'])==1 for r in rows)
    assert any('current_a_cm2' not in r['stages'][0] for r in rows)
    assert all(r['provenance']['doi'] for r in rows)

def test_cannot_mix_synthetic_and_real(c,rows):
    rows[0]['data_kind']='experimental'
    with pytest.raises(ValueError,match='混合'):Ensemble(c).train(rows)

def test_support_checkpoint_and_decomposition(c,rows,tmp_path):
    for r in rows:r['outputs']={'thickness_um':r['outputs']['thickness_um']}
    m=Ensemble(c).train(rows);assert m.meta['supported']==['thickness_um']
    p=m.predict(rows[:2]);assert np.isfinite(p['mean']).all()
    np.testing.assert_allclose(p['std']**2,p['epistemic']**2+p['aleatoric']**2,rtol=1e-6)
    path=tmp_path/'local.pt';m.save(path);np.testing.assert_allclose(Ensemble.load(path).predict(rows[:2])['mean'],p['mean'])
    with pytest.raises(ValueError,match='缺少训练标签'):Designer(m).optimize(targets={'hardness_hv':[1200,None]},population=8,generations=1,swarm_steps=0)

def test_transfer_phases_and_source_leak(c,rows):
    source=make_demo(c,n=36,seed=11,domain='source')
    m=Ensemble(c).train(rows,source=source)
    assert m.meta['transfer']
    assert {h['phase'] for h in m.meta['histories'][0]}=={'attention','lstm','all'}
    source[0]['study_group']=rows[0]['study_group']
    with pytest.raises(ValueError,match='重叠'):Ensemble(c).train(rows,source=source)

def test_hard_constraint_filter_and_unknown_targets(model):
    designer=Designer(model)
    result=designer.optimize(population=8,generations=1,swarm_steps=1,targets={})
    assert all(r['hardware_ok'] for r in result['candidates'])
    c=copy.deepcopy(model.c);c['hardware']['max_total_duration_s']=1
    model.c=c;result=Designer(model).optimize(population=8,generations=1,swarm_steps=0)
    assert result['candidates']==[]

def test_proposal_feedback_transaction_and_duplicate(c,rows,tmp_path):
    db=Store(tmp_path/'test.sqlite',c);db.add('demo',rows)
    r=copy.deepcopy(rows[0]);r.update(sample_id='pending-1',study_group='proposed',outputs={})
    db.propose('demo',{'mode':'test','candidates':[{'process':r}]})
    with pytest.raises(ValueError):db.feedback('demo','pending-1',{'thickness_um':-2},'batch-new','test')
    assert len(db.pending('demo'))==1
    result=db.feedback('demo','pending-1',{'thickness_um':45},'batch-new','test')
    assert result['data_kind']=='synthetic';assert len(db.rows('demo'))==len(rows)+1
    with pytest.raises(ValueError,match='已经回流'):db.feedback('demo','pending-1',{'thickness_um':46},'batch-new','test')

def test_ddpm_requires_real_stages_and_generates_bounds(c,rows):
    ddpm=ProcessDDPM(c,steps=8).fit(rows,epochs=2)
    seeds=ddpm.sample({'thickness_um':50},n=4)
    assert seeds.shape==(4,Space(c).dim);assert ((0<=seeds)&(seeds<=1)).all()
    with pytest.raises(ValueError,match='20'):ProcessDDPM(c).fit(rows[:3],epochs=2)

def test_physical_relations_units():
    assert 0<faraday_um(.01,600)<100
    assert pilling_bedworth(40.304,3.58,24.305,1.738)<1
    assert fick_second_residual(2,4,.5)==0

def test_evolution_keeps_heldout_and_versions(c,rows,tmp_path):
    w=Workflow(tmp_path);from peo.config import save_config
    save_config(w.config_path,c);w.c=c;w.store.c=c;w.store.add('demo',rows)
    initial=w.train('demo');old=w.model('demo');splits=old.meta['splits'].copy()
    extra=copy.deepcopy(rows[0]);extra.update(sample_id='new-measured',study_group='new-experimental-batch')
    w.store.add('demo',[extra]);report=w.train('demo',evolve=True)
    assert len(w.store.versions('demo'))==2
    assert all(report['splits'][g]==v for g,v in splits.items())
    assert report['splits']['new-experimental-batch']=='train'
    assert 'test' not in report
    assert isinstance(report['promoted'],bool)
