"""Explicit units and editable engineering windows; bounds are examples, not approvals."""
import copy
import json
from pathlib import Path

STAGE = {'voltage_v':[100.,550.], 'negative_voltage_v':[0.,150.],
         'current_a_cm2':[0.001,0.20], 'frequency_hz':[50.,3000.],
         'duty_pct':[5.,80.], 'duration_s':[30.,1200.]}
SALTS = ['Na2SiO3','Na3PO4','KOH','KF','ZrO2','(NaPO3)6','C6H8O7·H2O',
 'EDTA_ZnNa2','H3PO4','HMTA','IP6','K2ZrF6','NH4HF2','Na12Phy','Na2HPO4',
 'Na2SiO3_liquid_glass_37pct','Na2WO4·2H2O','Na3PO4·12H2O','NaAlO2','NaF','NaOH']
# name: [normalization scale, physical lower limit, physical upper limit]
OUTPUTS = {'thickness_um':[60.,0.,300.], 'porosity_pct':[10.,0.,100.],
 'hardness_hv':[1200.,0.,4000.], 'salt_spray_h':[1000.,0.,10000.],
 'adhesion_mpa':[80.,0.,500.], 'thermal_cycles':[100.,0.,10000.],
 'wear_rate_mm3_nm':[1e-5,0.,1.], 'log10_icorr_a_cm2':[8.,-15.,1.],
 'inner_um':[10.,0.,100.], 'transition_um':[40.,0.,150.], 'outer_um':[20.,0.,100.]}
DEFAULT = {'seed':42, 'ensemble_size':5, 'epochs':60, 'width':32,
 'stage_bounds':STAGE, 'chemistry_bounds':{k:[0.,20.] for k in SALTS},
 'design_salts':['Na2SiO3','Na3PO4','KOH','ZrO2'],
 'alloys':['AZ31B','AZ91D','WE43','AZ31','LA141'],
 'families':['silicate','phosphate','silicate_phosphate','aluminate_fluoride',
             'phosphate_fluoride','silicate_fluoride','other'],
 'design_alloys':['AZ31B','AZ91D','WE43'],
 'outputs':OUTPUTS,
 'objectives':{'salt_spray_h':'max','hardness_hv':'max','adhesion_mpa':'max','porosity_pct':'min'},
 'targets':{'thickness_um':[40.,60.],'salt_spray_h':[1000.,None],
            'hardness_hv':[1200.,None], 'adhesion_mpa':[80.,None],
            'thermal_cycles':[100.,None], 'inner_um':[5.,10.],
            'transition_um':[20.,40.], 'outer_um':[10.,20.]},
 'hardware':{'max_power_w_cm2':75.,'max_total_duration_s':2400.,'max_total_salt_g_l':50.},
 'physics':{'weight':0.02,'faraday_enabled':False,'efficiency_upper':1.,
            'molar_mass_g_mol':40.304,'density_g_cm3':3.58,'electrons':2.},
 'active':{'exploration':0.3,'min_pof':0.01,'min_distance':0.02},
 'notice':'设备范围为示例，投实验前须按设备、基体及电解液实际窗口修改。'}

def load_config(path=None):
    return json.loads(Path(path).read_text()) if path else copy.deepcopy(DEFAULT)

def save_config(path,c):
    Path(path).write_text(json.dumps(c,ensure_ascii=False,indent=2))
