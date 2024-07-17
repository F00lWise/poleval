# -*- coding: utf-8 -*-
"""
Created on Fri Nov 10 19:14:44 2023

@author: Polaris Analysis
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Nov  9 19:33:44 2023

@author: Polaris Analysis
"""

import poleval
from poleval import ExperimentConfig, Region, Sequence, SequenceGroup, make_region_modifier, Plotter
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd 
import scipy as sc
import specqp
from specqp.globalfitter import GlobalFit

from warnings import simplefilter 
simplefilter(action="ignore", category=pd.errors.PerformanceWarning)
#%matplotlib inline
from IPython.display import display, HTML
display(HTML("<style>.container { width:100% !important; }</style>"))
from scipy.interpolate import interp1d

experiment_data= {
        'datadir': '\\\\VGS-PC\\Scienta Data\\Data\\2023-11-08 Echem',                   
        'prefix': '',   
        'normalize_by_sweeps': True,
        'normalize_by_dwell_time': True,
        'photon_energy' : 5496.4,    
        'pressure' : 30,      
        'binding': True,
        'energy_shift': 0,
    
        'T_calib_setpoints' : [100, 200, 300, 400], 
        'T_calib_measured_points' : [22, 48, 67, 82]
        }
Config = ExperimentConfig(config_dict=experiment_data)
linbkg = poleval.mod_region(poleval.utilities.subtract_linear_bg)

shirleybkg = poleval.processing.mod_region(poleval.utilities.shirley_bkg)





#%%

import lmfit

mod_Cu = lmfit.models.SkewedVoigtModel(prefix='SVoigt_') + lmfit.models.LinearModel(prefix='linear_')
mod_Cu.set_param_hint('linear_intercept', value = 30000)
mod_Cu.set_param_hint('SVoigt_center', value=933)
mod_Cu.set_param_hint('SVoigt_amplitude', value=300000)

Config.add_fit_info('Cu2p', mod_Cu)

mod_K = lmfit.models.SkewedVoigtModel(prefix='SVoigt_') + lmfit.models.LinearModel(prefix='linear_')
mod_K.set_param_hint('linear_intercept', value = 1500)
mod_K.set_param_hint('SVoigt_center', value=3607)
mod_K.set_param_hint('SVoigt_amplitude', value=5000)

Config.add_fit_info('K1s', mod_K)

mod_O = lmfit.models.SkewedVoigtModel(prefix='liquid_') +\
        lmfit.models.SkewedVoigtModel(prefix='gas_') +\
        lmfit.models.SkewedVoigtModel(prefix='oh_') +\
        lmfit.models.LinearModel(prefix='linear_')
mod_O.set_param_hint('linear_intercept', value = 0)
mod_O.set_param_hint('liquid_center', value=533.5, min=531.5, max=534.5)
mod_O.set_param_hint('liquid_amplitude', value=100000)
mod_O.set_param_hint('oh_center', value=530.5, min=529, max=532)
mod_O.set_param_hint('oh_amplitude', value=20000, min=0)

mod_O.set_param_hint('gas_center', value=535.6, min=534.5,max=537)
mod_O.set_param_hint('gas_amplitude', value=30000)

Config.add_fit_info('O1s', mod_O)

#%%

S107 = Sequence(Config, 107, name = 'No Potential')

#S107.plot()
#S22.plot()

reg = S107.get_region('O1s')
reg.plot()

#%%
#par = mod.make_params()

x = reg.get_data('energy')

res = reg.fit()

plt.plot(x,res.best_fit)
print(res.best_values)

#%%
#regname = S22.region_name_lookup('Cu')


