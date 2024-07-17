# -*- coding: utf-8 -*-
"""
Created on Wed Nov  8 16:34:35 2023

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
from IPython.display import display, HTML
display(HTML("<style>.container { width:100% !important; }</style>"))
from scipy.interpolate import interp1d

# %% 
experiment_data= {
        'datadir': '\\\\VGS-PC\\Scienta Data\\Data\\2023-11-01 NiGa',                   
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

# %% 
S1 = Sequence(Config, 1, name = '1: TestSequence')
S2 = Sequence(Config, 2, name = '2: TestSequence')

sg = SequenceGroup(Config, [S1, S2])
sg.normalize_to_region('Ni2p')
sg.normalize_to_region('Si1s')

S1.plot()