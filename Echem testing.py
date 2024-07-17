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
from time import time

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

# S107 =Sequence(Config, 107)

# S109 =Sequence(Config, 109)
# S110 =Sequence(Config, 110)

# axs=S107.plot()
# S109.plot(axes=axs, by_index = False)
# #S110.plot(axes=axs, by_index = False)

#%%


# S4 = Sequence(Config, 4, name = '4: Initial')
# S5 = Sequence(Config, 5)
# reg = S4.regions[-1]
# reg += S5.regions[0]
# S4.regions[-1] = reg
# S8 = Sequence(Config, 8, name='DP 1')
# S8.regions = S8.regions[:-1]
# S8.region_names = S8.region_names[:-1]

# S16 = Sequence(Config, 16, 'high up')
# S16.apply_to_all(linbkg, endpoint_widths = 10)
# S16.normalize_to_region('Cu2p_fast')

# S17 = Sequence(Config, 17, 'high up, cont.')
# S17.apply_to_all(linbkg, endpoint_widths = 10)
# S17.normalize_to_region('Cu2p_fast')

# S18 = Sequence(Config, 18, 'back to Dp 1')
# S18.apply_to_all(linbkg, endpoint_widths = 10)
# S18.normalize_to_region('Cu2p_fast')

# S19 = Sequence(Config, 19, 'back to Dp 1')
# S19.apply_to_all(linbkg, endpoint_widths = 10)
# S19.normalize_to_region('Cu2p_fast')

# S20 = Sequence(Config, 20, 'back to Dp 1')
# S20.apply_to_all(linbkg, endpoint_widths = 10)
# S20.normalize_to_region('Cu2p_fast')

# seqs = [S16, S17, S18, S19, S20]

# sg = SequenceGroup(Config, [S4, S8])
# sg.apply_to_all(linbkg, endpoint_widths = 10)
# sg.normalize_to_region('Cu2p')
# axes = sg.plot(colormap='tableau')
# for seq in seqs:
#     for i in range(3):
#         n = seq.name
#         seq.regions[i].plot(axes=axes[i+4], label=n)
# plt.suptitle('First Dp vs Initial')
# plt.tight_layout()

# # %% Plot Sweeps
# SG = SequenceGroup(Config, [67, 68, 69])
# SG.sequences[-1].plot_sweeps(sweep_list=[0, 1, 2])
#%%

potentials = np.array([-399, -700, -900, -1000, -1100, -1200, -1250, -1350]) * 1e-3
seqs =                [  86,   88,   91,    93,    94,    98, 99, 100]

o1s_bg = {
    #'constant': {'value': 0, 'fix': True, 'min':0, 'max': 1},
    #'linear':   {'value': 0, 'fix': True, 'min':0, 'max': 1},
    #'shirley':  {'value': 0, 'fix': False, 'min':0, 'max': 1}
}
imax = 200e4
o1s_peaks = [
    poleval.fitter.PeakDefinition(peakname='Gas',fittype='Pseudo Voigt', parameters={'amplitude': poleval.fitter.Parameter(value=20000),
                                                                                     'center':    poleval.fitter.Parameter(value=536, min=535,max=538),
                                                                                     'l_fwhm': poleval.fitter.Parameter(value=0.2, fix=True, dependencetype='Common')}).to_dict(),
    poleval.fitter.PeakDefinition(peakname='Shoulder',fittype='Pseudo Voigt', parameters={'amplitude': poleval.fitter.Parameter(value=20000),
                                                                                     'center':    poleval.fitter.Parameter(value=532.4, min=531.5,max=533.5),
                                                                                     'l_fwhm': poleval.fitter.Parameter(value=0.2, fix=True, dependencetype='Common')}).to_dict(),
    poleval.fitter.PeakDefinition(peakname='Surface',fittype='Pseudo Voigt', parameters={'amplitude': poleval.fitter.Parameter(value=20000),
                                                                                     'center':    poleval.fitter.Parameter(value=534, min=535,max=530),
                                                                                     'l_fwhm': poleval.fitter.Parameter(value=0.2, fix=True, dependencetype='Common')}).to_dict()
]

na1s_bg = {
    #'constant': {'value': 0, 'fix': True, 'min':0, 'max': 1},
    #'linear':   {'value': 0, 'fix': True, 'min':0, 'max': 1},
    #'shirley':  {'value': 0, 'fix': False, 'min':0, 'max': 1}
}
na1s_peaks = [
        poleval.fitter.PeakDefinition(peakname='Liquid',fittype='Pseudo Voigt', parameters={'amplitude': poleval.fitter.Parameter(value=20000),
                                                                                 'center':    poleval.fitter.Parameter(value=1072, min=1070,max=1074),
                                                                                 'l_fwhm': poleval.fitter.Parameter(value=0.35, fix=True, dependencetype='Common')}).to_dict()
]
peaks = {'Na1s': na1s_peaks, 'O1s': o1s_peaks}
bgs = {'Na1s': na1s_bg, 'O1s': o1s_bg}

cls = ['O1s', 'Na1s']
crop = {'O1s': [538.5, 530], 'Na1s': [1076, 1068]}
for cl in cls:
    regs = [Sequence(Config, seq).get_region(cl) for seq in seqs]
    
    for reg in regs:
        reg.crop_region(*crop[cl], changesource=True)
        linbkg(reg, endpoint_widths = 3)
        reg.add_column('for_fit', reg.get_data('final'), overwrite=True)


    gf = GlobalFit(regs, peaks[cl], bgs[cl], y_data='for_fit')
    t0 = time()
    fobs = gf.fit()
    res = gf.result
    print(f'fit took {time()-t0}s.')
    #print(fit_report(res, show_correl=False))
    
    
    # Plotting
    fig, axs = plt.subplots(len(regs) if len(regs)>1 else 2)
    axs=axs.flatten()
    for fit, reg,ax  in zip(fobs, regs, axs):
        fx, fy = fit.get_virtual_fitline(usebg=True)
        x, y = (reg.get_data('energy'), reg.get_data('for_fit'))
        ax.scatter(x, y, marker='.')
        ax.plot(fx, fy)
        for peak in fit.get_peaks():
            peak_y = peak.get_virtual_data()[1]
            ax.fill_between(fx, peak_y)
        ax.invert_xaxis()
    plt.tight_layout()
    plt.figure()
    cs = np.array([fob.get_peaks()[0].get_parameters('center') for fob in fobs])
    plt.plot(potentials, -(cs - cs[0]) - 400e-3, label='observed')
    plt.plot(potentials, potentials, '--', label='1to1')
    if cl == 'O1s':
        cs_h2o = np.array([fob.get_peaks()[2].get_parameters('center') for fob in fobs])
        plt.plot(potentials, -(cs_h2o - cs_h2o[0]) - 400e-3, label='observed_surf')
    plt.ylabel('BE Shift [eV] - 400mV')
    plt.xlabel('Potential [eV]')
    plt.legend()
    plt.tight_layout()