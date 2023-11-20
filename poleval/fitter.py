# -*- coding: utf-8 -*-

import specqp
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import warnings
import copy
#from .processing import mod_region
#import .poleval
from dataclasses import dataclass, asdict
import lmfit

#%%

@dataclass
class Parameter:
    """
    Just a nice container to contain parameter values
    """
    value: float
    fix: bool
    min: float
    max: float
    dependencetype: str # 'Independent' or 'Common'
    dependencebase: None
    
    def __init__(self, value, fix=False, min=0, max=None, dependencetype='Independent', dependencebase=None):
        if not dependencetype in ['Independent', 'Common', 'Dependent +','Dependent *']:
            raise ValueError('Unknown dependency type.')
            
        self.value=value
        self.fix=fix
        self.min=min
        self.max=max
        self.dependencetype=dependencetype
        self.dependencebase=dependencebase
    
    def to_dict(self):
        return asdict(self)
    
@dataclass
class PeakDefinition:
    """
    Simply a dataclass to contain all parameters for one peak, setting defaults where not specified.
    """
    peakname:str
    fittype:str
    parameters:dict


    def __init__(self, peakname, fittype, parameters = None):
        
        peak_types = {
            "Gauss": ["amplitude", "center", "fwhm"],
            "Lorentz": ["amplitude", "center", "fwhm"],
            "Pseudo Voigt": ["amplitude", "center", "g_fwhm", "l_fwhm"],
            "Doniach-Sunjic": ["amplitude", "center", "g_fwhm", "l_fwhm"],
            "Doniach-Sunjic2": ["amplitude", "center", "g_fwhm", "l_fwhm", 'asymmetry']
            }
        
        default_parameters = {
            'amplitude':    Parameter(value=None, fix=False, min=0, max=None, dependencetype='Independent', dependencebase=None),
            'center':       Parameter(value=None, fix=False, min=None, max=None, dependencetype='Independent', dependencebase=None),
            'g_fwhm':       Parameter(value=0.3, fix=False, min=0, max=2, dependencetype='Common', dependencebase=None),
            'l_fwhm':       Parameter(value=0.3, fix=False, min=0, max=2, dependencetype='Common', dependencebase=None),
            'asymmetry':       Parameter(value=0, fix=False, min=0, max=2, dependencetype='Independent', dependencebase=None)
            }
        
        # Assert Valid peak type
        if not fittype in peak_types.keys():
            raise ValueError(f'Unknown Peak Type: {fittype}. Valid are only: {peak_types.keys()}')
            
        # If no parameters are given, define a sensible default
        parname_list = peak_types[fittype]
        if parameters is None:
            parameters = {}
            for parname in parname_list:
                parameters[parname] = copy.copy(default_parameters[parname])
        else:
            for parname in parname_list:
                if not parname in parameters.keys():
                    parameters[parname] = copy.copy(default_parameters[parname])
                    warnings.warn(f'Failed to find required parameter {parname} in the given values. Using default.')
        
        self.peakname=peakname
        self.fittype=fittype
        self.parameters=parameters
        
    def to_dict(self):
        return asdict(self)
    
        
        
        



# #%%
