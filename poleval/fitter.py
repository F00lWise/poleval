# -*- coding: utf-8 -*-

import specqp
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import warnings
import copy
import json
#from .processing import mod_region
#import .poleval
from dataclasses import dataclass, asdict
import lmfit
import os


@dataclass
class Parameter:
    """
    Just a nice container to contain parameter values that we wwant to use in a fit. Maybe amplitudes, centers, widths ... of a peak...
    """
    value: float
    fix: bool
    min: float
    max: float
    dependencetype: str # 'Independent' or 'Common'
    dependencebase: None
    
    def __init__(self, value, fix=False, min=0., max=None, dependencetype='Independent', dependencebase=None): 
        # we choose min=0 and max=None because so far its physical and makes sense. Other things depend on this :) Go figure ;)
        
        # Check that dependencetype is a defined value
        if not dependencetype in ['Independent', 'Common', 'Dependent +','Dependent *', 'Same']:
            raise ValueError('Unknown dependency type.')
        
        #assert value is not None, 'Come on, you gotta give me something to work with here! (initial value is None)'
    
        if (min is not None) and (max is not None):
            assert min <= value, f'Bad Parameter. Value ({value}) < Min ({min})'
            assert min <= max, f'Bad Parameter. Min ({min}) > Max ({max})'
            assert value <= max, f'Bad Parameter. Value ({value}) > Max ({max})'
        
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
    Dependency tepes can be 'Independent', 'Common', 'Dependent +','Dependent *', 'Same'
    """
    peakname:str
    fittype:str
    parameters:dict
    load_order_index:int

    default_parameters = {
                'amplitude':    Parameter(value=0, fix=False, min=0, max=None, dependencetype='Independent', dependencebase=None),
                'center':       Parameter(value=500, fix=False, min=None, max=None, dependencetype='Independent', dependencebase=None),
                'g_fwhm':       Parameter(value=0.3, fix=False, min=0, max=2, dependencetype='Common', dependencebase=None),
                'l_fwhm':       Parameter(value=0.3, fix=False, min=0, max=2, dependencetype='Common', dependencebase=None),
                'asymmetry':    Parameter(value=0, fix=False, min=0, max=1, dependencetype='Independent', dependencebase=None)
                }
    
    def __init__(self, peakname, fittype, parameters = None, load_order_index=None):
        """ initizalize a peak. fittype should be one of peak_types """
        peak_types = {
            "Gauss": ["amplitude", "center", "fwhm"],
            "Lorentz": ["amplitude", "center", "fwhm"],
            "Pseudo Voigt": ["amplitude", "center", "g_fwhm", "l_fwhm"],
            "Doniach-Sunjic": ["amplitude", "center", "g_fwhm", "l_fwhm"],
            "Doniach-Sunjic2": ["amplitude", "center", "g_fwhm", "l_fwhm", 'asymmetry']
            }
        
   
        # Assert Valid peak type
        if not fittype in peak_types.keys():
            raise ValueError(f'Unknown Peak Type: {fittype}. Valid are only: {peak_types.keys()}')
            
        # If no parameters are given, define a sensible default
        parname_list = peak_types[fittype]
        final_parameters = {}
        if parameters is None:
            # Paste all the default parameters if nothing was given
            for parname in parname_list:
                final_parameters[parname] = copy.deepcopy(self.default_parameters[parname])
        else:
            
            for parname in parname_list:
                if (parname!='amplitude') and (parameters[parname] is None):
                    raise ValueError(f'I can only guess amplitudes, and that only if all are None. Here you gave me {parname}={parameters[parname]}')
                if parname in parameters.keys():
                    final_parameters[parname] = parameters[parname]
                else:
                    final_parameters[parname] = copy.copy(self.default_parameters[parname])
                    warnings.warn(f'Failed to find required parameter {parname} in the given values. Using default value of {self.default_parameters[parname]}.')
        
        self.peakname=peakname
        self.fittype=fittype
        self.parameters=final_parameters
        self.load_order_index=load_order_index

    def to_dict(self):
        return asdict(self)
    
    def save_to_json(self, filename):
        with open(filename+'.json', 'w') as json_file:
            json.dump(self.to_dict(), json_file, indent=4)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    @classmethod
    def load_from_json(cls, filename):
        with open(filename, 'r') as json_file:
            data = json.load(json_file)
        return cls.from_dict(data)

        
@dataclass
class ParameterResult:
    """A class that contains the results of the fit in a structured way."""
    peak_names: list = None
    sequence_names = None
    parameter_names = ['centers',    'areas',     'g_fwhms',     'l_fwhms',     'asymmetries',     'amplitudes', 
                       'centers_err','areas_err', 'g_fwhms_err', 'l_fwhms_err', 'asymmetries_err', 'amplitudes_err',
                       'centers_min'            , 'g_fwhms_min', 'l_fwhms_min', 'asymmetries_min', 'amplitudes_min',
                       'centers_max'            , 'g_fwhms_max', 'l_fwhms_max', 'asymmetries_max', 'amplitudes_max']
    core_level: str = ""
    

    def __init__(self, sequence_group, core_level):
        """ Gets initialized with a SequenceGroup where the fit ran and the name of the core_level
        
        Collects for the defined fit types the parameters amplitude, center, l_fwhm.... and stores them in itself."""
        self.core_level = core_level
        self.config = sequence_group.config
        self.peak_names = []
        self.sequence_names = []
        self.sequence_group = sequence_group
        self.backgrounds = {}
        
        # Initialize dictionaries for each parameter
        for parameter in self.parameter_names:
            setattr(self, parameter, {})
            
        # For all the sequences in the group
        for i, seq in enumerate(sequence_group.sequences):
            if not seq.name in self.sequence_names:
                self.sequence_names.append(seq.name)
            reg = seq.get_region(core_level)  
            
            # For all the regions in the sequence  
            if not reg.fitter_object is None:
                
                # For all the Peaks in the region
                for peak in reg.fitter_object.get_peaks():
                    
                    # Maintain naming
                    peak_id = peak.get_peak_id()
                    
                    # If this peak is not yet defined
                    if peak_id not in self.peak_names:
                        # Add it to the names
                        self.peak_names.append(peak_id)
                        # And pre-initialize results as NaN
                        for parname in self.parameter_names:
                            self.__getattribute__(parname)[peak_id] = np.zeros(len(sequence_group.sequences))*np.nan 
                    
                    # Assign parameters
                    self.amplitudes[peak_id][i] = peak.get_parameters('amplitude')
                    self.amplitudes_err[peak_id][i] = peak.get_fitting_errors('amplitude')
                    self.amplitudes_min[peak_id][i] = peak.get_fitting_min('amplitude')
                    self.amplitudes_max[peak_id][i] = peak.get_fitting_max('amplitude')
                    self.centers[peak_id][i] = peak.get_parameters('center')
                    self.centers_err[peak_id][i] = peak.get_fitting_errors('center')
                    self.centers_min[peak_id][i] = peak.get_fitting_min('center')
                    self.centers_max[peak_id][i] = peak.get_fitting_max('center')
                    self.areas[peak_id][i] = peak.get_peak_area()
                    self.areas_err[peak_id][i] = None if (peak.get_fitting_errors('amplitude') is None) else peak.get_peak_area()*peak.get_fitting_errors('amplitude')/peak.get_parameters('amplitude') # TODO errror propagation of width?
                    if peak.get_peak_type() == 'Gauss':
                        self.g_fwhms[peak_id][i] = peak.get_parameters('fwhm')
                        self.g_fwhms_err[peak_id][i] = peak.get_fitting_errors('fwhm')
                        self.g_fwhms_min[peak_id][i] = peak.get_fitting_min('fwhm')
                        self.g_fwhms_max[peak_id][i] = peak.get_fitting_max('fwhm')
                    if peak.get_peak_type() in ['Pseudo Voigt', 'Doniach-Sunjic', 'Doniach-Sunjic2']:
                        self.g_fwhms[peak_id][i] = peak.get_parameters('g_fwhm')
                        self.g_fwhms_err[peak_id][i] = peak.get_fitting_errors('g_fwhm')
                        self.g_fwhms_min[peak_id][i] = peak.get_fitting_min('g_fwhm')
                        self.g_fwhms_max[peak_id][i] = peak.get_fitting_max('g_fwhm')
                        self.l_fwhms[peak_id][i] = peak.get_parameters('l_fwhm')
                        self.l_fwhms_err[peak_id][i] = peak.get_fitting_errors('l_fwhm')
                        self.l_fwhms_min[peak_id][i] = peak.get_fitting_min('l_fwhm')
                        self.l_fwhms_max[peak_id][i] = peak.get_fitting_max('l_fwhm')
                    if peak.get_peak_type() == 'Lorentz':
                        self.l_fwhms[peak_id][i] = peak.get_parameters('fwhm')
                        self.l_fwhms_err[peak_id][i] = peak.get_fitting_errors('fwhm')
                        self.l_fwhms_min[peak_id][i] = peak.get_fitting_min('fwhm')
                        self.l_fwhms_max[peak_id][i] = peak.get_fitting_max('fwhm')
                    if peak.get_peak_type() == 'Doniach-Sunjic2':
                        self.asymmetries[peak_id][i] = peak.get_parameters('asymmetry')
                        self.asymmetries_err[peak_id][i] = peak.get_fitting_errors('asymmetry')
                        self.asymmetries_min[peak_id][i] = peak.get_fitting_min('asymmetry')
                        self.asymmetries_max[peak_id][i] = peak.get_fitting_max('asymmetry')
                        
                # Extract BG data
                if reg.fitter_object._Bg is not None:
                    fittet_bg_types = list(reg.fitter_object._Bg.keys())
                    if fittet_bg_types[0] in reg.fitter_object.bg_types:
                        for bg_type in fittet_bg_types:
                            if not bg_type in self.backgrounds.keys():
                                self.backgrounds[bg_type] = [None]*len(sequence_group.sequences)
                            
                            self.backgrounds[bg_type][i] = reg.fitter_object._Bg[bg_type]
    def plot(self, **kwargs):
        """Dispatches to the relevant plotter function."""
        return self.config.plotter._plot_parameter_result(self, **kwargs)
                    
    def plot_area(self, errorbar=False, axes=None, colors=None, **kwargs):
        """Dispatches to the relevant plotter function."""
        self.config.plotter._plot_peak_area(self, errorbar, axes, colors, **kwargs)
        
    def get_fitparam_correlation(self, p1, p2):
        """
        Retrieve the correlation between two fit parameters for a given core level.
        Parameter names should bz specified as <Peak_name>_<amplitude> etc. 
        
        Parameters:
            core_level (int): The core level index.
            p1 (str): The name of the first fit parameter.
            p2 (str): The name of the second fit parameter.

        Returns:
            np.array: An array of correlations between the two fit parameters for each sequence.
            np.array: An array of covariances between the two fit parameters for each sequence.
        """
        res = self.sequence_group.fit_results[self.core_level]
        # Extract the covariance matrix and parameter indices
        covar_matrix = res.covar
        param_names = list(res.params.keys())

        N = len(self.sequence_group.sequence_names)
        correls = []
        covars = []
        for i in range(N):
            idx_p1 = param_names.index(f'{p1}_{i}')
            idx_p2 = param_names.index(f'{p2}_{i}')

            # Extract the variances and covariance for p1 and p2
            var_p1 = covar_matrix[idx_p1, idx_p1]
            var_p2 = covar_matrix[idx_p2, idx_p2]
            cov_p1_p2 = covar_matrix[idx_p1, idx_p2]
            covars.append(cov_p1_p2)
            
            # Calculate correlation
            correlation_p1_p2 = cov_p1_p2 / np.sqrt(var_p1 * var_p2)
            correls.append(correlation_p1_p2)
        return np.array(correls), np.array(covars)

    def export_to_pandas(self):
            """Export the fit result for a single core level to a pandas DataFrame.

            Returns:
                pandas.DataFrame: The fit result for the specified core level. Indices are the peak- and sequence names, columns are the parameters.
            """
            return self.sequence_group._export_fit_result_single_CL(self.core_level)

    def export_to_csv(self, filename, reset_index=True):
        """Export the fit result for a single core level to a CSV file.

        Parameters:
            filename (str): The filename to save the CSV file to.
            reset_index (bool): If True, reset the multiindex of the DataFrame before saving.

        Returns:
            None
        """
        df = self.export_to_pandas()
        df = df.reset_index() if reset_index else df
        df.to_csv(filename)
        print(f"Exported fit result to '{filename}'")
        

def save_to_directory(peak_list, directory="./interdata/fit_model", backgrounds = None, crop = None, overwrite=True):
    """
    Save a list of PeakDefinition instances to separate JSON files in a directory.

    If directory and its potential parents does not exist it gets created.

    Overwrites potentially already existing files.

    Parameters:
        peak_list (list): List of PeakDefinition instances.
        directory (str): The directory where JSON files will be saved.
        backgrounds (dict): Dictionary of background parameters.
        overwrite (bool): If True, overwrite existing files. If False, skip existing files.

    Returns:
        None
    """
    # Create the directory if it doesn't exist
    if not os.path.exists(directory):
        os.makedirs(directory)

    for i, peak in enumerate(peak_list):
        filename = os.path.join(directory, f"{peak.peakname}.json")
        if not overwrite and os.path.exists(filename):
            print(f"File '{filename}' already exists. Skipping.")
            continue
        with open(filename, 'w') as json_file:
            peak_dict = peak.to_dict()
            if peak_dict['load_order_index'] is None:
                peak_dict['load_order_index'] = i # It is relevant to preserve the order upon loading because dependent parameters can fail to initialize if their dependencies have not yet been loaded.
            json.dump(peak_dict, json_file, indent=4)
        print(f"Saved '{peak.peakname}' to '{filename}'")
        
    if not backgrounds is None:
        for bg in backgrounds:
            filename = os.path.join(directory, f"bg_{bg}.json")
            if not overwrite and os.path.exists(filename):
                print(f"File '{filename}' already exists. Skipping.")
                continue
            with open(filename, 'w') as json_file:
                json.dump(backgrounds[bg], json_file, indent=4)
            print(f"Saved '{bg}' to '{filename}'")
    
    if not crop is None:
        filename = os.path.join(directory, f"crop.json")
        if not overwrite and os.path.exists(filename):
            print(f"File '{filename}' already exists. Skipping.")
        with open(filename, 'w') as json_file:
            json.dump(crop, json_file, indent=4)
        print(f"Saved crop to '{filename}'")
            
def load_from_directory(directory="./interdata/fit_model"):
    """
    Load a list of PeakDefinition instances from JSON files in a directory.

    Parameters:
        directory (str): The directory containing JSON files.

    Returns:
        peak_list: List of PeakDefinition instances.
        bg_list (optional): List of background parameters. Only returned if background files are found.
    """
    peak_list = []
    load_order_index = []
    bg_dict = {}
    all_files = os.listdir(directory)
    cropfile = 'crop.json'
    bg_files = [f for f in all_files if f.startswith('bg_') and not f == cropfile]
    peak_files = [f for f in all_files if not f.startswith('bg_') and not f == cropfile]
    
    for filename in peak_files:
        if filename.endswith(".json"):
            full_path = os.path.join(directory, filename)
            peak = PeakDefinition.load_from_json(full_path)
            peak_list.append(peak)
            load_order_index.append(peak.load_order_index)
            print('Loaded', filename)
    
    # Somehow this only works reliably with an array
    peak_list_ordered = np.array(peak_list, dtype = PeakDefinition)
    for peak in peak_list:
        peak_list_ordered[peak.load_order_index] = peak
    peak_list_ordered = list(peak_list_ordered) # but for consistency i go back to list
    
    for filename in bg_files:
        if filename.endswith(".json"):
            full_path = os.path.join(directory, filename)
            with open(full_path, 'r') as json_file:
                bg = json.load(json_file)
            bg_name = filename.split('_')[1].split('.')[0]
            bg_dict[bg_name] = bg
            print('Loaded', filename)
    
    if cropfile in all_files:
        with open(os.path.join(directory, cropfile), 'r') as json_file:
            crop = json.load(json_file)
        print('Loaded', cropfile)
    else:
        crop = [None, None]

    if len(bg_dict.keys()) == 0 and crop == [None, None]:
        return peak_list_ordered
    else:
        return peak_list_ordered, bg_dict, crop
    
    
def load_fitparams(config, core_levels, dir="./interdata/fit_model"):
    """
    Load fit parameters from a directory and add them to the configuration.
    As opposed to load_from_directory, this directly writes all selected core_levels into the profided config object.

    Parameters:
        config: The configuration object to add the fit parameters to.
        core_levels: A list of core levels to load fit parameters for.
        dir: The directory path where the fit parameters are stored. Default is "./interdata/fit_model".

    Returns:
        config: The configuration object with the fit parameters added. 
            (This is not a copy - the object is always also modified in place.)
    """
    for core_level in core_levels:
        fit_info = load_from_directory(f"{dir}/{core_level}")
        if type(fit_info[0]) is PeakDefinition:
            config.add_fit_info(core_level, fit_info)
        else:
            config.add_fit_info(core_level, fit_info[0], fit_info[1], fit_info[2])
            
    return config