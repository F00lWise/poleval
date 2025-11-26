import specqp
import specqp.globalfitter_short
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
import warnings
import copy
import ntpath



import yaml
import poleval
import poleval.fitter as polf
import poleval.overlayer_thickness as polover
import poleval.utilities
from poleval.qms import QMS
from poleval.qms import MetaParameters
from dataclasses import dataclass, field, asdict
from typing import List, Any
import warnings
import pandas as pd
import scipy as sc
warnings.simplefilter("always", UserWarning) # This is to make sure that the user warnings are not suppressed
import os
import matplotlib.colors as mcolors
from pytz import all_timezones

import lmfit


class AdditionWarningPOLEVAL(Exception):
    pass
    
# noinspection PyUnresolvedReferences
class ExperimentConfig:
    """
    Standard entries to the parameter dictionary config_dict:

    basic_params (all are required):  
    'datadir': str, where to read data from  
    'datadir_qms': str, where to read QMS data from (Often in RGA folder and called TPD_XZYA.dat)  
    'prefix': prefix for data files  
    'photon energy': float  
    'normalize_by_sweeps': bool  
    'normalize_by_dwell_time': bool  
    'binding': True if binding energy axis, False for kinetic  

    additional params (optional):
    'T_calib_setpoints': list of setpoints  
    'T_calib_measured_offsets': list of measured offsets  
    'energy_shift': float by which every spectrum will be shifted upon loading from file  
    'figure_width': width of plotter figures. Default= 10  
    'rt_config': list of Fields to read into the run table, check rt_config_base for inspiration or a RGA file  
    'qms_duplicate_strategy': can be reduce or interpolate and selects, if given how the QMS routine acts if it encounters duplicate Timestamps.  
    'auto_load_run_table' : Can be set to check if the Sequence constructor should update the run table by default  
    'Timezone': All times need to be given with correct timezones applied. 
    We assume that the config is to be used with the Europe/Berlin time zone, if you are in a different one use set_timezone.  
    (Our goal is to make all things be readable without conversion from the labbook that we assume to be in your local time zone!)  
    """
    datadir_unset_warned = False
    def __init__(self, config_dict, plotter = None) -> None:

        ## Pre-initialize everything
        
        # attributes
        self.additional_params = list[str]
        self.basic_params = list[str]
        self.T_calib_fit = None
        self.QMS_files = dict[pd.Timestamp, QMS]
        self.datadir_qms = None
        self.qms_duplicate_strategy = False

        # basic params - required to specify at creation:
        self.datadir = None
        self.prefix = None
        self.photon_energy = None
        self.normalize_by_sweeps = None
        self.normalize_by_dwell_time = None
        self.binding = None
        self.meta_param = None
        self.component_colors = [f'C{i}' for i in range(10)]
        # This dictionary maps region ids to lmfit models, which ideally include parameter hints.
        self.fit_info = {} 
        

        # Plotting related stuff
        self.plotter = None
        self.figure_width = None

        # Timezone, set to fit P22 in Hamburg, Germany
        self.timezone = "Europe/Berlin"

        self.basic_params = ['datadir',
                        'prefix',
                        'photon_energy',
                        'normalize_by_sweeps',
                        'normalize_by_dwell_time',
                        'binding']
        

        # run table stuff
        self.rt_config = None
        self.rt_config_base = {"Regions": "{:}", "Start": "{:}", "End": "{:}", "T_sample": "{:.0f}", "DP1AbsPress": "{:.3g}", "AbsSamplePos_x(mm)": "{:.3f}", "Gas_01_Flow(L/min)": "{:.2f}", "Gas_02_Flow(L/min)": "{:.2f}", "Gas_03_Flow(L/min)": "{:.2f}", "Gas_04_Flow(L/min)": "{:.2f}", "Gas_05_Flow(L/min)": "{:.2f}"}
        self.run_table: pd.DataFrame
        self.auto_load_run_table = True
        
        # Load from config file option
        if type(config_dict) is str:
            if config_dict[-5:] != ".yaml": config_dict += ".yaml"
            with open(config_dict,'r') as config_file:
                config_dict = yaml.load(config_file, Loader = yaml.FullLoader)
        # Save basic fields
        for par in self.basic_params:
            try:
                self.__setattr__(par, config_dict[par])
            except KeyError:
                print(f'Parameter {par} required but not found in config dict.')
        
        # Save additional fields
        self.additional_params = [k for k in config_dict.keys() if
                                  k not in self.basic_params]  # Additional params are all that are given and not basic
        for k in self.additional_params:
            if k=='timezone': # check if timezone is given timezone has a custom setter
                self.set_timezone(config_dict['timezone'])
            elif k=='meta_param':
                self.meta_param = MetaParameters(meta=config_dict[k]['meta'], unit=config_dict[k]['unit'], precision=config_dict[k]['precision'])
            else:
                self.__setattr__(k, config_dict[k])

        # Set default meta parameters if not given
        if self.meta_param is None:
            self.meta_param =  MetaParameters(meta='T_sample', unit="°C", precision=0)


        # Define thermocouple to surface calibration functions
        if ('T_calib_setpoints' in self.additional_params) and ('T_calib_measured_offsets' in self.additional_params):
            # calculate the temperature calibration
            self._fit_set_to_surface = self._make_fit_set_to_surface(self.T_calib_setpoints, self.T_calib_measured_offsets)
            self._fit_surface_to_set = self._make_fit_surface_to_set(self.T_calib_setpoints, self.T_calib_measured_offsets)
            
        # Create a plotter if none is provided
        if plotter is None:
            self.plotter = Plotter(self)
        if 'figure_width' in self.additional_params:
            self.figure_width = config_dict['figure_width']
        else:
            self.figure_width = 10
        self.QMS_files = {}
        self.run_table = None
        if self.rt_config is None:
            self.rt_config = self.rt_config_base

    def __eq__(self, other):
        matching = True
        for attr_name in self.basic_params:
            matching = matching and self.__getattribute__(attr_name) == other.__getattribute__(attr_name)

        for attr_name in self.additional_params:
            matching = matching and self.__getattribute__(attr_name) == other.__getattribute__(attr_name)
        return matching

    # methods:
    def add_fit_info(self, core_level_name, peaks, backgrounds = {}, crop=[None,None]):
        assert type(peaks) is list
        assert type(backgrounds) is dict
        if core_level_name in self.fit_info.keys():
            warnings.warn(f'Core level {core_level_name} is already listed - overwriting.')
        info = RegionFitInfo(core_level_name, peaks=peaks, backgrounds=backgrounds, crop=crop)
        self.fit_info[core_level_name]=info
    

    def _make_fit_set_to_surface(self, T_set, T_offs: float) -> float:
        T_is = np.array(T_set) - np.array(T_offs)
        return np.poly1d(np.polyfit(np.array(T_set), T_is, 3))
    def _make_fit_surface_to_set(self, T_set, T_offs: float) -> float:
        T_is = np.array(T_set) - np.array(T_offs)
        return np.poly1d(np.polyfit(T_is, np.array(T_set), 3))
    
    def get_T_surface(self, T_set: float)-> float:
        """Returns the surface temperature for a given setpoint temperature.
        Uses the calibration data T_calib_setpoints and T_calib_measured_offsets to fit a polynomial.
        Parameters:
            T_set (_type_): Thermocouple setpoint temperature
        Returns:
            T_surface (_type_): Sample surface temperature
        """
        return self._fit_set_to_surface(T_set)
    def get_T_set(self, T_surface):
        """Returns the setpoint temperature for a given surface temperature.
        Parameters:
            T_surface (_type_): Sample surface temperature
        Returns:
            T_set (_type_): Thermocouple setpoint temperature
        """
        return self._fit_surface_to_set(T_surface)


    def save_config_to_file(self,filename:str)-> None:
        """ Saves the basic and additional params defined in the config to a yaml file.
        Does not save any fitting information.

        Parameters
        ----------
        filename : str    
        """
        if not filename[-5:] == '.yaml':
            filename = filename + '.yaml'
        config_dict = {}
        for parname in self.basic_params + self.additional_params:
            config_dict[parname] = self.__getattribute__(parname)
            
        # Yaml cannot handle saving the custom object, so this goes back to being a dictionary
        if 'meta_param' in config_dict.keys():
            config_dict['meta_param'] = dict(meta=config_dict['meta_param'].meta,
                                                precision=config_dict['meta_param'].precision,
                                                unit=config_dict['meta_param'].unit)
        with open(filename,'w') as config_file:
            yaml.dump(config_dict, config_file, default_flow_style=False)

    def add_param(self, name, value):
        self.additional_params[name] = value
        self.__setattr__(name, value)
    def del_param(self, name):
        del self.additional_params[name]
        del self.name
    
    def set_timezone(self, tz):
        assert tz in all_timezones, "Time zone is not in the list of available timezones.\nAvailable timezones:\n{all_timezones}"
        self.timezone = tz
    
    def find_qms(self, start, end):
        # Look in already loaded files
        for qms in self.QMS_files.values():
            if (qms.qms_start < start) and (qms.qms_end > end):
                return qms
            
        # Look for other files to load
        try:
            qms = self.load_qms(start, end)
            self.QMS_files[qms.qms_start] = qms
            return qms
        except Exception as E:
            print(E)
            raise Exception("No fitting QMS found / not loadable. Check the file paths and integrity of the original metadata file timestamps (mdate).")
    
    def load_qms(self, start, end) -> QMS:
        if self.datadir_unset_warned == False:
            if self.datadir_qms is None: self.datadir_unset_warned = True
            assert self.datadir_qms is not None, "datadir_qms is unset, cannot load QMS files"
        else:
            return Exception("There is no fitting QMS file")

        dir = self.datadir_qms
        files = list(os.walk(dir))[0][2] # files are orderd by name also in time
        files = [file for file in files if file[:4] == 'TPD_']
        assert np.all([file[:4] == "TPD_" for file in files]), "Not all files in your RGA folder are TPD_ files."
        mtimes = pd.Series([get_mtime(os.path.join(dir, file), self.timezone) for file in files]) # list of last time written to file
        # This procedure is a problem because the timestamps are not necessarily in order!
        # for i, t in enumerate(mtimes): # find the first file that stopped getting written after end
        #     if t >= end:
        #         break
        
        # Get the file where mtime is closest after start of file
        file_index = mtimes[mtimes >= start].idxmin()
        if hasattr(self, 'qms_duplicate_strategy'):
            qms = QMS(os.path.join(dir, files[file_index]), self.timezone, duplicates_strategy=self.qms_duplicate_strategy)
        else:
            qms = QMS(os.path.join(dir, files[file_index]), self.timezone)
        if (qms.qms_start < start) and (qms.qms_end > end):
            return qms
        else:
            raise Exception("There is no fitting QMS file")
    
    def generate_run_table(self) -> pd.DataFrame:
        """ iterates over all Sequences in datadir and writes out a DataFrame with the configured entries (e.g. runnumber, Regions, start, end, T, p, mixture, x)
        :param rt_config: A list of variables to be plotted out.
        """
        self.run_table = None # really regenerate all!
        with os.scandir(self.datadir) as it:
            for entry in it:
                name = entry.name
                run = name[:-4]
                if self.prefix in name and name.endswith('.txt') and entry.is_file():
                    try:
                        s = Sequence(self, name, update_rt=False)
                        self.update_run_table(run, s)
                    except LookupError:
                        print(f"skipping {name}, file too short")
                    except:
                        warnings.warn(f'No QMS data found for run {s.name}.')
        return self.run_table
    
    
    def update_run_table(self, run: str, sequence):
        if self.run_table is not None and run in self.run_table.index:
            self.run_table = self.run_table.drop(run)

        df = sequence.get_meta(df_index = run)
        if self.run_table is None: 
            self.run_table = df
        else:
            self.run_table.loc[df.index[0]] = df.iloc[0]
        self.run_table.sort_index(inplace=True)
    
    def print_run_table(self):
        style = self.run_table.style
        for k, v in self.rt_config.items():
            style = style.format(formatter=v, subset=k)
        return style
    
    def export_runtable(self, filename):
        """ Because Excel does not like time stamps with time zone we have to convert them out..."""
        df = copy.deepcopy(self.run_table)
        df.Start = df.Start.apply(lambda x: x.replace(tzinfo=None))
        df.End = df.End.apply(lambda x: x.replace(tzinfo=None))
        df.to_excel(filename)


@dataclass
class RegionFitInfo:
    """A simple dataclass to store fitting information for a region.

    Attributes:
        name (str): Name of the core level and must be part of the regions _id.
        peaks (List[Any]): List of poleval.fitter.PeakDefinition.
        backgrounds (List[dict]): List of backgrounds (as dictionaries).
        crop (List[float]): Upper and lower bounds to crop to.
        result (Any): Initialize with default value None.

    Methods:
        get_peaks(): Returns a list of peak dictionaries.
        get_bkgs(): Returns the list of backgrounds.
        to_dict(): Returns the object as a dictionary.
    """
    name: str
    peaks: List[Any]
    backgrounds: List[dict]
    crop: List[float]
    result: Any = field(default=None)

    def get_peaks(self):
        peakdicts = [peak.to_dict() for peak in self.peaks]
        return peakdicts

    def get_bkgs(self):
        return self.backgrounds

    def to_dict(self):
        return asdict(self)


# This is an exact copy from specqp, but initiates the modified poleval.Region rather than the specqp.datahandler.Region
def load_scienta_txt(filename, regions_number_line=1, first_region_number=1):
    """Opens and parses provided scienta.txt file returning the data and info for all regions
    as a list of Region objects. Variable 'regions_number_line' gives the
    number of the line in the scienta file where the number of regions is given
    (the line numbering starts with 0 and by default it is the line number 1 that
    contains the information).
    The functions doesn't do any internal checks for file format, file access, file errors etc. and, therefore,
    should be wrapped with error handler when in use.
    Parameters
    ----------
    filename : str
    regions_number_line : int, optional
        The line in the file where the number of regions is given, by default 1
    first_region_number : int, optional
        Number of first region to be read, by default 1
    """

    def parse_scienta_file_info(lines_):
        """Helper function that parses the list of lines acquired from Scienta.txt
        file info block and returns 'info' dictionary {property: value}
        """
        info = {}
        for line_ in lines_:
            if '=' in line_:
                line_content = line_.strip().split('=', 1)
                # Modify the file name
                if line_content[0].strip() == "File":
                    line_content[1] = ntpath.basename(line_content[1]).split('.', 1)[0]
                info[line_content[0].strip()] = line_content[1].strip()
        return info

    with open(filename) as f:
        lines = f.read().splitlines()
        
    if len(lines) < 10:
        raise LookupError(f'The data file {filename} has only {len(lines)} lines and is likely corrupted!')

    # Dictionary that contains the map of the file, where the name of the section (specific region) is
    # the key and the lists of first and last indices of Region, Info and Data subsections are the values
    # Example: {"Region 1": [[0, 2], [3, 78], [81, 180]]}
    #                        Region    Info      Data
    file_map = {}
    # Reading the number of regions from the specified line of the file
    regions_number = int(lines[regions_number_line].split("=", 1)[1])
    # We make a list of region objects even for just one region
    regions = []
    # Temporary counter to know the currently treated region number in the for-loop below
    cnt = first_region_number  # (=1 by default)
    # Temporary list variables to store the first and the last indices of the region,
    # the info and the data blocks for every region
    region_indices = []
    info_indices = []
    data_indices = []
    nm_region = []

    # Parsing algorithm below assumes that the file structure is constant and the blocks follow the sequence:
    # [Region N] - may contain info about add-dimension mode (there is two of these! Region Iterations and Sequence Iterations
    # [Info N] - important info
    # [Data N] - data, used for either sequence or region iterations
    # [Data N: M] - used if both is true. The current implementation will just join region iterations into the sequence iterations and make N*M long add_dim_num
    scanning_dim3 = False
    i = 0
    dim1_sizes = []
    dim3_sizes = []
    while i < len(lines):
        line = lines[i]
        if not scanning_dim3:
            if f"[Region {cnt}]" in line:
                region_indices.append(i + 1)
                # If it is not the first region, than the data section of the 
                # previous region ends on the previous line
                
                if cnt > 1:
                    data_indices.append(i - 1)
                i += 1
                continue
            if f"[Info {cnt}]" in line:
                info_indices.append(i + 1)
                region_indices.append(i - 1)  # Region section ends on the previous line
                i += 1
                continue
            if f"[Data {cnt}]" in line:
                data_indices.append(i + 1)
                info_indices.append(i - 1)  # Info section ends on the previous line
                # If it is the last region, the current Data section is the last. The last line of the file is the last
                # line of the current Data section. Else, we go to the next region.
                if cnt == regions_number:
                    data_indices.append(len(lines) - 1)
                    break
                else:
                    cnt += 1
            if f"[Data {cnt}:" in line:
                scanning_dim3 = True
                info_indices.append(i - 1)  # Info section ends on the previous line
                i -= 1  # set i to previous line so next iteration correctly starts while loop in the "[Data N:"... line
            i += 1
        else:
            for region_line in lines[region_indices[-2]:region_indices[-1] + 1]:
                if "Dimension 1 size" in region_line:
                    dim1_size = int(region_line.split('=')[-1])
                    dim1_sizes.append(dim1_size)
                if "Dimension 3 size" in region_line:
                    dim3_size = int(region_line.split('=')[-1])
                    dim3_sizes.append(dim3_size)
            first_data = i + 1
            data_starts = np.zeros(dim3_size, dtype=int) + first_data
            data_ends = np.zeros(dim3_size, dtype=int) + first_data + dim1_size
            data_offset = dim1_size + 2
            for j in range(1, dim3_size):
                data_starts[j:] += data_offset
                data_ends[j:] += data_offset
            data_indices.append(data_starts)
            # If it is the last region, the current Data section is the last. The last line of the file is the last
            # line of the current Data section. Else, we go to the next region.
            if cnt == regions_number:
                data_indices.append(len(lines) - 1)
                break
            else:
                cnt += 1
                i = data_ends[-1]
                scanning_dim3 = False

    # Resetting region number counter to 1 to start again from the first region and do the mapping procedure
    cnt = first_region_number  # (=1 by default)
    # Iterate through every pair [begin, end] of Region, Info and Data indices to populate the mapping dictionary
    for j in range(1, len(region_indices), 2):
        file_map[f"Region {cnt}"] = [[region_indices[j - 1], region_indices[j]],
                                     [info_indices[j - 1], info_indices[j]],
                                     [data_indices[j - 1], data_indices[j]]]
        cnt += 1

    # Iterating through the mapping dictionary
    for val in file_map.values():
        # Variables which are necessary for the case of add-dimension region
        add_dimension_flag = False
        add_dimension_data = None

        # Region block of the current region
        region_block = lines[val[0][0]:val[0][1] + 1]  # List of lines within [begin, end] indices including end-values
        for line in region_block:
            # If the region is measured in add-dimension mode
            if "Dimension 2 size" in line:
                add_dimension_flag = True
                add_dimension_data = []
                break

        # Info block of the current region
        info_lines = parse_scienta_file_info(lines[val[1][0]:val[1][1] + 1])
        # Not all info entries are important for data analysis,
        # Choose only important ones
        info_lines_revised = {Region.info_entries[0]: info_lines["Region Name"],
                              Region.info_entries[1]: info_lines["Pass Energy"],
                              Region.info_entries[2]: info_lines["Number of Sweeps"],
                              Region.info_entries[3]: info_lines["Excitation Energy"],
                              Region.info_entries[4]: info_lines["Energy Scale"],
                              Region.info_entries[5]: info_lines["Energy Step"],
                              # We want to have it in seconds instead of microseconds
                              Region.info_entries[6]: str(float(info_lines["Step Time"]) / 1000),
                              Region.info_entries[7]: info_lines["File"],
                              Region.info_entries[8]: f"{info_lines['Date']} {info_lines['Time']}"}

        region_conditions = {"Comments": info_lines["Comments"]}

        j = 0
        if not isinstance(val[2][0], np.ndarray):  # regular region
            # Data block of the current region
            data_block = lines[val[2][0]:val[2][1] + 1]
            energy, counts = [], []
            for i, line in enumerate(data_block):
                if not line.strip():
                    continue  # Skip empty lines
                else:
                    xy = list(map(float, line.split()))
                    energy.append(xy[0])
                    if not add_dimension_flag:
                        counts.append(xy[1])
                    # If add-dimension mode is one, there will be a number of columns instead of just two
                    # We read them row by row and then transpose the whole thing to get columns
                    else:
                        row_counts_values = []
                        # We skip the first value every time because it contains energy which is the same for all columns
                        for ncol in range(1, len(xy)):
                            row_counts_values.append(xy[ncol])
                        counts.append(sum(row_counts_values))  # 'counts' list value contains integrated rows
                        add_dimension_data.append(row_counts_values)
            if add_dimension_flag:
                add_dimension_data = list(map(list, zip(*add_dimension_data)))  # Transpose
        else:  # dim3 type region
            data_lines = val[2][0]
            n_iterations = dim3_sizes[j]
            n_rows = dim1_sizes[j]
            energy = np.genfromtxt(filename, skip_header=data_lines[0], max_rows=n_rows)[:, 0]
            data = np.zeros((n_iterations, n_rows))
            for i, line_idx in enumerate(data_lines):
                temp_data = np.genfromtxt(filename, skip_header=line_idx, max_rows=n_rows)[:, 1:]
                temp_data = np.average(temp_data, axis=1)
                data[i] = temp_data
            add_dimension_data = data
            counts = np.sum(data, axis=0)
            j += 1

        # Create a Region object for the current region
        region_id = f"{info_lines_revised[Region.info_entries[7]]} : {info_lines_revised[Region.info_entries[0]]}"
        regions.append(Region(energy, counts, id_=region_id,
                              add_dimension_flag=add_dimension_flag, add_dimension_data=add_dimension_data,
                              info=info_lines_revised, conditions=region_conditions,
                              excitation_energy=info_lines['Excitation Energy']))

    return regions


def load_specs_xy(filename: str, group_index=0):
    """Opens and parses provided SPECS file returning the data and info for recorded
    region as a list of Region objects in order to be consistent with the Scienta
    loading routine.
    """

    def parse_spec_file_info(lines: list):
        """Parses the list of lines read from SPEC.xy file info block
        and returns 'info' dictionary
        """
        info = {}
        for line in lines:
            if ':' in line:
                line = line.strip(' #')
                line_content = line.split(':', 1)
                info[line_content[0].strip()] = line_content[1].strip()
        return info

    with open(filename) as f:
        lines = f.read().splitlines()

    global_info = []
    for i, line in enumerate(lines):
        if "Group" in line:
            break
        if "Count Rate:" in line:
            CPS = "per Second" in line
            ADD_DIM = "yes" in lines[i+1]
        global_info.append(line)

    global_lines = copy.deepcopy(lines)
    group_lines = []
    for i, line in enumerate(lines):
        if "Group:" in line:
            group_lines.append(i)
    
    group_start = group_lines[group_index]
    group_end = group_lines[group_index + 1] if group_index<len(group_lines)-1 else None
    lines = global_lines[group_start:group_end]
    region_starts = []
    for i, l in enumerate(lines):
        if "Region:" in l:
            region_starts.append(i)

    regions = []
    region_ids = []
    for i, region_start in enumerate(region_starts):
        if i < len(region_starts) - 1:
            region_end = region_starts[i+1] - 1
        else:
            region_end = None
        energy, counts = [], []
        info_lines = []
        info_lines.extend(global_info)
        reading_info = True
        for j, line in enumerate(lines[region_start:region_end]):
            line = line.strip()
            if not line:
                pass
            elif line.startswith('#'):
                if line.strip(' #') and reading_info:  # Skip empty info lines
                    info_lines.append(line)
                if "# ColumnLabels:" in line:
                    reading_info = False  # this concludes the interesting info block
                if "Cycle" in line and "Curve" in line and "Scan" in line:
                    scan = int(line.split(" ")[-1])
                    counts.append([])
            else:
                xy = line.split()
                x = float(xy[0].strip())
                y = float(xy[1].strip())
                if scan == 0:
                    energy.append(x)
                counts[scan].append(y)
        energy = np.array(energy)
        counts = np.array(counts)
        info_lines = parse_spec_file_info(info_lines)
        # Check which energy scale is used:
        if info_lines["Energy Axis"] == "Kinetic Energy":
            # To make it consistent with Scienta routine
            info_lines["Energy Axis"] = "Kinetic"
        else:
            info_lines["Energy Axis"] = "Binding"
        local_dir_sep = '/' if os.name != "nt" else "\\"
        # select relevant info
        info_lines_revised = {
            Region.info_entries[0]: info_lines["Region"],
            Region.info_entries[1]: info_lines["Pass Energy"],
            Region.info_entries[2]: info_lines["Number of Scans"],
            Region.info_entries[3]: info_lines["Excitation Energy"],
            Region.info_entries[4]: info_lines["Energy Axis"],
            Region.info_entries[5]: str(abs(energy[-1] - energy[0]) / int(info_lines["Values/Curve"])),
            Region.info_entries[6]: info_lines["Dwell Time"],
            Region.info_entries[7]: filename.rpartition('.')[0].rpartition(local_dir_sep)[2],
            Region.info_entries[8]: info_lines["Acquisition Date"]}
        # we expect everything that we load to be absolute counts. Thus - we convert a CPS file to ct
        if CPS:
            # dwell = dwell_per_sweep * sweep
            counts *= float(info_lines["Dwell Time"]) * \
                int(info_lines["Number of Scans"])
        region_conditions = {"Comments": info_lines["Comment"]}
        region_id = f"{info_lines_revised[Region.info_entries[7]]} : {info_lines_revised[Region.info_entries[0]]}"
        region_id_sequence = region_id
        if region_id in region_ids:
            n = region_ids.count(region_id)
            region_id_sequence += f" {n}"
        region_ids.append(region_id)
        final = counts[0] if len(counts) == 1 else counts.sum(axis=0)
        regions.append(
            Region(energy=energy, counts=final, id_=region_id_sequence, add_dimension_flag=ADD_DIM, add_dimension_data=counts,
                info=info_lines_revised, conditions=region_conditions, excitation_energy=info_lines['Excitation Energy']))
    return regions


class Region(specqp.Region):
    """Regions are one spectroscopic analysis and contain at least energy and intensity data, 
    but can also have multiple sweeps. Strongly utilizes the specqp region class
    
    Parameters:
        energy (array-like): The energy values for the region.
        counts (array-like): The intensity values for the region.
        add_dimension_flag (bool, optional): Flag indicating if the region has an additional dimension. Defaults to False.
        add_dimension_data (array-like, optional): Additional data for the region if it has an additional dimension. Defaults to None.
        info (dict, optional): Additional information about the region. Defaults to None.
        conditions (dict, optional): Conditions under which the region was acquired. Defaults to None.
        excitation_energy (float, optional): Excitation energy for the region. Defaults to None.
        id_ (str, optional): ID for the region. Defaults to None.
        fermi_flag (bool, optional): Flag indicating if the region is a Fermi region. Defaults to False.
        flags (dict, optional): Flags associated with the region. Defaults to None.
    
    Methods:
        set_relative_weight(new_val): Sets the relative weight of the region.
        binn_enaxis(N): Changes the energy step of the region by decimating it by N.
        get_relative_weight(): Returns the relative weight of the region.
        plot(*args, **kwargs): Dispatches the plotter to plot the region.
        plot_sweeps(*args, **kwargs): Dispatches the plotter to plot all sweeps in the region.
        __add__(other, ignore_rel_weight=True): Adds or averages two regions depending on their normalization.
        addition(other, ignore_rel_weight=True): Implements a naive addition of the two final columns.
        average(other, ignore_rel_weight=True): Implements an averaging between two regions.
        do_math(first, second, math, y_data='final', truncate='True', ignore_rel_weight=True): Combines two regions by adding or subtracting sweeps and results.
    """
    def __init__(self, energy, counts,
                 add_dimension_flag=False, add_dimension_data=None,
                 info=None, conditions=None, excitation_energy=None,
                 id_=None, fermi_flag=False, flags=None):
        self.config = None
        self.fitter_object = None
        self._relative_weight = 1  # Float, arbitrary factor that is used in averaging
        """Use specqp's region class constructor"""
        # TODO: This could at some point receive a customized Plotter object to be used for plotting.
        super().__init__(energy, counts,
                 add_dimension_flag, add_dimension_data,
                 info, conditions, excitation_energy,
                 id_, fermi_flag, flags)

    def __deepcopy__(self, memo):
        """How to deepcopy a Region object: deepcopy everything except permanent objects i.e config"""
        new_obj = object.__new__(type(self))
        all_members = vars(self).copy()
        del all_members['config']
        
        for key, value in all_members.items():
            setattr(new_obj, key, copy.deepcopy(value, memo))
        assert type(self.config) is ExperimentConfig, "Thats bad."
        new_obj.config = self.config
        return new_obj
    
    def set_relative_weight(self, new_val):
        self._relative_weight = new_val

    def binn_enaxis(self, N: int):
        """Changes the energy step of this region by decimating it by N"""
        assert N%1==0, 'Can only use integer bin size'
        d = self._data
        self._data = pd.DataFrame([pd.Series(poleval.utilities.binn_x(d[col],N), name = col) for col in d.columns]).T
        self._info['Energy Step'] = str(float(self._info['Energy Step'])*N)
        self._info['Dwell Time'] = str(float(self._info['Dwell Time'])*N)

    def get_relative_weight(self):
        return self._relative_weight

    def plot(self, *args, **kwargs):
        """Dispatcher to the plotter that calls the corresponding function to plot this region"""
        return self.config.plotter.plot(self, *args, **kwargs)

    def plot_sweeps(self, *args, **kwargs):
        """Dispatcher to the plotter that calls the corresponding function to plot all sweeps in this region"""
        return self.config.plotter._plot_region_sweeps(self, *args, **kwargs)
    
    def __add__(self, other, ignore_rel_weight=True):
        """
        Calls addition or averaging, depending on if the regions are normalized or not.
        :param other:
        :return:
        """
        if not Region.check_compatibility((self, other), equalenergy=False):
            raise Exception("The regions are incompatible (Acquisition conditions are different)")

        if self.get_flags('sweeps_normalized') and self.get_flags('dwell_time_normalized'):
            result = self.average(other, ignore_rel_weight=ignore_rel_weight)
        # Case only one is normalized
        elif self.get_flags('sweeps_normalized') ^ self.get_flags('dwell_time_normalized'):
            result = self.addition(other, ignore_rel_weight=ignore_rel_weight)
        # Case neither normalized
        elif not (self.get_flags('sweeps_normalized') or self.get_flags('dwell_time_normalized')):
            result = self.addition(other, ignore_rel_weight=ignore_rel_weight) 
        return result

    def addition(self, other, ignore_rel_weight=True):
        """
        Implements a naive additon of the two final columns. Figure out normalization yourself!
        :param other:
        :param ignore_rel_weight:
        :return:
        """
        return Region.do_math(self, other, math='addition', y_data='final', ignore_rel_weight=ignore_rel_weight)

    def average(self, other, ignore_rel_weight=True):
        """
        implements an averaging between two regions. This makes sense for data that are normalized to counts-per-second.
        :param other:
        :param ignore_rel_weight:
        :return:
        """
        return Region.do_math(self, other, math='average', y_data='final', ignore_rel_weight=ignore_rel_weight)

    def do_math(first, second, math, y_data='final', truncate='True', ignore_rel_weight=True):
        """
        Takes two regions and combines them in a single region adding up or subtracting sweeps and results.
        The method checks for regions' energy spans and truncates to the overlapping interval if truncate=True. Skips
        non-matching regions if truncate=False
        :param second:
        :param math: str, EITHER OF 'average', 'addition'
        :param y_data: Which column of the region dataframe to use for doing math
        :param truncate: if regions of different length are combined and truncate == True, the method
        is applied only in the overlapping region and returns truncated regions as the result
        :param ignore_rel_weight: If set to true, the relative weight of both regions is considered equal. This can be used to account for a known difference in count rate,
        :return:
        """

        def _find_overlap(a, b):
            ab_intersect = np.in1d(a, b).nonzero()[0]
            ba_intersect = np.in1d(b, a).nonzero()[0]
            if len(ab_intersect) == 0 or len(ba_intersect) == 0:
                return None, None
            return [ab_intersect[0], ab_intersect[-1]], [ba_intersect[0], ba_intersect[-1]]

        if not Region.check_compatibility((first, second), equalenergy=False):
            raise Exception("The regions are incompatible (Acquisition conditions are different)")
        new_region_flags = copy.deepcopy(first.get_flags())
        new_region_flags[Region.region_flags[4]] = False
        new_region_info = copy.deepcopy(first.get_info())
        new_region_info[Region.info_entries[7]] = f" <{first.get_info(Region.info_entries[7])}, " \
                                                  f"{second.get_info(Region.info_entries[7])}>"
        if not first.is_add_dimension() and not second.is_add_dimension():
            first_sweeps_number = int(first.get_info(Region.info_entries[2]))
            second_sweeps_number = int(second.get_info(Region.info_entries[2]))
        elif first.is_add_dimension() and second.is_add_dimension():
            first_sweeps_number = int(first.get_info(Region.info_entries[2])) * first.get_add_dimension_counter()
            second_sweeps_number = int(second.get_info(Region.info_entries[2])) * second.get_add_dimension_counter()
        elif not first.is_add_dimension() and second.is_add_dimension():
            first_sweeps_number = int(first.get_info(Region.info_entries[2]))
            second_sweeps_number = int(second.get_info(Region.info_entries[2])) * second.get_add_dimension_counter()
        elif first.is_add_dimension() and not second.is_add_dimension():
            first_sweeps_number = int(first.get_info(Region.info_entries[2])) * first.get_add_dimension_counter()
            second_sweeps_number = int(second.get_info(Region.info_entries[2]))

        indxs1, indxs2 = _find_overlap(first.get_data('energy'), second.get_data('energy'))
        if indxs1 is None or indxs2 is None:
            raise Exception("The regions are incompatible (They don't have any overlap in energy.)")
        if indxs1 != indxs2:
            if truncate:
                if not (indxs1[0] == 0 and indxs1[1] == first.get_data('energy') + 1):
                    first.crop_region(start=first.get_data('energy')[indxs1[0]],
                                      stop=first.get_data('energy')[indxs1[1]],
                                      changesource=True)
                    second.crop_region(start=second.get_data('energy')[indxs2[0]],
                                       stop=second.get_data('energy')[indxs2[1]],
                                       changesource=True)
            else:
                return None

        # This normalizes both region counts by the dwell time ratio and sweep number of both regions and finally multiplies with that of the first
        first_dwell_time = float(first.get_info(Region.info_entries[6]))
        second_dwell_time = float(second.get_info(Region.info_entries[6]))
        first_acq_time = first_dwell_time * first_sweeps_number
        second_acq_time = second_dwell_time * second_sweeps_number

        # I decide that it makes more sense to have an odd dwell time than an odd sweep number.
        new_acq_time = first_acq_time + second_acq_time
        new_sweeps_number = first_sweeps_number + second_sweeps_number
        new_dwell_time = new_acq_time / new_sweeps_number

        new_rel_weight = 1

        if ignore_rel_weight:
            first_rel_weight = 1
            second_rel_weight = 1
        else:
            first_rel_weight = first.get_relative_weight()
            second_rel_weight = second.get_relative_weight()

        if math == 'average':
            # Throw warnings!
            # Since correspondence was checked earlier, I only need to check the normalization of one
            # Case Both normalized does not need to throw a warnign:
            # if first.get_flags('sweeps_normalized') and first.get_flags('dwell_time_normalized'):
            #     # perform averaging without warning
            # Case only one normalized (using the XOR operator ^):
            if first.get_flags('sweeps_normalized') ^ first.get_flags('dwell_time_normalized'):
                warnings.warn('The regions are not fully normalized to counts per second! '
                              'Consider the result of this average at your own peril! ')
            # Case neither normalized
            elif not (first.get_flags('sweeps_normalized') or first.get_flags('dwell_time_normalized')):
                warnings.warn('Averaging two regions that were not normalized.'
                              'The result is likely non-physical! Perhaps use addition instead?')

            # perform averaging
            counts = (((first.get_data(y_data) * first_acq_time * first_rel_weight) +
                       (second.get_data(y_data) * second_acq_time * second_rel_weight)) /
                      (first_acq_time * first_rel_weight + second_acq_time * second_rel_weight))

            # Since the new data know about being averaged over a longer acquisition time,
            # the relative weight of the result is averaged, not summed.
            new_rel_weight = (first_rel_weight + second_rel_weight)/2

        elif math == 'addition':
            # Throw warnings!
            # Since correspondence was checked earlier, I only need to check the normalization of one
            # Case Both normalized:
            if first.get_flags('sweeps_normalized') and first.get_flags('dwell_time_normalized'):
                AdditionWarningPOLEVAL(
                    'You are naively adding up two fully normalized regions.'
                    ' Are you sure that is what you intend?')
            # Case only one normalized (using the XOR operator ^):
            if first.get_flags('sweeps_normalized') ^ first.get_flags('dwell_time_normalized'):
                AdditionWarningPOLEVAL('The regions are not fully normalized to counts per second! '
                              'Consider the result of this simple addition at your own peril! ')
            # # Case neither normalized requires no warning
            # elif not (first.get_flags('sweeps_normalized') or first.get_flags('dwell_time_normalized')):
            #     warnings.warn('Averaging two regions that were not normalized.'

            if not ((first_rel_weight==1) and (second_rel_weight==1)):
                warnings.warn('Performin addition with relative weights. Absolute counts are naively multiplied by those!')

            counts = (first.get_data(y_data) * first_rel_weight) + (second.get_data(y_data) * second_rel_weight)

        new_region_info[Region.info_entries[2]] = new_sweeps_number
        new_region_info[Region.info_entries[6]] = new_dwell_time
        new_region = Region(first.get_data('energy'), counts,
                            add_dimension_flag=False,
                            add_dimension_data=None,
                            info=new_region_info, conditions=None,
                            excitation_energy=first.get_excitation_energy(),
                            id_=f"{first.get_id()} {math} {second.get_id()}",
                            fermi_flag=first.get_flags(flagname=Region.region_flags[2]),
                            flags=new_region_flags)
        new_region.add_correction(f"Math: {first.get_id()} {math} {first.get_id()}")

        new_region.set_relative_weight(new_rel_weight)
        
        assert first.config == second.config, 'The regions have different configurations!'
        new_region.config = first.config
        return new_region

    def filter_sweeps(self, sweep_indices, rename=True):
        """Creates a new region that only contains the indicated sweeps, possibly renaming the region to be called previous_name+_sweeps_{sweep_indices}

        :param sweep_indices: an iterable that specifies the indices of the sweeps to keep.
        :return: A new region object with a subset of the sweeps. The new 'final' column is an average of the given sweeps.
        """

        # Determine shapes and initialize stuff
        N = len(self.get_data("counts"))
        M = len(sweep_indices)

        # How many unique column names are there?
        col_type_names = [col for col in self.get_data_columns() if
                          not col[-1].isdigit()]  # counts, final, energy, ... (without digits)
        col_type_names.remove('energy')

        col_addim_names = []  # added dimensions
        for col_type in col_type_names:
            col_addim_names.append([col_type + str(i) for i in sweep_indices])

        relevant_sweeps = self.get_data(col_addim_names[col_type_names.index('counts')]) # .get(col_addim_names[col_type_names.index('counts')])
        if relevant_sweeps is None:
            raise ValueError('No sweeps left after filtering!')
        new_total_counts = relevant_sweeps.sum(axis=1) # .values
        


        if rename:
            new_name = self.get_id() + '_sweeps_' + str(sweep_indices)
        else:
            new_name = self.get_id()
            
        # Make a new region from it
        new_region = Region(energy=self.get_data('energy'), counts=new_total_counts,
                            add_dimension_flag=M > 1, add_dimension_data=None if M == 1 else relevant_sweeps.T, # .values.T
                            info=self.get_info(), conditions=self.get_conditions(),
                            excitation_energy=self.get_excitation_energy(),
                            id_=new_name,
                            fermi_flag=self.get_flags(Region.region_flags[2]), flags=self.get_flags())

        for c, colname in enumerate(col_type_names):
            # if colname in ['counts']: continue
            for i,addcol in enumerate(col_addim_names[c]):
                new_region.add_column(colname+str(i), self.get_data(addcol), overwrite=True)
            if not colname in ('counts'):
                new_region.add_column(colname, self.get_data(col_addim_names[c]).mean(axis=1), overwrite=True)
            else:
                new_region.add_column(colname, self.get_data(col_addim_names[c]).sum(axis=1), overwrite=True)

        new_region._applied_corrections = copy.deepcopy(self._applied_corrections)
        # new_region._flags_backup = copy.deepcopy(self._flags_backup)
        new_region.config = self.config
        return new_region
    
    def drop_sweeps(self, sweep_indices:list[int], rename=False):
        """
        Similar to filter_sweeps, but drops the given sweeps instead of keeping them.

        :param sweep_indices: an iterable that specifies the indices of the sweeps to drop.
        :returns: A new region object with a subset of the sweeps. The new 'final' column is an average of the given sweeps.
        """
        
        # Determine shapes and initialize stuff
        M = self._add_dimension_scans_number

        all_sweep_indices = list(range(M))
        # drop the indices
        new_sweep_indices = [i for i in all_sweep_indices if i not in sweep_indices]
        # Print how many indices were dropped
        print(f'Region {self._id}: Dropped {len(all_sweep_indices) - len(new_sweep_indices)} of {len(all_sweep_indices)} sweeps.')
        
        return self.filter_sweeps(new_sweep_indices, rename=rename)
        
    def get_integral(self, en_limits = [None,None], y_data = 'final', average = False, limit_warning = False, estimate_error=False):
            """Returns the region integral.
            
            Note on uncertainty calculation: When there are only few data points (i.e. 5) remaining in the  window the uncertainty might be unreliable.

            Parameters
            ----------
            en_limits : list, optional
                The energy limits between which to integrate, by default [None,None], implying the entire region
            y_data : str, optional
                Which data field to draw from, by default 'final'
            average : bool, optional
                If set to true, returns the average value instead of the integral; by default False
            limit_warning : bool, optional
                If set to true, displays a warning message when the energy limits are outside the range of the x-axis values; by default False
            estimate_error : bool, optional
                If set to true, estimates the uncertainty of the integral; by default False

            Returns
            -------
            integral : float or numpy.ndarray
                The calculated integral or average value.
            uncertainty : float or numpy.ndarray, optional
                The estimated uncertainty of the integral, only returned if estimate_error is set to True.
            """
            enax = self.get_data('energy')
            ydata = self.get_data(y_data)

            if en_limits[0] is None:
                en_limits[0]=np.min(enax)
            if en_limits[1] is None:
                en_limits[1]=np.max(enax)
            
            en_limits = np.array(np.sort(en_limits), dtype = float) # Sort energy limits 

            if (en_limits[0]<np.min(enax)) or (en_limits[0]>np.max(enax)):
                if limit_warning: warnings.warn(f'Lower limit of en_limits ({en_limits}) was smaller than smallest x-axis value of {np.min(enax)}. Using that instead.')
                en_limits[0]=np.min(enax)
            if (en_limits[1]>np.max(enax)) or (en_limits[1]<np.min(enax)):
                if limit_warning: warnings.warn(f'Upper limit of en_limits ({en_limits}) was larger than largest x-axis value of {np.max(enax)}. Using that instead.')
                en_limits[1]=np.max(enax)
                
            # In order to make the integral continuous over different choice of limits between axis indizes...
            indizes = (enax >= en_limits[0]) & (enax<=en_limits[1])
            trapz_limits = np.min(enax[indizes]), np.max(enax[indizes]) # these might be slightly narrower than what was demanded
            
            integral_mid = sc.integrate.trapezoid(y=ydata[indizes], x=enax[indizes])
            
            # Make up for delta between x steps if it is appreciable
            if np.sum(np.abs(np.array(trapz_limits)-np.array(en_limits))) > 1e-7:
                f = sc.interpolate.interp1d(x=enax, y=ydata, kind='slinear')
                integral_left, _ = sc.integrate.quad(f, trapz_limits[0], en_limits[0])
                integral_right, _ = sc.integrate.quad(f, trapz_limits[1], en_limits[1])
            
                integral = integral_left + integral_mid + integral_right
            else:
                integral = integral_mid
                
            if average:
                integral = integral / (en_limits[1] - en_limits[0])
                
            if estimate_error:
                uncertainty_area = np.std(ydata[indizes]* np.abs(enax[1] - enax[0]))/np.sqrt(len(enax[indizes])-1) # std of points (scaled with dE) reduced to bias-corrected std of mean
                
                # Here I compare how much the trapezoidal integration deviated from the simple scaled summation and scale the uncertainty by that margin
                reproduce_area_directly = np.sum(ydata[indizes])*(enax[1] - enax[0]) 
                if (np.abs((reproduce_area_directly/integral_mid)-1) > 0.5) and np.abs(reproduce_area_directly - integral_mid) > 0.02:
                    raise RuntimeError(f'More than 50% deviation of estimates - something strange? Values repr/orig: {reproduce_area_directly}, {integral_mid}')
                uncertainty_area /= (reproduce_area_directly/integral_mid)
                reproduce_area_directly /= (reproduce_area_directly/integral_mid)
                assert np.abs((reproduce_area_directly/integral_mid)-1) < 0.001, 'They should be equal now!'

                # The additional statistics from the sides is ignored since I am not sure how to scale it
                uncertainty = uncertainty_area
                
                if average:
                    uncertainty /= (en_limits[1] - en_limits[0]) # divide by DletaE to get the average value
                
            #If energy axis is inverted (binding energy), the integral will have come out negative
            if (enax[1]<enax[0]):
                integral = -integral
                if estimate_error:
                    uncertainty = np.abs(uncertainty)
            
            if estimate_error:
                return integral.flatten(), uncertainty.flatten()
            else:
                return integral.flatten()
        
    def get_sum(self, en_limits = [None,None], y_data = 'final'):
        """Returns the sum of column y_data within the limits of the energy axis en_limits.
        Parameters:
            en_limits list[float, float]: list of (energy_minimum, energy_maximum) where to look
            y_data (str): the name of the column where to get the data from
        """
        enax = self.get_data('energy')
        
        if en_limits[0] is None:
            en_limits[0]=np.min(enax)
        if en_limits[1] is None:
            en_limits[1]=np.max(enax)
        indizes = (enax>np.min(en_limits))&(enax<np.max(en_limits))
        
        return np.sum(self.get_data(y_data)[indizes])

    def get_max(self, en_limits = [None,None], y_data = 'final'):
        """Returns the maximum of column y_data within the limits of the energy axis en_limits.
        Parameters:
            en_limits list[float, float]: list of (energy_minimum, energy_maximum) where to look
            y_data (str): the name of the column where to get the data from
        """
        enax = self.get_data('energy')
        
        if en_limits[0] is None:
            en_limits[0]=np.min(enax)
        if en_limits[1] is None:
            en_limits[1]=np.max(enax)
            
        indizes = (enax>np.min(en_limits))&(enax<np.max(en_limits))
        
        return np.max(self.get_data(y_data)[indizes])
    
    def plot_fit_result(self, axes=None, data=False, components=True, component_colors = None, residuals=False,
                        offset=0, label_components = False, show_bg=None, multiply = False, **kwargs):
        """
        Plot the regions fit results

        Args:
            axes (axes object, optional): axes to plot in. Defaults to current axes.
            data (bool, optional): Plot the raw data? Defaults to True. Can also be a dict with keyword arguments to plot the data with.
            components (bool, or kwargs optional): Plot individual components? Defaults to True.
            component_colors (list): colors for components; defaults are defined as a parameter of the plotter
            residuals (bool, optional): Plot residuals.
            label_components (bool, optional): Label the components? Defaults to False.
            show_bg (bool, optional): Show the background? Defaults to True if components = True
        """
        assert self.fitter_object is not None, f'No fit result found for region {self._id}.'
        fx, fy = self.fitter_object.get_virtual_fitline(num = multiply, multiply = bool(multiply), usebg=True)
        show_bg = components if show_bg is None else show_bg
        
        if axes is None:
            axes = plt.gca()
        else:
            plt.sca(axes)
        
        p=plt.plot(fx,fy+offset, **kwargs)
        
        if components:
            kwa = dict(alpha=0.5)
            if type(components) is dict:
                kwa.update(components) # join default and given keyword arguments
            
            self.plot_fit_result_components(axes=axes,offset=offset,component_colors=component_colors, 
                                            label_components=label_components, multiply=multiply, **kwa)
        
        if data:
            if type(data) is dict:
                kws = data
            else:
                kws = dict(marker='.', linestyle='')
                
            if not (('color' in kws.keys()) or ('c' in kws.keys())):
                kws['color'] = p[0].get_color()
            self.plot(**kws)
        
        if show_bg:
            if type(show_bg) is dict:
                kws = show_bg
            else:
                kws = dict(color='k', alpha=0.5, lw=0.5)
            bg_x, bg_y = self.fitter_object.get_virtual_bg(num = multiply, multiply = bool(multiply))
            plt.plot(bg_x, bg_y+offset, **kws)

        if residuals:
            if type(residuals) is dict:
                kws = residuals
            else:
                kws = dict(color='k', ls=':', lw=0.5)
                
            fx, fy = self.fitter_object.get_virtual_fitline(num = 1, multiply = False, usebg=True)
            res = self.get_data('final')-fy
            plt.plot(fx, res+offset, **kws)

    def plot_fit_result_components(self, axes=None, offset=0,component_colors=None,label_components=False, multiply = False, **kwargs):
        """
        Plot the fit results of Peaks in this region

        Args:
            axes (_type_, optional): axes to plot in. Defaults to current axis. 
            offset (float): an offset to add to y data. Default is 0
            multiply (int): wether to multiply the fitted peak curves with a factor to make them appear smooth. multiply serves as both the boolean and the factor.
            label_components (bool, optional): Label the components? Defaults to False.
        """
        assert self.fitter_object is not None, f'No fit result found for region {self._id}.'
        assert type(self.fitter_object) is specqp.Fitter
        fx, bg_y = self.fitter_object.get_virtual_bg(num = multiply, multiply = bool(multiply))#num=10, multiply=True

        if axes is None:
            axes = plt.gca()
        else:
            plt.sca(axes)
                        
        if component_colors is None:
            if self.config.component_colors is None:
                raise ValueError('Please provide component colors either in the config or directly as an argument!')
            else:
                component_colors = self.config.component_colors
            
        for i,peak in enumerate(self.fitter_object.get_peaks()):
            peak_y = peak.get_virtual_peak(num = multiply, multiply = bool(multiply))[1]
            
            axes.fill_between(fx, peak_y+offset+bg_y,y2=offset+bg_y,label = peak._id if label_components else None, color = component_colors[i], **kwargs)
    
    def plot_sweeps_map(self, axes=None, y_data='final', **kwargs):
        """
        Plot the sweeps of the region in a color map.

        Args:
            axes (axes object, optional): axes to plot in. Defaults to current axes.
            y_data (str, optional): The column to use for plotting. Defaults to 'final'.
        """
        if axes is None:
            axes = plt.gca()
        else:
            plt.sca(axes)

        sweep_list = range(self._add_dimension_scans_number)

        # Plot the sweeps
        axes.pcolormesh(sweep_list, self.get_data('energy'), self.get_sweep_data(coltype=y_data), **kwargs)
        plt.xlabel('Sweep number')
        plt.ylabel('Energy (eV)')
        plt.title(f'Sweeps of {self._id}')
        return axes
            
    def get_sweep_data(self, coltype='final'):
            """Retrieve the data for individual sweeps based on the specified column type.

            Parameters:
                coltype (str): The type of column to retrieve. Default is 'final'. Possible values are 'counts', 'final', 'sweepsNormalized', 'dwellNormalized'.

            Returns:
                (pd.DataFrame): The data for individual sweeps based on the specified column type.

            Raises:
                AssertionError: If the specified column type is not one of the allowed values.
            """
            
            assert coltype in ['counts', 'final', 'sweepsNormalized', 'dwellNormalized'], f'Unknown column type {coltype}'
            
            # extract data as pandas df
            dset = self.get_data()
            
            # get columns for individual sweeps
            final_columns = [col for col in dset.columns if coltype in col and col != coltype] # all with an integer in the end, but not the aggregate column
            
            # if final_columns is now empty, then there was just one sweep, so we return the coltype entry
            if len(final_columns) == 0:
                return dset[coltype]
            else:
                return dset[final_columns]
    
class Sequence:
    """
    A class representing a one set of regions acquired together.

    Attributes:
    - name (str): The name of the sequence.
    - regions (list[Region]): A list of Region objects that make up the sequence.
    - config (ExperimentConfig): The configuration for the experiment associated with the sequence.
    - region_names (list[str]): A list of names for each region in the sequence.
    - core_levels (list[str]): A list of core levels for each region in the sequence.
    - number_of_sweeps (int): The number of sweeps in the sequence.
    - sweep_times (pd.date_range): A date range representing the sweep times in the sequence.
    - start (pd.Timestamp): The start timestamp of the sequence.
    - end (pd.Timestamp): The end timestamp of the sequence.

    Methods:
    - __init__(self, config: ExperimentConfig, to_load, name=None, update_rt=None, group_id=None) -> None:
        Initializes a Sequence instance.
    - _correct_filename(datadir, file_to_load, prefix: str) -> str:
        Allows to give the filename either as integer, or as a string with or without .txt in the end.
    - __add__(self, other, enforce_correspondence=True, combine_by='auto', ignore_rel_weight=True):
        Allows for adding two Sequence objects together by adding each corresponding region using region.__add__
    - plot(self, *args, **kwargs):
        Plots the sequence using the plotter defined in the configuration.
    - plot_sweeps(self, axes=None, y_data='final', colormap='tab20b', sweep_list=None, **kwargs):
        Plots the sweeps of the sequence using the plotter defined in the configuration.
    - apply_to_all(self, fun, *args, **kwargs):
        Applies a function to all regions in the sequence.
    - apply_by_region_name(self, fun, region_names: list[str], *args, **kwargs):
        Applies a function to specific regions in the sequence based on their names.
    - region_name_lookup(self, lookup_name):
        Looks up the exact region name based on a partial or full name.
    - get_region(self, region_name: str) -> Region:
        Retrieves a specific region from the sequence based on its name.
    - get_meta(self, df_index=None):
        Creates a pd.DataFrame that contains the list of Regions, Start and End Timestamps and certain parameters as defined in Experiment.rt_config.
    - _correct_filename(datadir, file_to_load, prefix: str) -> str:
        Allows to give the filename either as integer, or as a string with or without .txt in the end.
    - __add__(self, other, enforce_correspondence=True, combine_by='auto', ignore_rel_weight=True, new_name=None):
        Allows for adding two Sequence objects together by adding each corresponding region using region.__add__
    - __deepcopy__(self, memo):
        The deep copy operator - it avoids duplicating the config, a static object.

    """

    name: str
    regions: list[Region]
    config: ExperimentConfig
    region_names: list[str]
    core_levels: list[str]
    number_of_sweeps: int
    sweep_times: pd.date_range
    start: pd.Timestamp
    end: pd.Timestamp

    def __init__(self, config: ExperimentConfig, to_load, name=None, update_rt=None, group_id=None) -> None:
        """
        Initializes a Sequence instance.

        :param config: ExperimentConfig object defining parameters that do not change (frequently) during the experiment.
        :param to_load: Either a file name (int or string) or a list of regions.
        :param name: Name to assign to the sequence (optional).
        :param update_rt: Check whether to update the run table in the config or not
        :param group_id: Parameter to identify the group that needs to be loaded in a specs .xy file.
        """
        self.name = name
        self.config = config
        start_end_defined = False
        loading_from_file = None
        correct_pe = True
        # Load from data
        if type(to_load) in (str, int):
            loading_from_file = True
            filename = self._correct_filename(config.datadir, to_load, prefix=config.prefix)
            if filename[-4:] == '.txt':
                self.regions = load_scienta_txt(filename=filename)
                self.start, self.end = self.start_end(filename)
                start_end_defined = True
            else:
                assert group_id is not None, "Can only load XY files if you give me a group id. If there is only one group its safe to say 0 ;)"
                update_rt = False # we do not have working time stuff yet
                correct_pe = False # our specs beamtime has multiple excitation energies in one sequence..because SXPS reasons
                self.regions = load_specs_xy(filename, group_id)
                
            # If not given, generate a name for the sequence from the filename
            if name is None:
                name = str(self._correct_filename(datadir='/', file_to_load=to_load, prefix=config.prefix)[1:-4])

        # alternatively generate directly from a given list of regions
        elif type(to_load) is list and type(to_load[0] is Region):
            loading_from_file = False
            self.regions = to_load
            if name is None:
                warnings.warn('No explicit name given for new sequence. Naming it Unnamed sequence')
                name = 'Unnamed sequence'
        else:
            raise ValueError(f'Invalid parameter to_load: {to_load}')
        
        self.name = str(name)  # Save out the region names separately for convenience
        self.region_names = [reg.get_id().split(' : ')[1] for reg in self.regions]
        self.core_levels = [regname.split('_')[0] for regname in self.region_names]

        # Check for doubles in regions
        doubles = set([r for r in self.region_names if self.region_names.count(r) > 1])
        if len(doubles)>0:
            raise ValueError(f'Found doubled regions in this sequence. Do not do this! Doubles: {doubles}')

        ## apply basic corrections only if loading from file:
        if loading_from_file:
            for region in self.regions:
                if self.config.binding:
                    if region.is_binding() and correct_pe:
                        # Data saved as binding but refering to a different photon energy than in config
                        region.invert_to_kinetic()
                        region.set_excitation_energy(config.photon_energy)
                        region.invert_to_binding()
                    region.invert_to_binding()
                else:
                    region.invert_to_kinetic()
                    region.set_excitation_energy(config.photon_energy)

                if 'energy_shift' in config.additional_params:
                    ES = config.energy_shift
                    region.correct_energy_shift(ES)
                    region.add_correction(f"Energy shift corrected by {ES} eV")

                if self.config.normalize_by_sweeps:
                    region.normalize_by_sweeps()
                    region.make_final_column("sweepsNormalized", overwrite=True)
                    region.add_correction(f"Normalized by {region.get_info('Sweeps Number')} sweeps")
                if self.config.normalize_by_dwell_time:
                    region.normalize_by_dwell_time()
                    region.make_final_column("dwellNormalized", overwrite=True)
                    region.add_correction(f"Normalized by {region.get_info('Dwell Time')} dwell time")
            if update_rt is None: 
                update_rt = self.config.auto_load_run_table
            if update_rt and self.config.datadir_unset_warned == False:
                rt_name = str(self._correct_filename(datadir='/', file_to_load=to_load, prefix=config.prefix)[1:-4]) # essentially run id
                try:
                    self.config.update_run_table(rt_name, self)
                except Exception as e:
                    warnings.warn(f'Unable to update run table while generating sequence {self.name}. Failed loading {rt_name}. The error was: {e}')
        
                    
        # Assign its own config to each region
        for region in self.regions:
            region.config = self.config
            
        # Check each region for number of sweeps, assert that they are all the same and save it as an attribute
        sweep_numbers = [region._add_dimension_scans_number for region in self.regions]
        if not len(set(sweep_numbers)) == 1:
            if not (self.config.normalize_by_sweeps and self.config.normalize_by_dwell_time):
                warnings.warn(f'Not all regions have the same number of sweeps - normalizations might be incorrect! Sweeps: {set(sweep_numbers)}')
        self.number_of_sweeps = sweep_numbers[0]
        if start_end_defined: self.sweep_times = pd.date_range(self.start, self.end, periods=self.number_of_sweeps+1, inclusive='left')
        else: self.sweep_times = None
    
    def __deepcopy__(self, memo):
        """The deep copy operator - it avoids duplicating the config, a static object.
        """
        new_obj = object.__new__(type(self))
        all_members = vars(self).copy()
        del all_members['config']
        
        for key, value in all_members.items():
            setattr(new_obj, key, copy.deepcopy(value, memo))
        assert type(self.config) is ExperimentConfig, "Thats bad."
        new_obj.config = self.config
        return new_obj

    def get_meta(self, df_index=None):
        """
        Creates a pd.DataFrame that contains the list of Regions, Start and End Timestamps and
        certain parameters as defined in Experiment.rt_config
        
        Args:
            df_index (str): The index to be used for the DataFrame. If not provided, the name of the object will be used.
        
        Returns:
            pd.DataFrame: The DataFrame containing the metadata.
        """
        assert hasattr(self, "start") and hasattr(self, "start"), "start and end are not defined...."
        if df_index is None:
            df_index = self.name
        regions = ', '.join(self.region_names)
        df = pd.DataFrame(columns=self.config.rt_config, index=[df_index])
        qms = self.config.find_qms(self.start, self.end)
        time_index = qms.get_time_index(self.start, self.end)
        for meta in self.config.rt_config:
            if "Regions" == meta:
                df.loc[df_index, "Regions"] = regions
            elif "Start" == meta:
                df.loc[df_index, "Start"] = self.start
            elif "End" == meta:
                df.loc[df_index, "End"] = self.end
            else: # always write regions and start and end. If things go bad below this - well we tried!
                try:
                    val = qms.avg_time(meta, time_index)
                    df.loc[df_index, meta] = val
                except Exception as e:
                    warnings.warn(f'QMS data lookup not successful for run {df_index} / sequence {self.name}. The error was: {e}')
        return df
    
    @staticmethod
    def _correct_filename(datadir, file_to_load, prefix: str) -> str:
        """
        Allows to give the filename either as integer, or as a string with or without .txt in the end.
        :param datadir:
        :param file_to_load:
        :param prefix:
        :return:
        """
        if datadir[-1] is not ('/' or '\\'):
            datadir = datadir + '/'
        if type(file_to_load) is str:
            if file_to_load[-4:] == '.txt':
                if prefix in file_to_load:
                    return datadir + file_to_load
                else:
                    return datadir + prefix + file_to_load
            elif file_to_load[-3:] == '.xy':
                return datadir + file_to_load
            else:
                return datadir + f'{file_to_load}.txt'
        elif type(file_to_load) is int:
            return datadir + prefix + str(file_to_load).rjust(4, '0') + '.txt'
        else:
            raise ValueError(
                f'Cannot generate a valid filename from given s{type(file_to_load)} value ' + str(file_to_load))

    def __add__(self, other, enforce_correspondence=True, combine_by='auto', ignore_rel_weight=True, new_name=None):
        """
        Allows for adding two Sequence objects together by adding each corresponding region using region.__add__

        :param other:
        :param enforce_correspondence:
        :param combine_by: EITHER 'auto', 'addition' or 'average'
        :param new_name: If defined the new name is this otherwise it is "self.name + other.name"
        :return:
        """
        # Ensure that the sequences have the same configuration
        assert self.config == other.config, 'Can only add sequences with the same config'

        # Create a mapping of region names to indices for both sequences
        self_region_map = {name: i for i, name in enumerate(self.region_names)}
        other_region_map = {name: i for i, name in enumerate(other.region_names)}

        # Initialize a list to store the merged regions
        new_regions = []
        merged_region_names = []

        # Iterate over the regions in self and add them to new_regions
        for name in self.region_names:
            self_index = self_region_map[name]
            other_index = other_region_map.get(name, None)  # Check if the region exists in other

            if other_index is None:
                # If the region does not exist in other
                if enforce_correspondence:
                    raise ValueError(f'Region {name} not found in sequence {other.name}')
                else:
                    # add only the region from self
                    merged_region_names.append(name)
                    new_regions.append(self.regions[self_index])

            else:
                # Select the correct combine_finction
                combine_function = None
                if combine_by == 'addition':
                    combine_function = self.regions[self_index].addition
                elif combine_by == 'average':
                    combine_function = self.regions[self_index].average
                elif combine_by == 'auto':
                    combine_function = self.regions[self_index].__add__

                # If the region exists in other, merge the regions from both sequences
                if combine_by == 'auto':
                    merged_region = combine_function(other.regions[other_index])
                else:
                    merged_region = combine_function(other.regions[other_index],
                                                     ignore_rel_weight=ignore_rel_weight)
                new_regions.append(merged_region)
                merged_region_names.append(name)

        # Iterate over the regions in other that are not in self and add them to new_regions
        for name in other.region_names:
            if name not in self.region_names:
                if enforce_correspondence:
                    raise ValueError(f'Region {name} not found in sequence {other.name}')
                else:
                    other_index = other_region_map[name]
                    new_regions.append(other.regions[other_index])
                    merged_region_names.append(name)

        # Create a new Sequence instance with the merged regions
        summed_sequence = Sequence(self.config, new_regions, name=new_name if new_name else self.name + '+' + other.name)
        summed_sequence.region_names = merged_region_names

        return summed_sequence
    
    def binn_enaxis(self, N: int, regions='all'):
            """
            Bins the energy axis of the regions.

            Parameters:
                N (int): The number of bins to divide the energy axis into.
                regions (str or list, optional): The regions to bin. Defaults to 'all'.
                    If 'all', bins all regions.
                    If a list of region names is provided, bins only the specified regions.
            """
            
            if type(regions) is list:
                regions = [self.get_region(reg) for reg in regions]
            if regions == 'all':
                regions = self.regions
            elif type(regions) is str:
                regions = [self.get_region(regions),]
                
            for reg in regions:
                reg.binn_enaxis(N)
        
    
    def __sub__(self, other: 'Sequence', enforce_correspondence=True, combine_by='auto', ignore_rel_weight=True):
        """Allows for subtracting two Sequence objects together by *-1 on each region and using  sequence.__add__. 

        Hint: If you want to do this for dichroism use combine_by='addition'.
        
        Params
            other:
            enforce_correspondence:
            combine_by: EITHER 'auto', 'addition' or 'average'
        """
        # Ensure that the sequences have the same configuration
        assert self.config == other.config, 'Can only add sequences with the same config'

        negated_other = copy.deepcopy(other)
        negated_other.apply_to_all(poleval.processing.multiply_by_factor, -1)

        return self.__add__(negated_other, enforce_correspondence=True, combine_by='addition', ignore_rel_weight=True, new_name=self.name + '-' + other.name)

    def plot(self, *args, **kwargs):
        """
        Plots the sequence using the plotter defined in the configuration.
        """
        return self.config.plotter.plot(self, *args, **kwargs)

    def plot_sweeps(self, axes=None, y_data='final', colormap='tab20b', sweep_list=None, **kwargs):
        """
        Plots the sweeps of the sequence using the plotter defined in the configuration.

        :param axes: onto which axes to plot this.
        :param y_data: which column to use.
        :param colormap: The colormap to plot
        :param sweep_list: potentially selecting a subset of sweeps
        :param kwargs:
        :return: Axes where we plotted on.
        """
        return self.config.plotter._plot_sequence_sweeps(
            self, axes=axes,  y_data= y_data, colormap = colormap,
            sweep_list=sweep_list, **kwargs)
        
    def plot_sweeps_map(self, y_data='final', **kwargs):
        """
        Plots the sweeps of the sequence as colormaps. This is primarily intended to identify faulty sweeps that can then be dropped using filter_sweeps or drop_sweeps.

        Parameters:
            y_data (str): The type of data to plot. Default is 'final'.
            **kwargs: Additional keyword arguments to be passed to plt.pcolormesh().

        Returns:
            axes: The matplotlib axes object.

        """
        rawdat = self.get_sweep_data(y_data)
        nplots = len(rawdat.keys())
        _, axes = plt.subplots(1, nplots, figsize=(3*nplots, 3))
        for i, key in enumerate(rawdat.keys()): # Iterate through the regions
            if nplots ==1:
                plt.sca(axes)
            else:   
                plt.sca(axes.flatten()[i])
            plt.pcolormesh(np.arange(self.number_of_sweeps), self.get_region(key).get_data('energy'), rawdat[key].values, **kwargs)
            plt.xlabel('Sweep index')
            plt.ylabel('Energy (eV)')
            plt.title(key)
        plt.tight_layout()
        return axes

    def plot_qms(self, axes=None):
        """
        Creates or takes an axes list and plots metainfo from the QMS as timetraces accordingly.
        By definition, we make a 3x3 plot so up to 9 cols are plotted.

        Parameters:
            axes (list of matplotlib.axes.Axes, optional): List of axes to use for plotting. If not provided, a new 3x3 grid of axes will be created.

        Returns:
            list of matplotlib.axes.Axes: List of axes used for plotting.

        """
        qms = self.config.find_qms(self.start, self.end)
        start, end = qms.get_time_index(self.start, self.end)
        if axes is None:
            fig, axs = plt.subplots(3,3, sharex=True) # experience: we only need 9 graphs
            axs = axs.flatten()
        df = qms.df.iloc[start:end]
        for ax, col in zip(axs, list(self.config.rt_config.keys())[3:]): # dirty trick: we assume that our first rt_config_keys exist and that only number 4 to end is relevant
            ax.plot(df.Timestamp, df.__getattr__(col)) 
            ax.set_title(col)
        plt.tight_layout()
        return axes
    
    def apply_to_all(self, fun, *args, **kwargs):
        """
        Applies a function to (potentially) all regions in the sequence. See except_for presence in kwargs below.

        :param fun: function to apply
        :param args: args to that function
        :param kwargs: kwargs to that function
        kwargs can contain except_for which will remove a (partial) region name from the list of regions and then apply to the rest
        :return:
        """
        exceptions = []
        if "except_for" in kwargs:
            except_for = kwargs["except_for"]
            assert specqp.helpers.is_iterable(except_for), "You need to submit a list of (partial) names"
            for partial_name in except_for:
                exceptions.append(self.region_name_lookup(partial_name))
            
            
        for region_name in self.region_names:
            if region_name not in exceptions:
                fun(self.get_region(region_name), *args, **kwargs)
        return self

    def apply_by_region_name(self, fun, region_names: list[str], *args, **kwargs):
        """
        Applies a function to specific regions in the sequence based on their names.

        :param fun: function to apply
        :param region_names: string or list of strings for single or multiple regions to be removed from this function apply
        :param args: args to that function
        :param kwargs: kwargs to that function
        :return:
        """
        if type(region_names) is str:
            rname_full = self.region_name_lookup(region_names)
            region = self.get_region(rname_full)
            fun(region,*args,**kwargs)
        else:
            for rname in region_names:
                rname_full = self.region_name_lookup(rname)
                region = self.get_region(rname_full)
                fun(region,*args,**kwargs)
        return self
        
    def region_name_lookup(self, lookup_name):
        """
        Looks up the exact region name based on a partial or full name.

        :param lookup_name: partial or full name of a region
        :return:
        """
        if lookup_name in self.region_names:
            # Exact match found
            return lookup_name
        else:
            # warnings.warn('No exact match found, attempting partial match.')
            for rname in self.region_names:
                if lookup_name in rname:
                    return rname
            raise ValueError(f'Requested region {lookup_name} not found in regions: {self.region_names}')

    def get_region(self, region_name: str) -> Region:
        """
        Retrieves a specific region from the sequence based on its name.

        :param region_name:
        :return:
        """
        exact_region_name = self.region_name_lookup(region_name)
        return self.regions[self.region_names.index(exact_region_name)]

    def drop_regions(self, regions_to_drop, new_name = None, verbose=True, inplace = False):
        """
        Drops one or more regions from the sequence.
        This function is intended to provide a shorthand to plot that one sequence with more regions into a plot with less regions.

        Parameters
        ----------
            regions_to_drop : str or list[str],    regions to drop
            new_name: str, name for the returned edited sequence. Defaults to current name
            inplace: bool, defaults to false
            
        Returns
        -------
            Sequence    copy of the sequence with dropped regions
        """
        
        # In case some DAU (like me) supplies not a list but a single name, make it a list
        if type(regions_to_drop) is str:
            regions_to_drop = [regions_to_drop,]
            
        # Make sure they are all full and correct region names
        regions_to_drop = [self.region_name_lookup(regname) for regname in regions_to_drop]
        
        remaining_regions = [regname for regname in self.region_names if not regname in regions_to_drop]
        
        if new_name is None:
            new_name = self.name
        new_sequence = Sequence(self.config, [self.get_region(regname) for regname in remaining_regions], name = new_name)

            
        if inplace:
            self.regions = new_sequence.regions
            self.region_names = remaining_regions
        
        if verbose:
            if inplace:
                print(f'Returning shortened sequence.')
            else:
                print('Modifying Sequence in place and returning it.')
            print(f'Dropping regions: {regions_to_drop}, keeping regions: {remaining_regions}')

        return new_sequence

    def filter_regions(self, regions_to_keep: list, verbose=True, inplace=False):
        """Filters out the specified regions and keeps only those.

        Args:
            regions_to_keep (list): A list of regions to keep.
            verbose (bool, optional): Whether to print verbose output. Defaults to True.
            inplace: bool, defaults to false

        Returns:
            DataFrame: The filtered DataFrame with only the specified regions.
        """
        assert isinstance(regions_to_keep, list), "Only lists allowed"
        regions_to_drop = copy.deepcopy(self.region_names)
        [regions_to_drop.remove(r) for r in regions_to_keep if r in self.region_names]
        return self.drop_regions(regions_to_drop, verbose=verbose, inplace=inplace)

    def get_region_index(self, region_name: str) -> Region:
        """Returns the index of a (partial) region name.

        Args:
            region_name (str): The name of the region.

        Returns:
            int: The index of the region.

        Raises:
            ValueError: If the requested region is not found in the list of regions.

        """
        if region_name in self.region_names:
            for i, rname in enumerate(self.region_names):
                if region_name == rname:
                    return i
        else:
            warnings.warn('No exact match found, attempting partial match.')
            for i, rname in enumerate(self.region_names):
                if region_name in rname:
                    return i
            raise ValueError(f'requested region {region_name} not found in regions: {self.region_names}')

    def normalize_to_region(self, reference_region: str, en_limits=[None, None], norm_by='max', y_data_normregion='final'):
        """Normalizes the sequence to one reference region in the energy window en_limits by one of the allowed_norms specified below.

        Args:
            reference_region (str): The name of the reference region to normalize to.
            en_limits (list, optional): The energy limits for the normalization. Defaults to [None, None].
            norm_by (str, optional): The normalization method to use. Must be one of the allowed_norms 'max', 'sum', or 'integral'. Defaults to 'max'.
            y_data_normregion (str, optional): y_data column which the reference region looks at, defaults to 'final'; Changing the write-column is not implented.

        Returns:
            self: The updated instance of the data handler.

        Raises:
            ValueError: If en_limits is not in the format [float, float].
            KeyError: If norm_by is not one of the allowed_norms.
            ValueError: If normto is 0, None, or NaN.
            UserWarning: If normto is a negative value.

        """
        allowed_norms = ['max', 'sum', 'integral']
        reference_region = self.region_name_lookup(reference_region)

        if not specqp.helpers.is_iterable(en_limits):
            raise ValueError('Make sure en_limits has the format [float, float]!')

        if norm_by == 'max':
            normto = self.get_region(reference_region).get_max(en_limits=copy.copy(en_limits), y_data=y_data_normregion)
        elif norm_by == 'sum':
            normto = self.get_region(reference_region).get_sum(en_limits=copy.copy(en_limits), y_data=y_data_normregion)
        elif norm_by == 'integral':
            normto = self.get_region(reference_region).get_integral(en_limits=copy.copy(en_limits), y_data=y_data_normregion)
        else:
            raise KeyError(f"norm_by must be in {allowed_norms}")

        # Catch some weird cases
        if (normto == 0) or (normto is None) or np.isnan(normto):
            raise ValueError(f'Normto came out as {normto}, which seems wrong. Occurred while normalizing {reference_region} between limits {en_limits}.')
        if normto < 0:
            warnings.warn(f'Normalizing to a negative value({normto}) - is that really what you want to do?')

        self.apply_to_all(poleval.processing.normalize_by_constant, normto)
        return self
    
    def subtract_minimum(self, average_over=5):
        '''Subtracts the minimum from all regions in the sequence, averaging over a number of points.
        
        Args:
            average_over (int): The number of points to average over when calculating the minimum.
        
        Returns:
            self: The modified sequence with the minimum subtracted.
        '''
        self.apply_to_all(poleval.processing.subtract_min, average_over)
        return self
        
    def filter_sweeps(self, sweep_indices, name = None, rename_regions = False, verbose=True):
        """
         :param sweep_indices: an iterable that specifies the indices of the sweeps to keep.
         :param name: (Optional) Name for the new sequence. Defaults to old name+sweep_indices
                                if given 'auto', the new name is old name+sweep_indices
         :return: A new region object with a subset of the sweeps. The new 'final' column is an average of the given sweeps.

        """
        new_region_list = []
        for reg in self.regions:
            new_region_list.append(reg.filter_sweeps(sweep_indices, rename=rename_regions))
            
        if name == 'auto':
            name = self.name + f'_sweeps{sweep_indices}'
        elif name is None:
            name = self.name

        new_seq = Sequence(self.config, new_region_list, name = name)
        if self.sweep_times is not None: 
            new_seq.sweep_times = self.sweep_times[sweep_indices]
            new_seq.start = self.sweep_times[0]
            new_seq.end = self.end if self.number_of_sweeps-1 in sweep_indices else self.sweep_times[np.max(sweep_indices)+1]
        return new_seq
    
    def drop_sweeps(self, sweep_indices, name = None, rename_regions = False, verbose=True):
        """
        Similar to filter_sweeps, but drops the given sweeps instead of keeping them.

        :param sweep_indices: an iterable that specifies the indices of the sweeps to drop.
        :param name: (Optional) Name for the new sequence. Default is to Defaults to the name of the old sequence.
                                if given 'auto', the new name is old name+sweep_indices
        :return: A new region object with a subset of the sweeps. The new 'final' column is an average of the given sweeps.

        """
        new_region_list = []
        for reg in self.regions:
            new_region_list.append(reg.drop_sweeps(sweep_indices, rename=rename_regions))
            
        if name == 'auto':
            name = self.name + f'_sweeps{sweep_indices}'
        elif name is None:
            name = self.name

        new_seq = Sequence(self.config, new_region_list, name = name)
        if self.sweep_times is not None: 
            new_seq.sweep_times = self.sweep_times.drop(self.sweep_times[sweep_indices])
            new_seq.start = self.sweep_times[0]
            new_seq.end = self.end if self.number_of_sweeps-1 in sweep_indices else self.sweep_times[np.max(sweep_indices)+1]
        return new_seq

    def binn_sweeps(self,bins, bins_by_constant_size = False, names = None, return_binedges = False, name_by = 'interval', meta_param=None, include_all_events = True):
        """Divides the sequence into a SequenceGroup split by sweeps.
        Params:
            bins: Either an iterable defining the bin edges or an integer.
            names: names for the new sequences
            bins_by_constant_size: If <bins> is an integer, this decides how to intepret it: 
                                     If True, sweeps are binned into bins with constant size <bins>.
                                     If False, sweeps are divided into <bins> equally sized bins. The last bin always contains the remaining sweeps, 
                                         which means the function generates bins+1 bins if the sweeps are not divisible by bins.
            return_binedges: If True, the function returns the bin edges as a second argument.
            name_by: Can be 'meta', 'interval', 'start', 'stop' or 'mid', and determines the name of the generated sequences if no custom names are given. With 'interval',
                                     the names will be a string, e.g. '1-2'. 'start' and 'stop' will make integers, 'mid' the middle of the bin range index as a float rounded to two digits after the comma. 
                                     'meta' can be used to retrieve metadata from our logs, it mandates the use of the 'meta_param' parameter
            meta_param:  Needs to be a MetaParameters class object in conjunction with name_by='meta'. The default is to use the MetaParameters from Config.meta-param.
            include_all_events: Controls if smaller bins are added if the desired number of bins does not result in equally sized bins. Default is True. Set to false to enforce equally sized bins (with the danger of dropping some).
        Returns: 
            A new SequenceGroup object with the binned regions.
            bin_edges (optional): The bin edges if return_binedges is True.
        """
           
        # Take the minimum number of sweeps that are in all regions
        sweeps = np.min([reg._add_dimension_scans_number for reg in self.regions])

        sub_seqences = []

        if type(bins) is int:
            if bins_by_constant_size:
                sweeps_per_bin = bins
            else:
                sweeps_per_bin = sweeps//bins
                
            # Define bin edges
            binedges = list(np.arange(0,sweeps+1,sweeps_per_bin))
            if binedges[-1]< sweeps-1:
                if include_all_events:
                    binedges.append(sweeps - 1) # include last scan
                    warnings.warn(f'Added an extra, smaller bin at the end. Number of sweeps ({sweeps}) is not divisible by the number/size of bins ({bins}). Bin edges are chosen as: {binedges}')
                else:
                    warnings.warn(f'Last events are being dropped. Number of sweeps ({sweeps}) is not divisible by the number/size of bins ({bins}). Bin edges are chosen as: {binedges}')

        elif specqp.helpers.is_iterable(bins):
            binedges = bins
            assert binedges[-1] < sweeps, f'There are only f{sweeps} sweeps in this sequence. You tried accessing sweep #{binedges[-1]}.'
        else:
            raise TypeError(f'Cannot make sense of the bins argument: {bins}')

        if sweeps == 1:
            warnings.warn('You tried to binn a sequence with only one sweep. Returning the sequence unmodified in a new SG.')
            return SequenceGroup(self.config, [self,])

        if names is not None:
            assert len(names) == len(binedges)-1
        for i,i_start in enumerate(binedges[:-1]):  
            i_stop=binedges[i+1]
            binned_regions = []
            for reg in self.regions:
                nreg = reg.filter_sweeps(range(i_start, i_stop))
                nreg._id = reg.get_id()

                binned_regions.append(nreg)

            if names is None:
                assert name_by in ['interval', 'start', 'stop', 'mid', 'meta']
                if name_by == 'interval':
                    newsname = f'{i_start}-{i_stop}'
                elif name_by =='start':
                    newsname = i_start
                elif name_by =='stop':
                    newsname = i_stop
                elif name_by == 'mid':
                    newsname = np.round((i_start+i_stop)/2,2)
                elif name_by == 'meta':
                    if meta_param is None:
                        if self.config.meta_param is not None:
                            meta_param = self.config.meta_param
                        else:
                            raise ValueError('Meta params are neither specified nor found in the config.')
                    assert isinstance(meta_param, MetaParameters)
                    qms = self.config.find_qms(self.start, self.end)
                    if i_stop < sweeps:
                        t_start, t_stop = self.sweep_times[i_start],  self.sweep_times[i_stop]
                    else:
                        # The last sweep ends with the sequence
                        t_start, t_stop = self.sweep_times[i_start],  self.end
                    time_index = qms.get_time_index(t_start, t_stop)
                    val = qms.avg_time(meta_param.meta, time_index)
                    newsname = f'{val:.{meta_param.precision}f}{meta_param.unit}'
                else: 
                    raise ArithmeticError('Logic has failed - abandon all hope - the Wyrm now rules!')
            else:
                newsname = names[i]
            sub_seqences.append(Sequence(self.config, binned_regions, name = newsname))

        # Check that there are no double names (which would make problems in plotting later) and add index to name if there are any doubles
        all_names = [seq.name for seq in sub_seqences]
        if len(set(all_names)) != len(all_names): 
            all_names = [f'{i}:'+name for i, name in enumerate(all_names)]
        for seq, name in zip(sub_seqences, all_names):
            seq.name = name 
        
        if return_binedges:
            return SequenceGroup(self.config, sub_seqences), binedges
        else:
            return SequenceGroup(self.config, sub_seqences)

    def split_into_sweeps(self, names = None):
        """Divides the sequence into a SequenceGroup split by sweeps.
        

        Parameters:
            names: (str) names for the new sequences
        """
        sub_seqences = []
        for i in range(self.number_of_sweeps):
            binned_regions = []
            for reg in self.regions:
                nreg = reg.filter_sweeps([i])
                nreg._id = reg.get_id()
                binned_regions.append(nreg)
            if names is None:
                newsname = f'sweep_{i}'
            else:
                newsname = names[i]
            sub_seqences.append(Sequence(self.config, binned_regions, name = newsname))
        return SequenceGroup(self.config, sub_seqences)
    
    def get_sweep_data(self, coltype: str ='final') -> dict[str, any]:
        """
        Gather the sweep data of each region in the sequence.
        The returned dictionary keys are the core level names of the regions.
       
        Parameters:
            coltype (str): The column type to use for gathering the sweep data.

        Returns:
            asd (str, Any): The sweep data of each region. 
        
        # Example usage:

        sequence = Sequence(...)

        sweep_data = sequence.get_sweep_data('final')
        """
        return_dict = {}
        for cl in self.core_levels:
            region = self.get_region(cl)
            return_dict[cl] = region.get_sweep_data(coltype)
        
        return return_dict

    def start_end(self, filename: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        """
        Finds the start and end time of the sequence.

        Args:
            filename (str): The path to the file.

        Returns:
            tuple[pd.Timestamp, pd.Timestamp]: A tuple containing the start and end time as pandas Timestamp objects.
        """

        date, time = None, None
        with open(filename) as file:
            for line in file:
                if "Date=" in line:
                    date = line.split("=")[-1].strip()
                    time = file.readline().split("=")[-1].strip()
                    break
        assert date is not None and time is not None, f'Date lookup failed for run {self.name}'
        tz = self.config.timezone
        start = pd.to_datetime(np.datetime64('T'.join((date, time)), 's')).tz_localize(tz)

        end = get_mtime(filename ,tz) # loads in UTC and converts to local time

        return start, end
    
    def rename_regions(self, current_name, new_name):
        """
        Renames the region from current_name to new_name

        Args:
            current_name (str): The current name of the region to be renamed.
            new_name (str): The new name to assign to the region.

        Returns:
            self: The updated instance of the datahandler.

        Raises:
            AssertionError: If the current_name is not found in the region_names list.

        """
        assert current_name in self.region_names

        reg = self.get_region(current_name)

        reg._id = reg._id.split(' : ')[0]+' : '+ new_name
        self.region_names[self.region_names.index(current_name)] = new_name
        return self

    def get_region_integral(self, region_name, en_limits=[None, None], y_data='final', average=False) -> float:
        """
        Returns the integral of a single region or a list of regions.

        Args:
            region_name (str or list): The name of the region(s) to calculate the integral for.
            en_limits (list, optional): Energy limits [min, max] for the integral calculation. Defaults to [None, None].
            y_data (str, optional): The column to use for the integral calculation. Defaults to 'final'.
            average (bool, optional): Whether to calculate the average integral. Defaults to False.

        Returns:
            (float or list): The integral value(s) for the specified region(s).

        Raises:
            ValueError: If en_limits is not in the format [float, float].

        """
        if not specqp.helpers.is_iterable(en_limits):
            raise ValueError('Make sure en_limits has the format [float, float]!')
        if type(region_name) in [list, tuple]:
            integrals = []
            for regname in region_name:
                region_name_correct = self.region_name_lookup(regname)
                integral = self.get_region(region_name_correct).get_integral(en_limits, y_data, average=average)
                integrals.append(integral)
            return integrals
        else:
            region_name_correct = self.region_name_lookup(region_name)
            return self.get_region(region_name_correct).get_integral(en_limits, y_data, average=average)


class SequenceAuger(Sequence):
    """
    A class that represents a sequence with Auger transitions in kinetic energy.

    Args:
        config (ExperimentConfig): The experiment configuration.
        to_load: The data to load.
        name (str, optional): The name of the sequence. Defaults to None.
        update_rt (bool, optional): Whether to update the reaction time. Defaults to True.
        group_id: The group ID. Defaults to None.
        auger_names (list, optional): The names of the Auger transitions. Defaults to ["LMM"].
    """

    def __init__(self, config: ExperimentConfig, to_load, name=None, update_rt=True, group_id=None, auger_names=["LMM"]) -> None:
        super().__init__(config, to_load, name, update_rt, group_id)
        for i, region_name in enumerate(self.region_names):
            for auger_name in auger_names:
                if auger_name in region_name:
                    self.regions[i].invert_to_kinetic()

def load_specs_groups(filename, config, auger=True):
    """
    Load and return a dictionary of Sequence (or SequenceAuger) classes based on the groups defined in a SPECS XY file.

    Args:
        filename (str): The path to the SPECS XY file.
        config (dict): The configuration for the Sequence (or SequenceAuger) classes.
        auger (bool, optional): Whether to use SequenceAuger classes. Defaults to True.

    Returns:
        dict: A dictionary where the keys are the group names and the values are the corresponding Sequence (or SequenceAuger) classes.
    """
    with open(filename) as f:
        lines = f.read().splitlines()
    cls = SequenceAuger if auger else Sequence
    group_names = [line.split(":")[-1] for line in lines if "Group" in line]
    d = dict()
    for i, name in enumerate(group_names):
        d[name] = cls(config, filename, name=name, group_id=i)
    return d


def get_mtime(file, tz) -> pd.Timestamp:
    """
    Get the modified time of a file and convert it to the specified timezone.
    
    Args:
        file (str): The path to the file.
        tz (str): The timezone to convert the modified time to.
        
    Returns:
        pd.Timestamp: The modified time of the file in the specified timezone.
    """
    t = os.path.getmtime(file)
    # loads in UTC and converts to local time
    return pd.to_datetime(np.datetime64(int(t), 's')).tz_localize("UTC").tz_convert(tz)

class SequenceGroup:
    """
    A class representing a group of sequences to be treated together. This usually represents a measurement series which can then be averaged or compared.

    Example usage:
        config = ExperimentConfig(...)
        SG = SequenceGroup(config, [242, 243])
        
    Attributes:
    - sequences (list[Sequence]): A list of Sequence objects
    - sequence_names (list[str]): A list of names of the sequences in the group.
    - region_names (list[str]): A list of region names common to all sequences in the group.
    - core_levels (list[str]): A list of core levels corresponding to the region names.
    - name (str): The name of the sequence group.
    - config (ExperimentConfig): The experiment configuration object.
    - fit_results (dict): Global fit results.

    Methods:
    - __init__(config, sequence_list, name, sequence_names, region_names): Initializes a SequenceGroup instance from a list of sequences or filenames.
    - get_sequence(name): Returns a specific sequence from the group by name.
    - overwrite_names(new_names): Assigns new names to the sequences in the group.
    - binn_enaxis(N, regions, inplace): Bins the data along the energy axis.
    - region_name_lookup(lookup_name): Looks up the exact region name based on a partial or full name.
    - merge_groups(other, name): Merges this sequence group with another.
    - __add__(other): Merge with another SG.
    - combine_regions(name, enforce_correspondence, combine_by, ignore_rel_weight): Adds all sequences in the group together.
    - apply_to_all(fun, *args, **kwargs): Apply a function to all Sequences in the SequenceGroup.
    - apply_by_region_name(fun, region_names, *args, **kwargs): Apply a function to all Sequences in the SequenceGroup based on region names.
    - plot(*args, **kwargs): Plot the SequenceGroup.
    - normalize_to_region(reference_region, en_limits, norm_by): Normalize the whole SequenceGroup to a reference region.
    - subtract_minimum(average_over): Invokes subtract_minimum over all sequences.
    - get_lineout_trend_by_interval(core_level, intervals, estimate_error): Returns an integral of the spectrum over specified energy intervals.
    """
    
    sequences: list[Sequence]
    sequence_names: list[str]
    region_names: list[str]
    core_levels: list[str]
    name: str
    config: ExperimentConfig
    fit_results: dict # global fit results

    def __init__(self, config, sequence_list, name=None, sequence_names=None, region_names=None):
        """
        Initializes a SequenceGroup instance from a list of sequences (or filenames).

        Parameters:
        - config: ExperimentConfig object defining experiment configuration.
        - sequence_list: A list containing Sequence objects, file-names as strings, or run numbers as integers.
        - name: Optional name of the sequence group. Otherwise, uses name of the first sequence
        - sequence_names: A list containing Names to overwrite the names of the given sequences.
        - region_names: A list containing those core-levels one wants to retain from the given sequences (also gives order).
        """

        self.config = config
        self.fit_results = {} # Can later be filled with fit reports for each core level
        # Generate list
        self.sequences = []

        if sequence_names is not None:
            assert len(sequence_list) == len(sequence_names), 'Rename them all or none please ;-)'
            
        for i, new_input in enumerate(sequence_list):
            if type(new_input) is Sequence:
                new_sequence = copy.deepcopy(new_input)
            elif type(new_input) in (str, int):
                new_sequence = Sequence(config, new_input)
            else:
                raise ValueError('Cannot make a sequence from that sequence_list parameter.')

            if sequence_names is not None:
                new_sequence.name = sequence_names[i]
            
            if region_names is not None:
                assert all([regName in new_sequence.region_names for regName in
                            region_names]), f"The required region_names are not all contained in sequence {i}"
                ids = []
                for region_name in region_names:
                    ids.append(new_sequence.region_names.index(region_name))
                region_list  = [ new_sequence.regions[id] for id in ids]
                new_sequence.regions = region_list
                new_sequence.region_names = region_names

            # If this is the first sequence
            if i == 0:
                self.region_names = new_sequence.region_names
            else:
                # if this is an additional sequence
                assert all([regName in self.region_names for regName in
                            new_sequence.region_names]), f"The new sequence contains at least one region that is not yet in this sequence \n region_names    : {self.region_names} \n new_region_names: {new_sequence.region_names}"
                # TODO: allow for explicit exceptions

            # finally
            self.sequences.append(new_sequence)
        

        # give it a name
        if name is None:
            self.name = str(self.sequences[0].name) + '-group'
        else:
            self.name = str(name)
        self.core_levels = [regname.split('_')[0] for regname in self.region_names]
        self.sequence_names = [seq.name for seq in self.sequences]
        assert len(set(self.sequence_names)) == len(self.sequence_names), "Error, sequence names must be unique"

    def __deepcopy__(self, memo):
        """The deepcopy operator that skips the config which should be a reference."""
        new_obj = object.__new__(type(self))
        all_members = vars(self).copy()
        del all_members['config']
        
        for key, value in all_members.items():
            setattr(new_obj, key, copy.deepcopy(value, memo))
        assert type(self.config) is ExperimentConfig, "Thats bad."
        new_obj.config = self.config
        return new_obj
    
    def get_sequence(self, name):
        """Returns a specific sequence from the group by name.

        Parameters
        ----------
        name : str
            
        Returns
        -------
        Sequence
        """
        if not name in self.sequence_names:
            raise ValueError(f'No sequence with name {name} found in the group. Valid names are {self.sequence_names}')
        return self.sequences[self.sequence_names.index(name)]

    def overwrite_names(self, new_names: list[str]):
        """
        Assigns new names to the sequences in the group.

        :param new_names: List of new Sequence names.
        """
        assert len(self.sequences) == len(new_names), 'Rename them all or none please ;-)'

        for nname, seq in zip(new_names, self.sequences):
            seq.name = nname
            
    def binn_enaxis(self, N, regions='all', inplace=False):
            """
            Bins the data along the energy axis.

            Args:
                N (int): Number of bins.
                regions (str, optional): Regions to bin. Defaults to 'all'.
                inplace (bool, optional): Whether to modify the data in-place. Defaults to False.
            
            Returns:
                The sequence group (a copy if not inplace)
            """
            obj = self if inplace else copy.deepcopy(self)
            obj.config = self.config
            
            for seq in obj.sequences:
                seq.binn_enaxis(N, regions=regions)
                
            return obj

    def region_name_lookup(self, lookup_name):
        """
        Looks up the exact region name based on a partial or full name.

        :param lookup_name:
        :return:
        """
        if lookup_name in self.region_names:
            # Exact match found
            return lookup_name
        else:
            # warnings.warn('No exact match found, attempting partial match.')
            for rname in self.region_names:
                if lookup_name in rname:
                    return rname
            raise ValueError(f'Regquested region {lookup_name} not found in regions: {self.region_names}')
        
    def merge_groups(self, other, name = None):
        """Meges this sequence group with another.

        Parameters
        ----------
        other : SequenceGroup to merge with
        name : name for the new SequenceGroup

        Returns
        -------
        new SequenceGroup
        """
        assert isinstance(other, SequenceGroup), 'Other must be a SequenceGroup'
        if name is None:
            name = self.name + '+' + other.name
        return SequenceGroup(self.config, [*self.sequences, *other.sequences])
    
    def __add__(self, other):
        """
            Merge with another SG.
        """
        return self.merge_groups(other)
                        
    def combine_regions(self, name=None, enforce_correspondence=True, combine_by='auto',
                        ignore_rel_weight=True) -> Sequence:
        """
        Adds all sequences in the group together.

        This only works if all the Regions correspond.
        Params:
            name: Optional name for the result sequence, otherwise uses SUM: <self.name>
            enforce_correspondence (bool): Whether to check for identical regions etc.
            combine_by: either 'auto', 'addition', or 'average'
            ignore_rel_weight: Wheter to ignore the relative weight of spectra.
        
        Returns:
            A new Sequence object representing the sum of the regions.
        """
        new_seq = copy.deepcopy(self.sequences[0])
        for add_seq in self.sequences[1:]:
            new_seq = new_seq.__add__(add_seq, enforce_correspondence, combine_by=combine_by, ignore_rel_weight= ignore_rel_weight)

        if name is None:
            if combine_by in ['auto','average']:
                new_seq.name = '<' + self.name + '>'
            else:
                new_seq.name = 'SUM:' + self.name
        else:
            new_seq.name = name
        return new_seq

    def apply_to_all(self, fun, *args, **kwargs):
        """Apply a function to all Sequences in the SequenceGroup forwarding args and kwargs.
        
        Args:
            fun: The function to apply to each Sequence.
            *args: Positional arguments to be passed to the function.
            **kwargs: Keyword arguments to be passed to the function.
                - except_for: A (partial) region name to be removed from the list of regions before applying the function to the rest.
        
        """
        for seq in self.sequences:
            seq.apply_to_all(fun, *args, **kwargs)

    def apply_by_region_name(self, fun, region_names: list[str], *args, **kwargs):
        """Apply a function to all Sequences in the SequenceGroup forwarding args and kwargs

        Params:
            fun: The function
            region_names: The region names to which the function should be applied to.
        """
        for seq in self.sequences:
            seq.apply_by_region_name(fun, region_names, *args, **kwargs)

    def plot(self, *args, **kwargs):
        """Plot the SequenceGroup using the plotter.

        Args:
            (forwarded)
            :param sequence: Sequence object containing regions to be plotted.
            :param axes: Matplotlib axes for plotting (default: None, creates new subplots).
            :param legend_features: List of region properties to include in the legend label (default: None).
            :param y_data: Name of the y-axis data (default: 'final').
            :param by_index: If set to true, the function does not attempt to match plot titles but instead just plots them in their order.

            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            The result of the plotter's plot method.
            
        """
        return self.config.plotter.plot(self, *args, **kwargs)

    def normalize_to_region(self, reference_region: str, en_limits=[None, None], norm_by='max'):
        """Normalize the whole SequenceGroup to a reference region within en_limits according to one of the norm_by methods defined in Sequence.normalize_to_region.

        Args:
            reference_region (str): The reference region to normalize the sequences to.
            en_limits (list, optional): Energy limits for normalization. Defaults to [None, None].
            norm_by (str, optional): The method to use for normalization. Defaults to 'max'.
        """
        for seq in self.sequences:
            seq.normalize_to_region(reference_region=reference_region, en_limits=en_limits, norm_by=norm_by)

    def subtract_minimum(self, average_over=5):
        '''Subtracts the minimum value from each sequence.

        Args:
            average_over (int): The number of values to average over when calculating the minimum.

        Returns:
            None
        '''
        for seq in self.sequences:
            seq.subtract_minimum(average_over)

    def get_lineout_trend_by_interval(self, core_level, intervals, estimate_error=False, plot=False):
        """Returns an integral of the spectrum over center_energies +- delta_E/2
     
        Parameters
        ----------
        core_level : str, Core level to look at (only one possible)
        intervals : list(tuple): specify the energy intervals
        estimate_error: bool, weather to compute and return error estimates        
        plot: bool, weather to generate a plot with the lineout results
        """
        assert len(intervals[0])==2, f'Intervals needs to be a list of limit-tuples, but is {intervals}'
        minima = []
        maxima = []
        for min, max in intervals:
            minima.append(min)
            maxima.append(max)
            
        integrals = np.zeros(shape=(len(self.sequence_names),len(minima)))*np.nan
        uncertainties = np.zeros_like(integrals)
        for i, seq in enumerate(self.sequences):
            region = seq.get_region(core_level)
            for j, min, max in zip(range(len(minima)), minima, maxima):
                if estimate_error:
                    integrals[i,j], uncertainties[i,j] = region.get_integral(en_limits=[min, max], estimate_error=True)
                else:
                    integrals[i,j] = region.get_integral(en_limits=[min, max], estimate_error=False)
                    
        if plot:
            fig, axs = plt.subplots(1, 2, figsize=(self.config.figure_width,self.config.figure_width/2))
            
            # Plot the spectra
            for seq in self.sequences:
                region = seq.get_region(core_level)
                region.plot(axes=axs[0])
            axs[0].set_title(f"Region: {core_level}")
            axs[0].set_xlabel("Energy")
            axs[0].set_ylabel("Intensity")
            axs[0].get_legend().remove()

            for i, interval in enumerate(intervals):
                axs[0].axvspan(minima[i], maxima[i], alpha=0.3, color=self.config.component_colors[i])
                if not estimate_error:
                    axs[1].plot(self.sequence_names, integrals[:,i], color=self.config.component_colors[i])
                else:
                    axs[1].errorbar(self.sequence_names, integrals[:,i], uncertainties[:,i], color=self.config.component_colors[i], label = interval)
            axs[1].set_title(f"Trends: {core_level}")
            axs[1].set_xlabel("Center Energies")
            axs[1].set_ylabel("Integral")
            axs[1].legend()
            plt.tight_layout()
            plt.show()

                    
        if estimate_error:
            return integrals.flatten(), uncertainties.flatten()
        else:
            return integrals.flatten()
            
    def get_lineout_trend(self, core_level, center_energies, delta_E = 0.5, estimate_error=False, plot=False):
        """Returns an integral of the spectrum over center_energies +- delta_E/2
        
        This function gets lineouts around center values.
        
        If you rather specify intervals directly, use get_lineout_trend_by_interval, which is otherwise identical!

        Parameters
        ----------
        core_level : str, Core level to look at (only one possible)
        center_energies : float or list(float), energies to draw lineouts from
        delta_E : flot or list(float), width of energy window(s)
        estimate_error: bool, weather to compute and return error estimates
        plot: bool, weather to generate a plot with the lineout results
        """
        # Process Inputs
        if type(center_energies) is int:
            center_energies = float(center_energies)
        if type(delta_E) is int:
            delta_E = float(delta_E)
        core_level = self.region_name_lookup(core_level)
        assert type(center_energies) in (float, list)
        assert type(delta_E) in (float, list)
        if type(center_energies) is list and type(delta_E) is float:
            minima = [center - delta_E/2 for center in center_energies]
            maxima = [center + delta_E/2 for center in center_energies]
        elif type(center_energies) is list and type(delta_E) is list:
            assert len(center_energies)==len(delta_E)
            minima = [center - delta/2 for center, delta in zip(center_energies,delta_E)]
            maxima = [center + delta/2 for center, delta in zip(center_energies,delta_E)]
        elif type(center_energies) is float and type(delta_E) is float:
            minima = [center_energies - delta_E,]
            maxima = [center_energies + delta_E,]
            
        integrals = np.zeros(shape=(len(self.sequence_names),len(minima)))*np.nan
        uncertainties = np.zeros_like(integrals)
        for i, seq in enumerate(self.sequences):
            region = seq.get_region(core_level)
            for j, min, max in zip(range(len(minima)), minima, maxima):
                if estimate_error:
                    integrals[i,j], uncertainties[i,j] = region.get_integral(en_limits=[min, max], estimate_error=True)
                else:
                    integrals[i,j] = region.get_integral(en_limits=[min, max], estimate_error=False)

        if plot:
            fig, axs = plt.subplots(1, 2, figsize=(self.config.figure_width,self.config.figure_width/2))
            
            # Plot the spectra
            for seq in self.sequences:
                region = seq.get_region(core_level)
                region.plot(axes=axs[0])
            axs[0].set_title(f"Region: {core_level}")
            axs[0].set_xlabel("Energy")
            axs[0].set_ylabel("Intensity")
            axs[0].get_legend().remove()

            for i, interval in enumerate(zip(minima, maxima)):
                axs[0].axvspan(minima[i], maxima[i], alpha=0.3, color=self.config.component_colors[i])
                if not estimate_error:
                    axs[1].plot(self.sequence_names, integrals[:,i], color=self.config.component_colors[i])
                else:
                    axs[1].errorbar(self.sequence_names, integrals[:,i], uncertainties[:,i], color=self.config.component_colors[i], label = interval)
            axs[1].set_title(f"Trends: {core_level}")
            axs[1].set_xlabel("Center Energies")
            axs[1].set_ylabel("Integral")
            axs[1].legend()
            plt.tight_layout()
            plt.show()


        if estimate_error:
            return integrals.flatten(), uncertainties.flatten()
        else:
            return integrals.flatten()
    
    def fit(self, core_levels_to_fit:list[str], ydata = 'final', guess_amplitude=False, **kwargs):
        """
        Fits the whole SequenceGroup's core levels listed in core_levels_to_fit using the fitting parameters from the config.
        Makes use of the specqp globalfitter_short.

        Args:
            self (pol.SequenceGroup): _description_
            core_levels_to_fit list[str]: List of core levels to fit, or 'all'
            ydata (str): Column to be used by the fitting algorithm
            kwargs: to be passed on to the globalfitter
                    The globalfitter takes these:
                        mode='full',
                        overwrite='False',
                        method='least_squares',
                        max_nfev=None,
                        guess_amplitude=False, 
                        global_fit=False
                        
                        and forwards further kwargs to the lmfit minimizer.
                        
                        Notably, the keyword global_fit controls if the solver uses a fast convergence to the next
                        local minimum using "least_squares" i.e. Levenberg-marquart (False), or a slower but more reliable global
                        optimizer using "differential_evolution".
        Returns:
            a lift of ParameterResults, one for each entry of core_levels_to_fit. (unpacked if len==1)
        """
        if core_levels_to_fit=='all':
            core_levels_to_fit = self.core_levels
            
        
        # assemble lists of regions to fit
        for cl_name in core_levels_to_fit:
            c_name = self.sequences[0].region_name_lookup(cl_name) # Ensure partial lookup
            regions = []
            for seq in self.sequences:
                reg = seq.get_region(cl_name)
                assert cl_name in self.config.fit_info.keys(), f'Fitting parameters for {cl_name} not found in config.fit_info!'
                reg.crop_region(*self.config.fit_info[cl_name].crop, changesource=True)
                #reg.add_column('for_fit', reg.get_data('final'), overwrite=True)
                regions.append(reg)
            
            # Assert amplitudes are all initialized or all None
            if guess_amplitude is False:
                pars_are_none = [peak['parameters']['amplitude']['value']  is None for peak in self.config.fit_info[cl_name].get_peaks()]
                if np.any(pars_are_none):
                    if np.all(pars_are_none):
                        guess_amplitude = True
                        print('All amplites were set to None, so I guess the initial parameters.')
                    else:
                        raise ValueError('Some, but not all parameters have an intial amplitde of None. If all are None or guess_amplitude=True, I will guess. Otherwise, please specify all.')
            # Which fitter to use
            gf_to_use = specqp.globalfitter_short.GlobalFit
    
                
            gf = gf_to_use(regions,
                        self.config.fit_info[cl_name].get_peaks(),
                        self.config.fit_info[cl_name].get_bkgs(),
                        y_data=ydata)
            fitter_objects = gf.fit(guess_amplitude=guess_amplitude, **kwargs)
            
            # Write results
            self.fit_results[cl_name] = gf.result
            for reg, fob in zip(regions, fitter_objects):
                reg.fitter_object = fob
                
                
        res= [polf.ParameterResult(self,cl) for cl in core_levels_to_fit]
        if len(res)==1:
            return res[0]
        else:
            return res
        
    def get_fit_result(self, core_levels, **kwargs):
        """Gets the fit result without re-computing it if it was already computed.
        kwargs are forwarded to fit method.
        
        Parameters
        ----------
        core_levels : str or list or 'all
            can be one core level, a list of core-levels or 'all'

        Returns
        -------
        ParameterResult or list[ParameterResult]
            of specified core-level(s)
        """
        try:
            if type(core_levels) is str:
                if core_levels=='all':
                    res = [polf.ParameterResult(self,cl) for cl in self.core_levels]
                else:
                    res = polf.ParameterResult(self,core_levels)
                
            elif type(core_levels) is list:
                res = [polf.ParameterResult(self,cl) for cl in core_levels]
            if res is None:
                raise RuntimeError('No fits were found.')
            return res
        except RuntimeError:
            return self.fit(core_levels_to_fit=core_levels,**kwargs)

    def plot_fitted_trends(self, core_levels='all', axes = None, waterfall_kwargs={}):
        """
        Plots the fitted trends for all or a subset of the peaks.

        Parameters:
            core_levels (str or list, optional): Core levels to plot. Defaults to 'all'.
            axes (numpy.ndarray, optional): Axes matrix, two columns, one line for each core level.
            waterfall_kwargs (dict, optional): Additional keyword arguments to pass to the waterfall_plot method.

        Returns:
            numpy.ndarray: The axes used for plotting.
        """
        # Configure variable inputs
        match core_levels:
            case 'all':
                core_levels = self.core_levels
            case str():
                core_levels = [core_levels]
        if axes is None:
            fig, axes = plt.subplots(len(core_levels), 2, figsize=(self.config.figure_width,len(core_levels) * (self.config.figure_width/2)))
            axes = np.atleast_2d(axes)  # Ensure axes is two-dimensional

        for i_cl, core_level in enumerate(core_levels):
            
            self.plot_waterfall(core_level=core_level, axes=axes[i_cl, 0], **waterfall_kwargs)
            axes[i_cl, 0].get_legend().remove()
            
            # Extract fit results
            fit_result = self.get_fit_result(core_level)
            
            for i_p, peak in enumerate(fit_result.peak_names):
                axes[i_cl,1].errorbar(self.sequence_names, fit_result.areas[peak], fit_result.areas_err[peak],
                                    color = self.config.component_colors[i_p], label=peak)
            axes[i_cl,1].legend()
            axes[i_cl,1].set_ylabel('Peak Area')
            
        plt.tight_layout()
        return axes

    def get_region_integrals(self, core_levels, en_limits=[None,None], y_data='final', average=False):
        """
        Similar to Sequence.get_region_integral, but for all sequences in the group.
        
        Returns a dictionary with the integral or integrals for each sequence.

        Parameters:
            core_levels (list): List of core levels to consider.
            en_limits (list, optional): Energy limits for integration. Defaults to [None, None].
            y_data (str, optional): Column name to use for integration. Defaults to 'final'.
            average (bool, optional): Whether to calculate the average of the integrals. Defaults to False.

        Returns:
            dict: A dictionary with the integral or integrals for each sequence.
        """
        integrals = {}
        for seq in self.sequences:
            integrals[seq.name] = seq.get_region_integral(core_levels, en_limits=en_limits, y_data=y_data, average=average)
        return integrals
        
                
    def _export_fit_result_single_CL(self, core_level):
            """
            Export the fit results for a single core level.

            Parameters:
                core_level (str): The core level for which to export the fit results.

            Returns:
                pd.DataFrame: A DataFrame containing the fit results for the specified core level. Uses multi-index (use df.reset_index() if you dont want to deal with that!)
            """
            parameter_names = ['centers',    'areas',     'g_fwhms',     'l_fwhms',     'asymmetries',     'amplitudes', 
                               'centers_err','areas_err', 'g_fwhms_err', 'l_fwhms_err', 'asymmetries_err', 'amplitudes_err']

            fitter_object = self.sequences[0].get_region(core_level).fitter_object
            if fitter_object is None:
                warnings.warn(f'No fitter object found for {core_level}')
                return None
            
            peak_names = [peak.get_peak_id() for peak in fitter_object.get_peaks()]

            compound_peak_names = [core_level + '_' + pname for pname in peak_names]

            indices = pd.MultiIndex.from_product([compound_peak_names, self.sequence_names], names = ['Peak', 'Sequence'])

            df = pd.DataFrame(index=indices, columns = [parameter_names])


            for cpeak_name, sequence_name in indices:
                # get the data
                peak_name = '_'.join(cpeak_name.split('_')[1:])
                peak = self.get_sequence(sequence_name).get_region(core_level).fitter_object.get_peaks(peak_name)

                if peak is None:
                    raise ValueError(f'Peak {cpeak_name} in seq {sequence_name} is none - that should not happen!')
                # Collect data
                amplitude, amplitude_err = peak.get_parameters('amplitude'), peak.get_fitting_errors('amplitude')
                center, center_err = peak.get_parameters('center'), peak.get_fitting_errors('center')
                area = peak.get_peak_area()
                area_err = None if (peak.get_fitting_errors('amplitude') is None) else peak.get_peak_area()*peak.get_fitting_errors('amplitude')/peak.get_parameters('amplitude')
                asymmetry, asymmetry_err = None, None
                if peak.get_peak_type() == 'Gauss':
                    g_fwhm, g_fwhm_err = peak.get_parameters('fwhm'), peak.get_fitting_errors('fwhm')
                    l_fwhm, l_fwhm_err = None, None
                if peak.get_peak_type() in ['Pseudo Voigt', 'Doniach-Sunjic', 'Doniach-Sunjic2']:
                    g_fwhm, g_fwhm_err = peak.get_parameters('g_fwhm'), peak.get_fitting_errors('g_fwhm')
                    l_fwhm, l_fwhm_err = peak.get_parameters('l_fwhm'), peak.get_fitting_errors('l_fwhm')
                if peak.get_peak_type() == 'Lorentz':
                    l_fwhm, l_fwhm_err = peak.get_parameters('fwhm'), peak.get_fitting_errors('fwhm')
                    g_fwhm, g_fwhm_err = None, None
                if peak.get_peak_type() == 'Doniach-Sunjic2':
                    asymmetry, asymmetry_err = peak.get_parameters('asymmetry'), peak.get_fitting_errors('asymmetry')

                df.loc[(cpeak_name, sequence_name),'areas'] = area
                df.loc[(cpeak_name, sequence_name),'areas_err'] = area_err
                df.loc[(cpeak_name, sequence_name),'amplitudes'] = amplitude
                df.loc[(cpeak_name, sequence_name),'amplitudes_err'] = amplitude_err
                df.loc[(cpeak_name, sequence_name),'centers'] = center
                df.loc[(cpeak_name, sequence_name),'centers_err'] = center_err
                df.loc[(cpeak_name, sequence_name),'g_fwhms'] = g_fwhm
                df.loc[(cpeak_name, sequence_name),'g_fwhms_err'] = g_fwhm_err
                df.loc[(cpeak_name, sequence_name),'l_fwhms'] = l_fwhm
                df.loc[(cpeak_name, sequence_name),'l_fwhms_err'] = l_fwhm_err
                df.loc[(cpeak_name, sequence_name),'asymmetries'] = asymmetry
                df.loc[(cpeak_name, sequence_name),'asymmetries_err'] = asymmetry_err
                
            return df
        
    def export_fit_results(self, core_levels: list = 'all'):
        """
        Export the fit results for the specified core levels.

        Args:
            core_levels (list, optional): List of core levels to export fit results for. Defaults to 'all'.

        Returns:
            pandas.DataFrame: DataFrame containing the fit results.
        """
        if core_levels == 'all':
            core_levels = self.core_levels
        results = []
        for core_level in core_levels:
            results.append(self._export_fit_result_single_CL(core_level))
            
        # drop all none-results
        results = [result for result in results if result is not None]
        
        # concatenate all results
        if len(results) == 1:
            return results[0]
        else:
            indices = results[0].index
            total = results[0].reset_index()
            
            for result in results[1:]:
                indices = indices.append(result.index)
                total = total.merge(result.reset_index(), how='outer')

            total = total.set_index(indices)
            total.drop(columns=['Sequence','Peak'], inplace=True) # drop the columns that were added by reset_index
        return total
    
    def export_fit_results_to_csv(self, filename, core_levels: list = 'all', reset_index=True):
        """
        Export the fit results to a CSV file.

        Args:
            filename (str): The name of the CSV file to export the fit results to.
            core_levels (list, optional): The list of core levels to export. Defaults to 'all'.
            reset_index (bool, optional): Whether to reset the index of the DataFrame before exporting. Defaults to True.
        """
        df = self.export_fit_results(core_levels)        
        df = df.reset_index() if reset_index else df
        df.to_csv(filename)
        print(f'Fit results exported to {filename}')
        
    def save_to_csv(self, path='./'):
        """
        Save the data from a SequenceGroup object to CSV files.
        Generates one csv file for each core level in the directory specified by path, defaulting to './'

        Parameters:
            path (str): The path where the CSV files will be saved.
        """
        for cl in self.core_levels:
            x = self.sequences[0].get_region(cl).get_data('energy')
            titles = ['energy',]
            data = np.zeros((len(self.sequence_names)+1, len(x)))
            data[0,:] = x
            for i in np.arange(len(self.sequences)):
                seq = self.sequences[i]
                titles.append(seq.name)
                data[i+1,:] = seq.get_region(cl).get_data('final')

            df = pd.DataFrame(data= data.T, columns=titles)
            df.to_csv(path+cl+'.csv', index=False)
            print(f'Saved {cl} to {path+cl}')
            
    def integrate_fitted_parameter(self, core_level, parameter='areas', peaks:str ='all', return_err=False, return_type='list'):
        """
        Integrate a parameter from the fit results. Typically the area of all of peaks from one core level.
        Careful, the output might be sorted in a different way.

        Parameters
        ----------
        core_level : str, the core level to integrate peaks from
        parameter : str, the fitting parameter to integrate, by default 'areas'
        peaks : str, integrate all peaks or just a subset, by default 'all'
        return_err : bool, return the errors as well, by default False
        return_type : str, return a list or a dict, by default 'list'

        Returns
        -------
        tuple(NDArray[Any], NDArray[float], NDArray[float]), 
            parameter-data, Integrals and if requested, errors
        """
        if type(peaks) is list:
            # if many regions are specified, I recursively collect them
            individual_results = []
            for peak in peaks:
                individual_results.append(
                            self.integrate_fitted_parameter(core_level,parameter, peak, return_err)
                            )
            X = individual_results[0][0] # They should be all the same, so just take the first one
            integrals = np.sum([res[1] for res in individual_results],0)
            if not return_err:
                return X, integrals
            else:
                # Error propagation of the sum is a sum of the variances. Possible correlations are neglected!
                errors = np.sqrt(np.sum([res[2]**2 for res in individual_results], axis = 0))
                return X, integrals, errors
        assert return_type in ['list', 'dict'], 'return_type must be either list or dict'
        # get the fit results
        fitres = self._export_fit_result_single_CL(core_level).reset_index()
        X = np.sort(list(set(fitres.Sequence.values.flatten()))) # Extract the parameter varied over the Sequence Group (e.g. Tempreature)
        integrals = np.zeros(len(X))
        error = np.zeros(len(X))
        # Filter peaks
        if not (peaks == 'all'):
            #fields = [(val[0] in peaks) for val in fitres.Peak.values]
            if peaks in fitres.Peak.values:
                fitres = fitres.loc[fitres.Peak.values==peaks]
            else:
                raise ValueError(f'No peaks found when looking for {peaks} among {fitres.Peak.values}')

            #
        
        # Integrate
        for i,seq in enumerate(X):
            integrals[i] = fitres.loc[fitres.Sequence.values==seq][parameter].sum().values[0]
            if return_err:
                error[i] = fitres.loc[fitres.Sequence.values==seq][parameter+'_err'].sum().values[0]

        if return_err:
            if return_type == 'list':
                return X, integrals, error
            else:
                return {X[i]:[integrals[i], error[i]] for i in range(len(X))}
        else:
            if return_type == 'list':
                return X, integrals
            else:
                return {X[i]:integrals[i] for i in range(len(X))}
        
    def get_workfunction(self, core_level, en_limits = None, plot= False):
        """
        Fit a Doniach Peak to the gas peak of a core level and return the fitted parameters for each sequence.

        Parameters
        ----------
        core_level : str
            Specify one core level
        en_limits : list or array_like
            The energy limits [start, end] between which to fit the Peak.
        plot : bool, optional
            If True, plots the data and the fitted curves for each sequence. Default is False.

        Returns
        -------
        centers : np.array(float)
            The centers (means) of the fitted Peaks for each sequence.
        results : list of lmfit.model.ModelResult
            The results of the fit for each sequence, which include the best-fit parameters and statistics.

        Raises
        ------
        ValueError
            If less than 3 data points are found within the specified energy limits.

        Example
        -------
        >>> centers, sigmas, results = MySequenceGroup.get_workfunction('C1s', [290, 296], plot=True
        """
        # Define default energy limits for common gases
        if en_limits is None:
            if core_level == 'C1s':
                en_limits = [290, 296]
            elif core_level == 'O1s':
                en_limits = [534.5, 540]
            else:
                raise ValueError(f'I do not know a suitable enegry range for the core level {core_level}. Please provide limits!')
        
        # Extract x and y values for all regions of the core-level in the sequence group
        x = self.sequences[0].get_region(core_level).get_data('energy')
        en_limits = np.sort(en_limits)
        indices = (x>en_limits[0])&(x<en_limits[1])
        if np.sum(indices)<3:
            raise ValueError(f'Less than 3 points in energy do not make a fit: f{x[indices]}')
        x=x[indices]
        y = [seq.get_region(core_level).get_data('final')[indices] for seq in self.sequences]
        
        model = lmfit.models.VoigtModel() + lmfit.models.ConstantModel()
        
        params = model.make_params(amplitude = np.max(y[0]), center = x[np.argmax(y[0])], sigma = 0.5, gamma = 0.2)
        
        results = [model.fit(y[i], params, x=x) for i in range(len(self.sequences))]
        centers = [result.params['center'].value for result in results]

        if plot:
            offset = 0.5 *np.max(y[0])
            
            for i in range(len(self.sequences)):
                plt.plot(x,y[i]+i*offset,'.')
                plt.plot(x, results[i].best_fit+i*offset, 'r-', label='fit')
        
        return np.array(centers), results

    def get_fermilevel(self, core_level, en_limits=None, plot=False, ax=None, legend=True):
        """
        Fit a Fermi-Dirac Step function to the Fermi-Level and return the fitted parameters for each sequence.
        Warning: Same X scales of all Sequences is required for this to work.

        Parameters
        ----------
        core_level : str
            Specify the name of the fermi-level 'core level'
        en_limits : list or array_like
            The energy limits [start, end] between which to fit the Peak.
        plot : bool, optional
            If True, plots the data and the fitted curves for each sequence. Default is False.
        ax: axes object from matplotlib, otherwise, plots into plt.gca()

        Returns
        -------
        centers : np.array(float)
            The centers (means) of the step function for each sequence.
        widths : np.array(float)
            The fwhm (widths) of the step function for each sequence.
        results : list of lmfit.model.ModelResult
            The results of the fit for each sequence, which include the best-fit parameters and statistics.

        Raises
        ------
        ValueError
            If less than 3 data points are found within the specified energy limits.

        Example
        -------
        >>> centers, sigmas, results = MySequenceGroup.get_fermilevel('Ef', [2, -2], plot=True
        """
        def fermi(x, Ef, width, top, bottom):
            '''fermi function centered at Ef, with fwhm width and top to bottom extent'''
            arg = (x - Ef) * np.sqrt(2) / width
            res = 0.5 * sc.special.erf(arg) + 0.5
            res *= top - bottom
            res += bottom
            return res
        
        if ax is not None:
            plot = True

        # Extract x and y values for all regions of the core-level in the sequence group
        x = self.sequences[0].get_region(core_level).get_data('energy')
        if en_limits:
            en_limits = np.sort(en_limits)
        else:
            en_limits = [np.min(x), np.max(x)]
        indices = (x>en_limits[0])&(x<en_limits[1])
        if np.sum(indices)<3:
            raise ValueError(f'Less than 3 points in energy do not make a fit: f{x[indices]}')
        x=x[indices]
        y = [seq.get_region(core_level).get_data('final')[indices] for seq in self.sequences]
        
        model = lmfit.model.Model(fermi)
        
        params = lmfit.Parameters()
        params.add(name="top", value=np.max(y[0]))
        params.add(name="Ef", value=np.mean(en_limits))
        params.add(name="offset", value=np.max(y[0])-np.min(y[0]), min=0)
        params.add(name="bottom", expr="top-offset")
        params.add(name="width", value=0.3)

        results = [model.fit(y[i], params, x=x) for i in range(len(self.sequences))]
        Efs = [result.params['Ef'].value for result in results]
        widths = [result.params['width'].value for result in results]

        if plot:
            if ax is None: 
                ax = plt.gca() 
            else:
                ax = ax
            offset = 0.5 *np.max(y[0])
            for i in range(len(self.sequences)):
                label = f'{Efs[i]: .3f}+/-{results[0].params['Ef'].stderr:.3f}eV' if legend else 'fit'
                ax.plot(x,y[i]+i*offset,'.')
                ax.plot(x, results[i].best_fit+i*offset, 'r-', label=label)
                
            plt.xlabel('Energy (eV)')
            
            if legend: 
                ax.legend()
        
        return np.array(Efs), np.array(widths), results

    def plot_waterfall(self, core_level, axes=None, offset=None, offset_factor=0.2, 
                       colors=None, colormap=None, component_colors=None, 
                       textlabel_shift=0.3, textlabel_offset=0, show_textlabel=True,
                       multiply=False, 
                       components=True, show_fit=True, show_bg=True, show_residual=False, show_data=True, **kwargs):
        """
        Plot a waterfall diagram for the given core level.

        Parameters:
            core_level (int): The core level to plot the waterfall diagram for.
            axes (matplotlib.axes.Axes, optional): The axes to plot the diagram on. If not provided, a new figure and axes will be created.
            offset (float, optional): The offset value for each sequence in the waterfall diagram. If not provided, it will be calculated based on the maximum value of the region.
            offset_factor (float, optional): The factor to multiply the maximum value of the region by to calculate the offset. Default is 0.2.
            
            colors: (iterable of colors, optional): colors for the data to plot in. If not given, the function looks to the colormap keyword.
            colormap (str, optional): Only used if colors is not given. The name of the colormap to use for coloring the sequences. If not provided, the default colormap from the config will be used.
            component_colors (list of str, optional): The colors to use for the individual fit components. If not provided, the default from the plotter is used.
            
            textlabel_shift (float, optional): The shift value for the text labels. Default is 0.3.
            
            components (bool, or dict optional): Whether to show the individual fit components on the diagram. Default is True.
            show_fit (bool or dict): Whether to show the fit result on the diagram. Default is True. Can also be a dict of kwargs.
            show_bg (bool or dict): Either a boolean or keyword arguments for the background plot. Defaults to None. Default is False.
            show_residual (bool or dict): Either a boolean or keyword arguments for the residuals plot. Defaults to False.
            show_data (bool or dict): Either a boolean or keyword arguments for the data plot. Defaults to True.
        Returns:
            matplotlib.axes.Axes: The axes object containing the plotted waterfall diagram.
            **kwargs: depreciated; goes into show_data
        """
        # while kwargs is active but depreciated:
        # If kwargs are given, put them into show_data
        if kwargs != {}:
            warnings.warn('General keyword arguments for shw_data are depreciated and will be removed in the future. Use the "show_x" arguments instead!')
            match show_data:
                case False:
                    raise ValueError('You dont want to show the data but give special arguments for its plot. Get consistent dude!')
                case True:
                    show_data = kwargs
                case {**content} if not content:
                    show_data = kwargs
                case _:
                    assert type(show_data) is dict
                    show_data.update(kwargs)
                    
        if axes is None:
            plt.figure(figsize=(5,8))
            axes = plt.gca()
        plt.sca(axes)

        if colors is None:
            n = len(self.sequences) # number of sequences
            if colormap is None:
                colormap = self.config.plotter.default_colormap
                cycle = cycler(color=plt.get_cmap(colormap).colors)()
                colors = [c['color'] for i,c in zip(range(n), cycle)]
            else:
                colors = mpl.colormaps[colormap](np.linspace(0,1,n))

        if type(show_fit) is dict:
            show_fit_kwa = show_fit
            # If a specific color is given, it remains constant, otherwise it will later be iterated
            constant_color = ('c' in show_fit_kwa.keys()) or ('color' in show_fit_kwa.keys()) 
        else:
            show_fit_kwa = {}
            constant_color = False

                            
        @poleval.processing.make_region_modifier(read_column='final', write_column='waterfall', overwrite=True)
        def add(x, y, offset):
            return y + offset

        for i, seq in enumerate(self.sequences):
            region = seq.get_region(core_level)
            if offset is None:
                offset = region.get_max(en_limits=[None, None]) * offset_factor
            add(region, offset*i)
            
            data_plot_kwargs = dict(label= '_', color=colors[i], ls=':', marker='.') # use these if nothing else is specified. 
            if show_data:
                if type(show_data) is dict:
                    data_plot_kwargs.update(show_data) #Custom kwargs overwrite and expand the defaults.
                region.plot(axes = axes, y_data='waterfall', **data_plot_kwargs) # Actual plot command
            
            if show_fit:
                if region.fitter_object is None:
                    raise ValueError(f'No fit result found for region {region._id}.')
                
                if (type(show_fit) is bool) or not constant_color:
                    show_fit_kwa['color'] = colors[i]               

                region.plot_fit_result(data=False, offset=offset*i, components=components, component_colors=component_colors,
                                       label_components=(i==0), show_bg=show_bg, multiply=multiply, residuals=show_residual, **show_fit_kwa)
            if show_textlabel: 
                plt.text(np.max(region.get_data('energy'))+textlabel_shift, offset*i+textlabel_offset, seq.name, rotation=20, ha='center', va='bottom', color = colors[i])
            
            plt.xlim(np.max(region.get_data('energy'))+1, np.min(region.get_data('energy')-0.3))
            
        if show_fit and components:
            plt.legend(loc='upper right')

        return axes

    def calc_overlayer_thickness(self, core_level_adsorbate : polover.CoreLevel, core_level_substrate: polover.CoreLevel, normalized, verbose = False):
        """Calculates the overlayer thicnkess of the specified core_level_adsorbate on the core_level_substrate.
        
        If normalized is true we do not correct for the cross-sections under the assumption that whoever normalized this has already taken care of this for us.
                
        Args:
            core_level_adsorbate (polover.CoreLevel): The core level of the adsorbate.
            core_level_substrate (polover.CoreLevel): The core level of the substrate.
            normalized (bool): If True, assumes that the cross-sections have already been normalized.
            verbose (bool, optional): If True, prints additional information. Defaults to False.

        Returns:
            tuple: A tuple containing the sequence names and the corresponding thicknesses.

        Raises:
            AssertionError: If the sequence names of the adsorbate and substrate do not match.

        """
        total_adsorbate = self.integrate_fitted_parameter(core_level_adsorbate.element + core_level_adsorbate.level)
        total_substrate = self.integrate_fitted_parameter(core_level_substrate.element + core_level_substrate.level)
        assert np.all(total_adsorbate[0] == total_substrate[0]), 'Sequence names do not match'
        sequence_names = total_adsorbate[0]
        
        thicknesses = np.zeros(len(total_adsorbate[0]))
        for i, (ad, sub) in enumerate(zip(total_adsorbate[1], total_substrate[1])):
            thicknesses[i] = polover.find_thickness(ad, core_level_adsorbate, sub, core_level_substrate, normalized=normalized)
            if verbose: print(f'Thickness of adsorbate on {ad} is {thicknesses[i]:.2f} Å')
        return sequence_names, thicknesses

    def plot_map(self, axes=None, colormap=None, **kwargs):
        """
        Plot a 2D diagram for the given core level.

        Args:
            axes (list or matplotlib.axes.Axes, optional): The axes to plot the diagram on. If not provided, a new set of axes will be created.
            colormap (str or matplotlib.colors.Colormap, optional): The colormap to use for the diagram. If not provided, the default colormap will be used.
            **kwargs: Additional keyword arguments to be passed to the `pcolormesh` function.

        Returns:
            list or matplotlib.axes.Axes: The axes object(s) containing the plotted diagram.
        """
        n_core_levels = len(self.core_levels)
        if axes is None:
            fig, axes = plt.subplots(1, n_core_levels, figsize=(5*n_core_levels, 5), sharey=True)
        if not specqp.helpers.is_iterable(axes):
            axes = [axes,]
        plt.sca(axes[0])

        N = len(self.sequences)
        sweep_list = range(N)
        for core_level, ax  in zip(self.core_levels, axes):
            for i, seq in enumerate(self.sequences):
                region = seq.get_region(core_level)
                if i == 0:
                    data = np.zeros((region.get_data('energy').shape[0], N))
                data[:, i] = region.get_data('final')
                ax.set_ylabel('Sweep number')
                ax.set_xlabel('Energy (eV)')
            ax.set_yticks(ticks=sweep_list, labels=self.sequence_names) 

            # Plot the sweeps
            ax.pcolormesh(region.get_data('energy'), sweep_list, data.T, cmap=colormap, **kwargs)
            plt.suptitle(f'Sweeps of {self.name}')
        for ax in axes:
            ax.invert_xaxis()
        plt.tight_layout()
        return axes
    
    def drop_regions(self, regions_to_drop, inplace=True, new_names=None, verbose=True):
        """
        Remove specified regions from all Sequences and optionally assign new names to the dropped regions.

        Args:
            regions_to_drop (list): List of regions to be dropped from all Sequences.
            new_names (list, optional): List of new names for the dropped regions. If not provided, the regions will be removed without assigning new names. Defaults to None.
            verbose (bool, optional): Whether to print verbose output. Defaults to True.

        Returns:
            self: The modified instance of the DataHandler class.

        """
        if inplace:
            SG = self
        else:
            SG = copy.deepcopy(self)
            
        if new_names is None:
            new_names = [None] * len(SG.sequences)
        for i, seq in enumerate(SG.sequences):
            SG.sequences[i] = seq.drop_regions(regions_to_drop=regions_to_drop, new_name=new_names[i], verbose=verbose)
            if new_names[i]:
                SG.sequence_names[i] = new_names[i]
        for region in regions_to_drop:
            if region in SG.region_names:
                SG.region_names.remove(region)
        return SG
    
    def filter_regions(self, regions_to_keep, inplace=True, new_names=None, verbose=True):
        """Filter and drop regions from the data handler.

        Args:
            regions_to_keep (list): List of regions to keep.
            new_names (list, optional): List of new names for the kept regions. Defaults to None.
            verbose (bool, optional): Whether to print verbose output. Defaults to True.

        Returns:
            DataHandler: A new DataHandler object with the filtered regions.
        """
        if inplace:
            SG = self
        else:
            SG = copy.deepcopy(self)
            
        region_names_to_keep = [SG.sequences[0].region_name_lookup(reg) for reg in regions_to_keep]
        region_names = copy.deepcopy(SG.region_names)
        for region_name in region_names_to_keep:
            region_names.remove(region_name)
        return SG.drop_regions(region_names, new_names, verbose=verbose)

        
class Plotter:

    """
    Provides mostly static functionality for plotting sequences and regions.

    Methods:
    - __init__(config): Initializes a Plotter object with an associated ExperimentConfig.
    - _plot_region(region, ax=None, label=None, legend_features=None, x_data='energy', y_data='final'):
      Plots a single region on a given axis.
    - _plot_sequence(sequence, axes=None, legend_features=None, y_data='final'):
      Plots a sequence of regions on subplots.
    - _plot_sequence_group(sequence_group, axes=None, y_data='final'):
      Plots a group of sequences on subplots.

    Example usage:

    config = ExperimentConfig(...)
    plotter = Plotter(config)
    Plotter._plot_sequence(sequence, y_data='intensity')
    """
    
    default_colormap = 'tab10'
    mpl_color = mcolors.TABLEAU_COLORS
    component_colors = [f'C{i}' for i in range(10)]

    # TODO: Implement non-statc functionality OR dont make it a class.

    def __init__(self, config):
        """
        Initializes a Plotter object with an associated ExperimentConfig.

        :param config: ExperimentConfig object defining experiment configuration.
        """
        self.config = config
    
    
    def get_colors(self,n, colormap=None, **kwargs):
        """
        Get a list of colors based on the specified colormap and number of colors.

        :param colormap: The name of the colormap to use.
        :param n: The number of colors to generate.
        :param **kwargs: Additional keyword arguments.

        :return: A list of colors and the remaining keyword arguments.
        :rtype: tuple[list, dict]
        """
        if colormap is None:
            colormap = self.config.plotter.default_colormap
        if 'colors' not in kwargs:
            if colormap == 'tableau':
                colors = Plotter.mpl_color
            else: 
                cmap = plt.get_cmap(colormap, n)
                colors = [mpl.colors.rgb2hex(cmap(i)) for i in range(cmap.N)]
        else:
            colors = kwargs['colors']
            del kwargs['colors']
        return colors, kwargs


    def _plot_region(self, region, axes=None, label=None, legend_features=None, x_data='energy', y_data='final', **kwargs):
        """
        Plots a single region on a given axis.

        :param region: Region object to be plotted.
        :param axes: Matplotlib axis where the region will be plotted (default: current axis).
        :param label: Label for the plotted region (default: autogenerated from region properties).
        :param legend_features: List of region properties to include in the legend label (default: ['ID']).
        :param x_data: Name of the x-axis data (default: 'energy').
        :param y_data: Name of the y-axis data (default: 'final').
        """
        if label is None:
            if legend_features is None:
                legend_features = ['ID']
            label = specqp.plotter._make_label(region, legend_features)

        if axes is None:
            axes = plt.gca()  # if no axis is given, plot in current axis

        x, y = specqp.plotter._get_arrays(region, x_data, y_data)
        axes.plot(x, y, label=label, **kwargs)
        if region.is_binding():
            axes.set_xlabel('Binding Energy (eV)')
            if not axes.xaxis_inverted():
                # If it's not inverted, invert it
                axes.invert_xaxis()
        else:
            axes.set_xlabel('Kinetic Energy (eV)')
        if label and label != '_':
            axes.legend()
        return axes

    #@staticmethod
    def _plot_sequence(self, sequence, axes=None, label=None, legend_features=None,
                       y_data='final', by_index=False, show_fit=True, delay_tight=False, **kwargs):
        """
        Plots a sequence of regions on subplots.

        :param sequence: Sequence object containing regions to be plotted.
        :param axes: Matplotlib axes for plotting (default: None, creates new subplots).
        :param legend_features: List of region properties to include in the legend label (default: None).
        :param y_data: Name of the y-axis data (default: 'final').
        :param by_index: If set to true, the function does not attempt to match plot titles but instead just plots them in their order.
        :param show_fit: Boolean to show or hide fit result
        :delay_tight: Delay the "tight_layout()" call to optimize runtime
        :return: Axes used for plotting.
        """
        num_regions = len(sequence.region_names)
        
        if num_regions in (1,2,3):
            num_columns = num_regions
            num_rows = 1
        elif num_regions == 4:
            num_columns = 2
            num_rows  = 2
        else:
            num_columns = 3
            num_rows = (num_regions + num_columns - 1) // num_columns

        # Generate new axes if not supplied
        axes_supplied = (axes is not None)
        if not axes_supplied:
            fig, axes = plt.subplots(num_rows, num_columns, figsize=(self.config.figure_width, self.config.figure_width/3 * num_rows))
            if type(axes) is np.ndarray:
                axes = axes.flatten()
                # Remove any unused subplots
                for i in range(num_regions, len(axes)):
                    fig.delaxes(axes[i])
            else:
                axes = [axes]
        # If axes not supplied, make sure we get the order correct
        else:
            supplied_axes_titles = [ax.get_title()[7:] for ax in axes]
            

        if (label is None) and (legend_features is None):
            label = sequence.name

        # Plot each region
        for i, region in enumerate(sequence.regions):
            
            # The entire if-case here is only there to find the right axes to plot in
            if axes_supplied and not by_index:
                try:
                    ax = axes[supplied_axes_titles.index(sequence.region_names[i])]
                except:
                    reduced_name = sequence.region_names[i][:3]
                    found = False
                    for j, title in enumerate(supplied_axes_titles):
                        if reduced_name in title:
                            found = True
                            ax = axes[j]
                    if not found:                       
                        raise ValueError(f'Failed to find region id {sequence.region_names[i]}\
                                     in the titles of supplied axes, which are {supplied_axes_titles}')
            else:                    
                ax = axes[i]
            
            self._plot_region(region, axes=ax, label=label, legend_features=legend_features, y_data=y_data,
                                 **kwargs)
            if show_fit and region.fitter_object is not None:
                    try:
                        color = ax.lines[-1].get_color()
                    except:
                        color='C1'
                        
                    region.plot_fit_result(axes=ax, data=False, color = color, components = False)            
            ax.set_title(f'Region {sequence.region_names[i]}')
        if not delay_tight: plt.tight_layout()
        return axes

    #@staticmethod
    def _plot_sequence_group(self, sequence_group, axes=None, y_data='final', label=None, legend_features=None, colormap=None, **kwargs):
        """
        Plots a group of sequences on subplots.

        :param sequence_group: SequenceGroup object containing sequences to be plotted.
        :param axes: Matplotlib axes for plotting (default: None, creates new subplots).
        :param legend_features: List of region properties to include in the legend label (default: None).
        :param y_data: Name of the y-axis data (default: 'final').
        
        :kwarg show_fit: Boolean to show or hide fit result
        """
        L =len(sequence_group.sequences)
        if colormap is None:
            colormap = self.default_colormap
            cycle = cycler(color=plt.get_cmap(colormap).colors)()
            colors = [c['color'] for i,c in zip(range(L), cycle)]
        else:
            colors, kwargs = self.get_colors(L, colormap,  **kwargs)

        legend_fontsize = 8 if L<10 else 6
        
        for color, sequence in zip(colors, sequence_group.sequences):
            axes = self._plot_sequence(sequence, axes, y_data=y_data, label=label,
                                          legend_features=legend_features, color=color, delay_tight=True,
                                          **kwargs)
        for i in range(len(sequence_group.region_names)):
            axes[i].legend(fontsize=legend_fontsize)
        plt.tight_layout()
        return axes

    def _plot_region_sweeps(self, region, axes = None, y_data = 'final', 
                            colormap=None, sweep_list=None ,**kwargs
                            ) -> mpl.axes._axes.Axes:
        """Plots the sweeps of a region onto the potentially given axes otherwise calls plt.gca() kwargs are passed to plt.plot but we explicitly set colors according to a colormap."""
        if colormap is None:  colormap = self.default_colormap
            
        if axes is None:
            axes = plt.gca()

        # Make default linewidth 0.5
        if not ('lw' in kwargs.keys()) or ('linewidth' in kwargs.keys()):
            kwargs['lw'] = 0.7

        
        if sweep_list is None:
            N = region.get_add_dimension_counter()
            sweep_list = range(N)
        else: 
            N = len(sweep_list)
            
        cmap = plt.get_cmap(colormap, N)
        colors = cmap(np.linspace(0,1,N))

        x = region.get_data('energy')
        for i in sweep_list:
            colname = y_data+str(i)
            y = region.get_data(colname)
            axes.plot(x,y,label=colname, color = colors[i], **kwargs)

        if region.is_binding():
            axes.set_xlabel('Binding Energy')
            if not axes.xaxis_inverted():
                # If it's not inverted, invert it
                axes.invert_xaxis()
        else:
            axes.set_xlabel('Kinetic Energy')
            
        if len(sweep_list)<10:
            fontsize = 8
        elif len(sweep_list)<20:
            fontsize = 6
        else:
            fontsize = 4
        axes.legend(fontsize=fontsize)
        return axes

    def _plot_sequence_sweeps(
            self, sequence, axes=None, y_data='final', colormap = 'tab20b',
            sweep_list=None, **kwargs
            ):
        """
        Plots a sequence of regions on subplots.

        :param sequence: Sequence object containing regions to be plotted.
        :param axes: Matplotlib axes for plotting (default: None, creates new subplots).
        :param colormap: A string naming a pyplot colormap to draw the colors from.
        :param y_data: Name of the y-axis data (default: 'final').
        :return: Axes used for plotting.
        """
        num_regions = len(sequence.region_names)
        num_columns = min(num_regions, 3)  # You can adjust the number of columns as per your preference
        num_rows = (num_regions + num_columns - 1) // num_columns

        axes_supplied = (axes is not None)
        if not axes_supplied:
            fig, axes = plt.subplots(num_rows, num_columns, figsize=(self.config.figure_width, self.config.figure_width/3 * num_rows))
            if type(axes) is np.ndarray:
                axes = axes.flatten()
                # Remove any unused subplots
                for i in range(num_regions, len(axes)):
                    fig.delaxes(axes[i])
            else:
                axes = [axes]
        
        for i, region in enumerate(sequence.regions):
            ax = axes[i]

            self._plot_region_sweeps(region, axes=axes[i], y_data=y_data,
                                     colormap=colormap, sweep_list=sweep_list,
                                     **kwargs)
            ax.set_title(f'Region {sequence.region_names[i]}')

        plt.tight_layout()
        return axes

    def _plot_parameter_result(self, par_res, **kwargs):
        """
        Plotting a fit parameter result for a certain core level. We expect to plot things like the Amplitudes, Centers ....
        """
        fig, axes = plt.subplots(3,2, figsize=(self.config.figure_width, self.config.figure_width))
        plt.suptitle(par_res.core_level)
        axes = axes.flatten()
        ahs_alpha = kwargs.get('ahs_alpha', .1)
        big = np.finfo(float).max / 1e12


        if 'ahs_alpha' in kwargs:
            del kwargs['ahs_alpha']

        plt.sca(axes[0])
        plt.title('Centers')
        for pname in par_res.peak_names:
            ebc = plt.errorbar(par_res.sequence_names,par_res.centers[pname], par_res.centers_err[pname], label = pname, linestyle=':',marker='.', **kwargs)
            plt.ylabel('Position (eV)')
            color = ebc.lines[0].get_color()
            value = par_res.centers_max[pname][0]
            plt.axhspan(par_res.centers_min[pname][0], value if value != np.inf else big, alpha=ahs_alpha, color=color)

        plt.sca(axes[1])
        plt.title('Amplitudes')
        for pname in par_res.peak_names:
            ebc = plt.errorbar(par_res.sequence_names,par_res.amplitudes[pname], par_res.amplitudes_err[pname], label = pname, linestyle=':',marker='.', **kwargs)
            plt.ylabel('Intensity (arb. u.)')
            color = ebc.lines[0].get_color()
            value = par_res.amplitudes_max[pname][0]
            plt.axhspan(par_res.amplitudes_min[pname][0], value if value != np.inf else big, alpha=ahs_alpha, color=color)

        plt.sca(axes[2])
        plt.title('Areas')
        for pname in par_res.peak_names:
            plt.errorbar(par_res.sequence_names,par_res.areas[pname], par_res.areas_err[pname], label = pname,  linestyle=':',marker='.',**kwargs)
            plt.ylabel('Intensity (arb. u.)')

        plt.sca(axes[3])
        plt.title('Gauss Widths')
        for pname in par_res.peak_names:
            ebc = plt.errorbar(par_res.sequence_names,par_res.g_fwhms[pname], par_res.g_fwhms_err[pname], label = pname,  linestyle=':',marker='.',**kwargs)
            plt.ylabel('Width (eV)')
            color = ebc.lines[0].get_color()
            value = par_res.g_fwhms_max[pname][0]
            plt.axhspan(par_res.g_fwhms_min[pname][0], value if value != np.inf else big, alpha=ahs_alpha, color=color)

        plt.sca(axes[4])
        plt.title('Lorentz Widths')
        for pname in par_res.peak_names:
            ebc = plt.errorbar(par_res.sequence_names,par_res.l_fwhms[pname], par_res.l_fwhms_err[pname], label = pname, linestyle=':',marker='.', **kwargs)
            plt.ylabel('Width (eV)')
            color = ebc.lines[0].get_color()
            value = par_res.l_fwhms_max[pname][0]
            plt.axhspan(par_res.l_fwhms_min[pname][0], value if value != np.inf else big, alpha=ahs_alpha, color=color)

        plt.sca(axes[5])
        plt.title('Asymmetries')
        for pname in par_res.peak_names:
            ebc = plt.errorbar(par_res.sequence_names,par_res.asymmetries[pname], par_res.asymmetries_err[pname], label = pname, linestyle=':',marker='.', **kwargs)
            plt.ylabel('Asymmetry factor')
            color = ebc.lines[0].get_color()
            value = par_res.asymmetries_max[pname][0]
            plt.axhspan(par_res.asymmetries_min[pname][0], value if value != np.inf else big, alpha=0.05, color=color)

        for ax in axes:
            plt.sca(ax)
            plt.xticks(rotation=75, fontsize= 7)
            plt.legend()
            # set axlims to max+10% min-10%
            data_valid = False
            min = None
            max = None
            for i in range(len(ax.lines)): # find max of all lines
                data = ax.lines[i].get_data()[1]
                if np.isnan(data).sum():
                    continue
                if min is None:
                    min = np.min(data)
                    max = np.max(data)
                    data_valid = True
                else:
                    new_min = np.min(data)
                    new_max = np.max(data)
                    min = new_min if new_min<min else min
                    max = new_max  if new_max > max else max
            if data_valid:
                delta = max - min
                min -= 0.05 * delta
                max += 0.05 * delta
                plt.ylim(min, max)
                
        plt.tight_layout()
        return axes

    def _plot_peak_area(self, par_res, errorbar=False, axes=None, colors=None, **kwargs):
        """
        Plot the peak area for each sequence in the given parameter results.

        Parameters:
        par_res (ParameterResults): The parameter results object containing the peak areas.
        errorbar (bool, optional): Whether to plot error bars. Defaults to False.
        axis (matplotlib.axes.Axes, optional): The axis to plot on. If None, a new figure will be created. Defaults to None.
        colors (list, optional): The colors to use for each peak. If None, a default set of colors will be used. Defaults to None.
        **kwargs: Additional keyword arguments to be passed to the plot function.

        Returns:
        matplotlib.axes.Axes: The axis object containing the plot.

        """
        kwargs.setdefault('marker', '.')
        kwargs.setdefault('markersize', 4)
        if axes is None:
            plt.figure(figsize=(5, 4))
        else:
            plt.sca(axes)
        if colors is None:
            colors = ['C' + str(i) for i in range(10)]

        for i, k in enumerate(par_res.amplitudes.keys()):
            if errorbar:
                kwargs.setdefault('ls', ':')
                plt.errorbar(par_res.sequence_names, par_res.areas[k], par_res.areas_err[k], c=colors[i], label = k, **kwargs)
            else:
                kwargs.setdefault('ls', '-')
                plt.plot(par_res.sequence_names, par_res.areas[k], c=colors[i], label = k, **kwargs)

        plt.ylabel('Peak Area')
        plt.xticks(rotation=75, fontsize=7)
        plt.tight_layout()
        return plt.gca()
    
    def plot(self, thing_to_plot, axes=None, y_data=None, label=None, legend_features=None, **kwargs):
        """Dispatcher function that reacts on the caller and consequently returns _plot_region if there is a Region calling etc..."""
        if isinstance(thing_to_plot, Region):
            correct_function = self._plot_region
        elif isinstance(thing_to_plot, Sequence):
            correct_function = self._plot_sequence
        elif isinstance(thing_to_plot, SequenceGroup):
            correct_function = self._plot_sequence_group
        elif isinstance(thing_to_plot, poleval.fitter.ParameterResult):
            correct_function = self._plot_parameter_result
        else:
            raise NotImplemented('What did you even give me there?')
        
        # Make sure kwargs overwrite defaults
        if 'y_data' in kwargs.keys():
            y_data = kwargs['y_data']
            del kwargs['y_data']
        if 'axes' in kwargs.keys():
            axes = kwargs['axes']
            del kwargs['axes']
        if 'label' in kwargs.keys():
            label = kwargs['label']
            del kwargs['label']
        if 'legend_features' in kwargs.keys():
            legend_features = kwargs['legend_features']
        return correct_function(thing_to_plot, axes=axes, y_data=y_data, label=label, legend_features=legend_features,
                                **kwargs)

