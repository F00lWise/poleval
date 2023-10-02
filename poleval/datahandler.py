import specqp
import numpy as np
import matplotlib.pyplot as plt
import warnings
import copy


# noinspection PyUnresolvedReferences
class ExperimentConfig:
    """
    Standard entries to the parameter dictionary config_dict:

    basic_params (all are required):
    'datadir': str, where to read data from
    'prefix': prefix for data files
    'photon energy': float
    'normalize_by_sweeps': bool
    'normalize_by_dwell_time': bool
    'binding': True if binding energy axis, False for kinetic

    additional params (optional):
    'T_calib_setpoints': list of setpoints
    'T_calib_measured_points': list of measured points
    'energy_shift': float by which every spectrum will be shifted upon loading from file

    """
    # attributes
    additional_params = list[str]
    basic_params = list[str]
    T_calib_fit = None

    def __eq__(self, other):
        matching = True
        for attr_name in self.basic_params:
            matching = matching and self.__getattribute__(attr_name) == other.__getattribute__(attr_name)

        for attr_name in self.additional_params:
            matching = matching and self.__getattribute__(attr_name) == other.__getattribute__(attr_name)
        return matching

    # methods:

    @staticmethod
    def T_calib_config(T_calib_setpoints: list[float], T_calib_measured_points: list[float]):
        """
        Configure temperature calibration to account for the gas-cooling induced offset (measured by Christopher)
        :param T_calib_setpoints:
        :param T_calib_measured_points:
        :return: T_calib_fit
        """
        return np.poly1d(np.polyfit(T_calib_setpoints, T_calib_measured_points, 3))

    def T_calib(self, T_set: float) -> float:
        """
        Return calibrated temperature
        :param T_set:
        :return:
        """
        T_real = int(np.round(T_set - self.T_calib_fit(T_set), 0)) + 273  # Temperature converted to K
        return T_real

    def __init__(self, config_dict):
        self.basic_params = ['datadir', 'prefix', 'photon_energy', 'normalize_by_sweeps',
                             'normalize_by_dwell_time', 'binding']

        # Save basic fields
        for par in self.basic_params:
            try:
                self.__setattr__(par, config_dict[par])
            except KeyError:
                print(f'Parameter {par} not found in config dict.')

        # Save additional fields
        self.additional_params = [k for k in config_dict.keys() if
                                  k not in self.basic_params]  # Additional params are all that are given and not basic
        for k in self.additional_params:
            self.__setattr__(k, config_dict[k])

        if ('T_calib_setpoints' in self.additional_params) and ('T_calib_measured_points' in self.additional_params):
            # calculate the temperature calibration
            self.T_calib_fit = self.T_calib_config(T_calib_setpoints=self.T_calib_setpoints,
                                                   T_calib_measured_points=self.T_calib_measured_points)


class Sequence:
    """
    A class representing a one set of regions acquired together.

    Attributes:
    - name (str): The name of the sequence.
    - regions (list[specqp.Region]): A list of Region objects that make up the sequence.
    - Config (ExperimentConfig): The configuration for the experiment associated with the sequence.
    - region_names (list[str]): A list of names for each region in the sequence.

    Methods:
    - _correct_filename(datadir, file_to_load, prefix): Correctly generates a filename for loading data.
    - __init__(config, to_load, name=None): Initializes a Sequence instance, either by loading data from a file or from a list of regions.
    - __add__(other): Allows for adding two Sequence objects together by adding each corresponding region using region.__add__

    Example usage:

    config = ExperimentConfig(...)
    seq = Sequence(config, '0242.txt')
    reg = seq.regions[0]
    """

    name: str
    regions: list[specqp.Region]
    config: ExperimentConfig
    region_names: list[str]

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
            else:
                return datadir + f'{file_to_load}.txt'
        elif type(file_to_load) is int:
            return datadir + prefix + str(file_to_load).rjust(4, '0') + '.txt'
        else:
            raise ValueError(
                f'Cannot generate a valid filename from given s{type(file_to_load)} value ' + str(file_to_load))

    def __init__(self, config: ExperimentConfig, to_load, name=None) -> None:
        """
        Initializes a Sequence instance.

        :param config: ExperimentConfig object defining parameters that do not change (frequently) during the experiment.
        :param to_load: Either a file name (int or string) or a list of regions.
        :param name: Name to assign to the sequence (optional).
        """

        self.config = config

        loading_from_file = None
        # Load from data
        if type(to_load) in (str, int):
            loading_from_file = True
            self.regions = specqp.datahandler.load_scienta_txt(
                filename=self._correct_filename(config.datadir, to_load, prefix=config.prefix))

            # If not given, generate a name for the sequence from the filename
            if name is None:
                name = self._correct_filename(datadir='/', file_to_load=to_load, prefix=config.prefix)[1:-4]

        # alternatively generate directly from a given list of regions
        elif type(to_load) is list and type(to_load[0] is specqp.Region):
            loading_from_file = False
            self.regions = to_load
            if name is None:
                warnings.warn('No explicit name given for new sequence. Naming it Unnamed sequence')
                name = 'Unnamed sequence'

        self.name = name  # Save out the region names separately for convenience
        self.region_names = [reg.get_id().split(' : ')[1] for reg in self.regions]

        ## apply basic corrections only if loading from file:
        if loading_from_file:
            for region in self.regions:
                if self.config.binding:
                    if region.is_binding():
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
    def __add__(self, other, enforce_correspondence=True):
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
                # If the region exists in other, merge the regions from both sequences
                merged_region = self.regions[self_index] + other.regions[other_index]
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
        summed_sequence = Sequence(self.config, new_regions, name=self.name + '+' + other.name)
        summed_sequence.region_names = merged_region_names

        return summed_sequence

    def plot(self, *args, **kwargs):
        return Plotter.plot(self, *args,**kwargs)

    def apply_to_all(self, fun, *args, **kwargs):
        for region in self.regions:
            fun(region, *args, **kwargs)

    def apply_by_region_name(self,fun, region_names: list[str], *args,**kwargs):
        modified_count = 0
        for rname, region in zip(self.region_names, self.regions):
            if rname in region_names:
                fun(region, *args, **kwargs)
                modified_count+=1
        assert modified_count == len(region_names), f'Not all of {region_names} were found and modified in this Series\' regions, which are {self.region_names}.'



class SequenceGroup:
    """
    A class representing a group of sequences to be treated together. This usually represents a measurement series which can then be averaged or compared.

    Attributes:
    - sequences (list[Sequence]): A list of Sequence objects
    - region_names (list[str]): A list of region names common to all sequences in the group.

    Methods:
    - __init__(config, sequence_list): Initializes a SequenceGroup instance from a list of sequences or filenames.
    - sum_regions(): Adds all sequences in the group together, assuming all regions correspond.

    Example usage:

    config = ExperimentConfig(...)
    SG = SequenceGroup(config, [242, 243])
    """
    sequences: list[Sequence]
    region_names: list[str]
    name: str

    def __init__(self, config, sequence_list, name=None):
        """
        Initializes a SequenceGroup instance from a list of sequences (or filenames).

        :param config: ExperimentConfig object defining experiment configuration.
        :param name: Optional name of the sequence group. Otherwise uses name of the first sequence
        :param sequence_list: A list containing Sequence objects, file-names as strings, or run numbers as integers.
        """

        # Generate list
        self.sequences = []
        for i, new_input in enumerate(sequence_list):
            if type(new_input) is Sequence:
                new_sequence = new_input
            elif type(new_input) in (str, int):
                new_sequence = Sequence(config, new_input)
            else:
                raise ValueError('Cannot make a sequence from that sequence_list parameter.')

            # If this is the first sequence
            if i == 0:
                self.region_names = new_sequence.region_names
            else:
                # if this is an additional sequence
                assert all([regName in self.region_names for regName in
                            new_sequence.region_names]), f"The new sequence contains at least one region that is not yet in this sequence"
                # TODO: allow for explicit exceptions

            # finally
            self.sequences.append(new_sequence)

        # give it a name
        if name is None:
            self.name = self.sequences[0].name + '-group'
        else:
            self.name = name

    # TODO: Consistency checks!!

    def sum_regions(self, name=None, enforce_correspondence=True) -> Sequence:
        """
        Adds all sequences in the group together.
        This only works if all the Regions correspond.

        :name: Optional name for the result sequence, otherwise uses SUM: <self.name>
        :return: A new Sequence object representing the sum of the regions.
        """
        new_seq = copy.deepcopy(self.sequences[0])
        for add_seq in self.sequences[1:]:
            new_seq = new_seq.__add__(add_seq, enforce_correspondence)

        if name is None:
            new_seq.name = 'SUM:' + self.name
        else:
            new_seq.name = name
        return new_seq


    def apply_to_all(self, fun, *args, **kwargs):
        for seq in self.sequences:
            seq.apply_to_all(fun, *args, **kwargs)

    def apply_by_region_name(self, fun, region_names: list[str], *args, **kwargs):
        for seq in self.sequences:
            seq.apply_by_region_name(fun, region_names, *args, **kwargs)


    def plot(self, *args, **kwargs):
        return Plotter.plot(self, *args,**kwargs)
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

    # TODO: Implement non-statc functionality OR dont make it a class.

    def __init__(self, config):
        """
        Initializes a Plotter object with an associated ExperimentConfig.

        :param config: ExperimentConfig object defining experiment configuration.
        """
        self.config = config

    @staticmethod
    def _plot_region(region, axes=None, label=None, legend_features=None, x_data='energy', y_data='final', **kwargs):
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
            axes.set_xlabel('Binding Energy')
        else:
            axes.set_xlabel('Kinetic Energy')
        axes.legend()
        return axes

    @staticmethod
    def _plot_sequence(sequence, axes=None, label=None, legend_features=None, y_data='final', **kwargs):
        """
        Plots a sequence of regions on subplots.

        :param sequence: Sequence object containing regions to be plotted.
        :param axes: Matplotlib axes for plotting (default: None, creates new subplots).
        :param legend_features: List of region properties to include in the legend label (default: None).
        :param y_data: Name of the y-axis data (default: 'final').
        :return: Axes used for plotting.
        """
        num_regions = len(sequence.region_names)
        num_columns = min(num_regions, 3)  # You can adjust the number of columns as per your preference
        num_rows = (num_regions + num_columns - 1) // num_columns

        axes_supplied = (axes is not None)
        if not axes_supplied:
            fig, axes = plt.subplots(num_rows, num_columns, figsize=(12, 4 * num_rows))
            axes = axes.flatten()


        if (label is None) and (legend_features is None):
            label = sequence.name

        for i, region in enumerate(sequence.regions):
            ax = axes[i]
            Plotter._plot_region(region, axes=axes[i], label=label, legend_features=legend_features, y_data=y_data,
                                 **kwargs)
            ax.set_title(f'Region {sequence.region_names[i]}')

        if not axes_supplied:
            # Remove any unused subplots
            for i in range(num_regions, len(axes)):
                fig.delaxes(axes[i])

        plt.tight_layout()
        return axes

    @staticmethod
    def _plot_sequence_group(sequence_group, axes=None, y_data='final', label=None, legend_features=None, **kwargs):
        """
        Plots a group of sequences on subplots.

        :param sequence_group: SequenceGroup object containing sequences to be plotted.
        :param axes: Matplotlib axes for plotting (default: None, creates new subplots).
        :param legend_features: List of region properties to include in the legend label (default: None).
        :param y_data: Name of the y-axis data (default: 'final').
        """
        for sequence in sequence_group.sequences:
            axes = Plotter._plot_sequence(sequence, axes, y_data=y_data, label=label, legend_features=legend_features,
                                          **kwargs)
        return axes

    @staticmethod
    def plot(thing_to_plot, axes=None, y_data='final', label=None, legend_features=None, **kwargs):
        if isinstance(thing_to_plot, specqp.datahandler.Region):
            correct_function = Plotter._plot_region
        elif isinstance(thing_to_plot, Sequence):
            correct_function = Plotter._plot_sequence
        elif isinstance(thing_to_plot, SequenceGroup):
            correct_function = Plotter._plot_sequence_group
        else:
            raise NotImplemented('What did you even give me there?')
        return correct_function(thing_to_plot, axes=axes, y_data=y_data, label=label, legend_features=legend_features,
                                **kwargs)
