import numpy as np
import matplotlib.pyplot as plt
import specqp
import scipy as sc
from functools import wraps
import inspect
from .utilities import subtract_linear_bg, shirley_bkg

def make_region_modifier(read_column:str='final', overwrite:bool=True,
                         write_column:str='auto', correction_label:str=None):
    """
    This is a decorator factory for modifying a 'region' object by applying a function to its data and adding the result as a new column (or the same!).

    :param read_column: The name of the column in the 'region' object from which data is read (default: 'final').
    :param overwrite: If True, overwrite an existing column with the same name (default: True).
    :param write_column: The name of the column to write the modified data to. If set to 'auto', it uses the name of the decorated function (default: 'auto').
    :param correction_label: This will be appended to the "applied corrections". Default is the name of the passed function
    The decorated function should take two numpy.ndarray arguments, representing x and y data vectors, respectively, and return a numpy.ndarray of the same length.

    Example usage for use with a new function:

    @region_modification(read_column='counts', write_column='background_subtracted')
    def manipulate_data(x, y, *other_arguments):
        # Do some data manipulation using numpy logic
        return modified_data

    region = Region(<filename>)
    modified_data = subtract_linear_bg(region, *other_arguments)
    Plotter._plot_region(region, y_data='background_subtracted')

    Example usage for use with an imported function:

    """

    def decorator(func):
        @wraps(func)
        def wrapper(region, *args, **kwargs):
            nonlocal read_column, overwrite, write_column, correction_label

            # Read region data
            x = region.get_data('energy')
            y = region.get_data(read_column)

            # Execute the function
            result = func(x, y, *args, **kwargs)

            # Assert result type
            assert isinstance(result,
                              np.ndarray), 'Make sure the decorated function takes equal-length x and y vectors and returns an ndarray of the same length'

            # Write result into region
            if write_column == 'auto':
                write_column = func.__name__
            region.add_column(column_label=write_column, array=result, overwrite=overwrite)

            if correction_label is None:
                correction_label = func.__name__
            region.add_correction(correction_label)

            return result

        # Remove x and y from the function signature
        original_signature = inspect.signature(func)
        params = [inspect.Parameter("region", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        for p in original_signature.parameters.values():
            if p.name not in ("x", "y"):   # drop low-level args
                params.append(p)

        wrapper.__signature__ = inspect.Signature(params)
        return wrapper

    return decorator


# Define a stadart decorator that can be used
mod_region = make_region_modifier(read_column='final', write_column='final', overwrite=True)


@mod_region
def multiply_by_factor(x,y,factor):
    """
    Multipy with a factor to normalize the data
    """
    return y*factor

@mod_region
def normalize_by_constant(x,y,factor):
    """
    Divide by a factor to normalize the data
    """
    return y/factor

@mod_region
def normalize_by_max(x,y):
    """
    Divide by the maximum value of the data to normalize it.
    """
    return y/np.max(y)

@mod_region
def subtract_min(x,y, average_over=5):
    """
    Subtract the average of the <average_over> minimum values of the data from the data.
    """
    average_of_lowest = np.mean(np.sort(y)[:average_over])
    return y - average_of_lowest

@mod_region
def subtract_foot(x,y, average_over=5):
    """
    Subtract the average of the last <average_over>  values from the spectrum.
    """
    return y - np.mean(y[-average_over:])


@mod_region
def divide_foot(x,y, average_over=5):
    """
    Divide the spectrum by the average of the last <average_over>  values.
    """
    return y / np.mean(y[-average_over:])
    
#    SeqGroup.apply_by_region_name(specqp.Region.crop_region, ['O1s'], 536, 528.3,True)
def crop_region(region, start, end, overwrite=True):
    """
    Crop region to a certain energy range

    :param start: Start energy
    :param end: End energy
    :param overwrite: Edit the region in place. Only set this to false if you want to keep the original region and you catch the return of this function
    """
    return specqp.Region.crop_region(region, start, end, overwrite)

@make_region_modifier(read_column='energy', write_column='energy', overwrite=True)
def shift_x(x,y, offset):
    """
    Subtract offset from energy axis

    :param offset: energy offset
    """
    return x - offset

@mod_region
def add(x, y, offset):
    return y + offset

@mod_region
def smooth_savitzky(x, y, win, pol):
    """
    apply savitzky-golay filter to final
    
    :param win: Window
    :param pol: Polynomial order
    """
    return  sc.signal.savgol_filter(y, win, pol)


### Decorating functions from utilities

simple_linear_bkg = mod_region(subtract_linear_bg)

simple_shirley_bkg = mod_region(shirley_bkg)
