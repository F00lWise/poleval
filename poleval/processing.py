import numpy as np
import matplotlib.pyplot as plt
import specqp


def make_region_modifier(read_column='final', overwrite=True, write_column='auto'):
    """
    This is a decorator factory for modifying a 'region' object by applying a function to its data and adding the result as a new column.

    :param read_column: The name of the column in the 'region' object from which data is read (default: 'final').
    :param overwrite: If True, overwrite an existing column with the same name (default: True).
    :param write_column: The name of the column to write the modified data to. If set to 'auto', it uses the name of the decorated function (default: 'auto').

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
        def wrapper(region, *args, **kwargs):
            nonlocal read_column, overwrite, write_column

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
            region.add_correction(func.__name__)

            return result

        return wrapper

    return decorator


# Define a stadart decorator that can be used
mod_region = make_region_modifier(read_column='final', write_column='final', overwrite=True)
