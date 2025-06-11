import numpy as np
import scipy as sc

def flatten_list(nested_list):
    """assume you have a list of lists and you prefer it to be a list where the list elements are appended."""
    flat_list = []
    for row in nested_list:
        flat_list.extend(row)
    return flat_list


def shirley_bkg(x, y, bounds=(None, None), backwards=True, shirley_endpoint=None, shirley_endpoint_width=20,
                compare_end=False):
    """
    Shirley function
    Params:
        x: the array with energy data unused.
        y: the array containing intensity data
        backwards: if x is backwards 
        shirley_endpoint: point in the spectrum from which the max background value is extracted, normally its the lasty point
        shirley_endpoint_width: averaging values around shirley_endpoint?
        compare_end: if True, raises the end of the shirley background to match the spectrum[shirley_endpoint], otherwise, matches both at shirley_endpoint
    """
    # Copy and flip spectrum
    spec = y.copy()
    if backwards:  # Backwards to true to integrate from last index to first.
        spec = spec[bounds[0]:bounds[1]][::-1]
    else:
        spec = spec[bounds[0]:bounds[1]]

    # Set maximum
    if shirley_endpoint is None:
        mx = np.nanmean(spec[np.isfinite(spec)][-shirley_endpoint_width:-1])
        shirley_endpoint = 1
    else:
        mx = np.nanmean(spec[len(spec) - shirley_endpoint - shirley_endpoint_width:len(spec) - shirley_endpoint])

    def calc_shirley(spec, c):
        N = len(spec)
        B = np.zeros(N)
        T = np.zeros(N)

        for i in range(N):
            if i == 0:
                B[0] = 0
                T[0] = spec[0]
                continue
            B[i] = np.sum(T[:i - 1]) * c
            T[i] = spec[i] - B[i]
            if T[i] < 0: T[i] = 0
        return B, T

    def minimizable(c, spec, mx):
        B, T = calc_shirley(spec, c)
        if compare_end:
            return np.abs(B[-1] - mx)
        else:
            return np.abs(B[-(shirley_endpoint + 1)] - mx)

    # Initial guess for c
    c = mx / np.sum(spec)

    res = sc.optimize.minimize(minimizable, c, args=(spec, mx))
    B, T = calc_shirley(spec, res.x)

    if backwards:
        return (spec-B)[::-1]
    else:
        return spec-B

def subtract_linear_bg(x, y, endpoint_widths=1):
    """
    Subtract linear background from the input data.

    :param x: energy axis
    :param y: y-axis data.
    :param endpoint_widths: Either an integer, in which case the ends of y are averaged over so many points;
                            or a tuple or list of integers or tuples, e.g. (2, 3) or [(2, 3), (5, 6)],
                            in which case the ends are averaged over different lengths or regions.
    :return: Data with linear background subtracted.
    """

    if isinstance(endpoint_widths, int):
        left_width = endpoint_widths
        right_width = endpoint_widths
    elif isinstance(endpoint_widths, (tuple, list)):
        if len(endpoint_widths) == 2:
            left, right = endpoint_widths
            if isinstance(left, int) and isinstance(right, int):
                left_width = left
                right_width = right
            elif isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
                """
                In this case, I calculate a line between the middle of the two x-ranges given
                """

                def indices_between(x, x1, x2):
                    if x1 < x2:
                        return (x > x1) & (x < x2)
                    elif x1 > x2:
                        return (x > x2) & (x < x1)

                x_indizes_left = indices_between(x, *left)
                x_indizes_right = indices_between(x, *right)

                xmid_left = (left[0] + left[1]) / 2
                xmid_right = (right[0] + right[1]) / 2

                ymid_left = np.nanmean(y[x_indizes_left])
                ymid_right = np.nanmean(y[x_indizes_right])

                p = np.polyfit([xmid_left, xmid_right], [ymid_left, ymid_right], 1)
                bg = np.polyval(p, x)

                return y - bg

            else:
                raise ValueError("Invalid format for endpoint_widths elements")
        else:
            raise ValueError("Invalid format for endpoint_widths")
    else:
        raise ValueError("Invalid format for endpoint_widths")

    if 'left_val' not in locals():
        left_val = np.mean(y[:left_width])
    if 'right_val' not in locals():
        right_val = np.mean(y[-right_width:])

    Npoints = len(x)
    bg = np.linspace(left_val, right_val, Npoints)

    return y - bg


def binn_x(x, N):
    """
    Bins the an axis into bins of size N and returns the binned x values.

    Parameters:
        x (array-like): The x values to be binned.
        N (int): The size of bins to create.

    Returns:
        new_x (ndarray): The binned x values.
    """
    newlen = len(x) // N
    if len(x) % N != 0:
        newlen += 1
    new_x = np.zeros(newlen)

    for i in range(len(x) // N):
        new_x[i] = np.mean(x[i * N: (i + 1) * N])
        
    # Deal with the leftover binn
    if len(x) % N != 0:
        new_x[-1] = np.mean(x[i * N: -1])
    return new_x