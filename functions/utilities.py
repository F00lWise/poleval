def flatten_list(nested_list):
    flat_list = []
    for row in nested_list:
        flat_list.extend(row)
    return flat_list


def shirley_bkg(rawspec, bounds=(None, None), backwards=True, shirley_endpoint=None, shirley_endpoint_width=20,
                compare_end=False):
    """
    Robins shirley function

    shirley_endpoint: point in the spectrum from which the max background value is extracted, normally its the lasty point
    shirley_endpoint_width: averaging values around shirley_endpoint?
    compare_end: if True, raises the end of the shirley background to match the spectrum[shirley_endpoint], otherwise, matches both at shirley_endpoint
    """
    # Copy and flip spectrum
    spec = rawspec.copy()
    if backwards:  # Backwards to true to integrate from last index to first.
        spec = spec[bounds[0]:bounds[1]][::-1]
    else:
        spec = spec[bounds[0]:bounds[1]]

    # Set maximum
    if shirley_endpoint is None:
        mx = np.nanmean(spec[np.isfinite(spec)][-shirley_endpoint_width:-1])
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

    res = scipy.optimize.minimize(minimizable, c, args=(spec, mx))
    B, T = calc_shirley(spec, res.x)

    if backwards:
        return B[::-1]
    else:
        return B
