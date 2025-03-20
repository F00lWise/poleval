# Overview

Poleval is a python package that builds on the specqp and haxquantpy packages with the design goal to enable a generalized and quick way to evaluate spectra taken with the POLARIS instrument.
The data are loaded as Region objects, inheriting functionality for the contained GUI-based tool specqp, but these regions are loaded as Sequences, corresponding to one run or acquisition during the beamtime. For the purpose of evaluation, Sequences can be grouped into SequenceGroups, which can then be plotted and treated together.

Furthermore, poleval implements a fitting functionality which once more utlizes the fitters made by specqp, aiming to make fitting of large sets of data as simple and consistent as possible.


# Installation
```
git clone --recursive https://gitlab.fysik.su.se/operando-catalysis-spectroscopy/polariseval.git
cd polariseval
pip install -e ./haxquantpy ./specqp ./
```


# Example Notebooks

If you use the provided example data, it is likely that the original timestamps of the files were altered, which breaks the metadata import.
Run the "restore_timpestamps.py" script in the data folder to restore the example data timestamps before running the example notebooks.

## 0 - Quickstart
This is a quick summary of how a full analysis with POLEVAL may look like. In contrast to the other notebooks below, it does not attempt to demponstrate details of the implementation, but shows all major steps of an analysis.

## 1 - Data Loading and Handling
 This notebook demonstrates how to load and plot data. It covers operations such as loading data, grouping data, and plotting data to visualize the results. The examples are written such as to enable a lower-level understanding of how these features are built up.

## 2 - Data Manipulation
 This notebook demonstrates how to do data manipulations, especially how to subtract background and how to normalize data. While the most common operations are pre-defined in the package, the notebook also shows how to define custom operations and apply them to the data.

## 3 - Fitting
This notebook showcases the fitting functionality of the POLARISeval package. It demonstrates how to fit data using the available fitters from the specqp package within the poleval context and plot and evaluate the results.

## 4 - Sweep Processing
This notebook shows how to plot and filter individual sweeps within a region or sequence, and how to binn it into a SequenceGroup.

## 5 Overlayer Estimation
This notebook shows how an overlayer estimation may be set up in a more step-by-step manner compared to the version shown in the Quickstart notebook.

## 6 - Generate Run table
This notebook shows how a run table can be generated.


# Implementation Details


## Mathmatic Description of the Overlayer Thickness model

We use a model for estimating the adsorbate coverage assumes a single homogeneous flat adsorbate (indexed *a*) on top of an equally flat and homogeneous semi-infinite bulk substrate (potentially of two constituents, "double substrate"). It is meant to give estimates for thicknesses on the Angstrom scale, and does not account for surface roughness, as well as reflections or standing-wave effects. The rationale  for this is that the differences in X-ray intensity, which adsorbates should experience, are negligible because they are on 10 nm scales and adsorbates on the 0.2 nm scale.


**Variables:**
-  $\lambda_p$: X-ray penetration length (at the given incidence angle) \[m]
- $\lambda_e$:  Electron escape depths \[m]
- $\lambda'$: Effective probing depth \[m]
- $I_0$: Incident intensity
- $\rho$: Density \[atoms m^-3]
- $\sigma$: Photo-ionization cross-section \[m^-2]
- $d$: Adsorbate layer thickness \[m]
- $z$: Sample depth
- $S$: Signal intensity from photoelectrons leaving the sample (not accounting for instrumental functions)

The subscripts $a$ and $b$ are used for the absorbate and bulk, respectively, and $A,B$ for the respective core-levels. The effective probing depth is:

$$
\frac{1}{\lambda'} = \frac{1}{\lambda_p} + \frac{1}{\lambda_e}
$$

For a single-layered system, we can describe the detectable signal strength as:
$$
S=I_0 \rho \sigma \lambda'
$$
Considering a bilayer system, the integration has to be performed explicitly. 
The signal from the adsorbate layer becomes:
$$
S_a = I_0 \rho_a \sigma_a \int_0^{d}e^{-\frac{z}{\lambda_{a,A}'}} dz = I_0 \rho_a \sigma_a \lambda_{a,A}' \left( 1-e^{-\frac{d}{\lambda_{a,A}'}} \right)
$$
While the signal of the bulk is attenuated by two additional exponential terms representing the attenuation of the incident X-rays and the scattering of the emitted electrons in the adsorbate layer, respectively.
$$
S_b = I_0 e^{-\frac{d}{\lambda_{p,a}}} \rho_b \sigma_b \lambda_{b,B}' e^{-\frac{d}{\lambda_{e,a,B}}}
$$

Since the precise sensitivity of the experimental setup is challenging to characterise, the more reliable experimental quantity is the ratio of adsorbate and bulk signal. This becomes:
$$
\frac{S_a}{S_b} = \frac{I_0 \rho_a \sigma_a \lambda_{a,A}' \left( 1-e^{-\frac{d}{\lambda_{a,A}'}} \right)}{I_0 \rho_b \sigma_b \lambda_{b,B}' e^{-\frac{d}{\lambda_{a,B}'}}}
$$
We cannot solve this equation analytically, but instead employ a root finding algorithm (scipy.optimize.fsolve) to solve for $d$.
This is implemented in the poleval.overlayer_thickness.find_thickness(...) function.

## Simplified form

Under the approximation that the effective probe depth in the adsorbate are equal for both core levels $\lambda_{a,A}' \simeq \lambda_{a,B}'$, we can write out an analytically closed form for $d$:
$$
d = λ_a' log \left( \frac{S_a λ_b' ρ_b σ_b}{S_b λ_a' ρ_a σ_a} + 1 \right) 
$$
This is implemented in poleval.overlayer_thickness.simplified_adsorbate_thickness(...) and is also used as an initial guess for the root finding algorithm.

## Composite substrate
If two substrate core levels have been measured, e.g. because the substrate is an alloy, one may use both of those signals for a more accurate thickness estimate. This is described by this formula:
$$
\frac{S_a}{S_b + S_c} = \frac{\rho_a \sigma_a \lambda_{a,A}' (1-e^{-d/\lambda_{a,A}'})}{\rho_b \sigma_b \lambda_{b,B}' e^{-d/\lambda_{a,B}'}+\rho_c \sigma_c \lambda_{c,C}' e^{-d/\lambda_{a,C}'}},$$ 
where the index $c$ describes the second substrate element (and core level $C$), and implemented in the poleval.overlayer_thickness.find_thickness_double_substrate(...) function.





