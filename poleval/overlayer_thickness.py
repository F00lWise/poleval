import xraylib as xl
import numpy as np
import haxquantpy as hx
import scipy as sc
import scipy.optimize
import os
import warnings


class Material:
    """A material as used in CoreLevel to define material properties like density, mass, valence electrons bandgap its name and the x-ray penetration depth. 
    
    Can calculate penetration depth using set_angle if needed."""
    def __init__(self, total_density, molecular_mass, valence_electrons, bandgap, name, xray_penetration_depth=None):
        self.total_density = total_density # Total density in g/cm3
        self.molecular_mass = molecular_mass # u
        self.valence_electrons = valence_electrons
        self.bandgap = bandgap  # eV
        self._name_ = name
        self.xray_penetration_depth = xray_penetration_depth # angstrom
        if xray_penetration_depth is None:
            warnings.warn("Initialization incomplete: X-Ray penetration depth requires set_angle() to be run")

    def set_angle(self, compound, angle, photon_energy):
        '''sets the incidence angle. and iff x-ray penetration depth is not defined yet it calculates the penetration depth.
         
          compound needs to be a chemical formula (Ni3Ga5) or a valid NIST Compound. angle as ° and photon energy as eV'''
        
        assert angle>=0, "Nope, we do not illuminate the backside ;)"
        
        # first calculate refractive index params
        density = self.total_density
        lam = 12398 / photon_energy # angstrom
        try:
            re = xl.Refractive_Index_Re(compound=compound, E=float(photon_energy) / 1000., density=density)
            im = xl.Refractive_Index_Im(compound=compound, E=float(photon_energy) / 1000., density=density)
            delta, beta = 1 - re, im

            # use Parrats formular to calculate penetration depth
            angle = np.radians(angle)
            if self.xray_penetration_depth is None:
                print("initizalizing xray_penetrationdepth.")
            self.xray_penetration_depth = np.sqrt(2) * lam / (4 * np.pi * np.sqrt(np.sqrt((angle ** 2 - 2 * delta) ** 2 + 4 * beta ** 2) - angle ** 2 + 2 * delta))
        except ValueError as error:
            print(error)
            if "NIST compound database" in str(error):
                print("Select a Nist Compound or enter valid chemical Formular like Ni3Ga5")
                print("NIST Compounds: https://physics.nist.gov/cgi-bin/Star/compos.pl")
            if "Spline extrapolation" in str(error):
                print("Energy should be enetered as eV")

    def get_imfp(self, kinetic_energy):
        """TPP-2M is the modified equation for estimating inelastic mean free paths (IMFP) of electrons with a certain kinetic energy.
        
        Params:
            kinetic_energy (float): in eV

        All other params are retrieved from self.

        S. Tanuma, C. J. Powell, D. R. Penn: Surf. Interf. Anal.,Vol. 21, 165 (1994)

        Ek    : Kinetic energy [eV]
        rho   : Density (g/cm**3)
        M     : Atomic or molar mass
        Nv    : Valence electrons
        Eg    : Bandgap energy [eV]

        returns IMFP in Angstroms [AA, or 1E-10 m]
        Bases on the implementation of surfsci.
        """
        Ek = kinetic_energy; rho = self.total_density; M = self.molecular_mass; Nv = self.valence_electrons; Eg = self.bandgap;
        U = Nv*rho/M
        C = 1.97 - 0.91*U
        D = 53.4 - 20.8*U
        Eplasmon = np.sqrt(829.4*U)
        gamma = 0.191*rho**-0.50
        betaM = -0.10 + 0.944/np.sqrt(Eplasmon**2 + Eg**2) + 0.069*rho**0.1

        return Ek/(Eplasmon**2*(betaM*np.log(gamma*Ek) - C/Ek+ D/Ek**2))
        
    def get_probe_depth(self, electron_imfp, penetration_depth=None):
        """Returns the combined probe depth of electrons leaving the surface and x-rays entering it"""
        if penetration_depth is None:
            assert self.xray_penetration_depth is not None, "penetration depth must be given or set in self.xray_penetration_depth"
            penetration_depth = self.xray_penetration_depth
        return 1 / (1 / electron_imfp   +   1 / penetration_depth)
    
    def save_to_file(self, path='./'):
        filename = self._name_ + '.txt'
        with open(path+filename, 'w') as file:
            file.write(f'Total density: {self.total_density}\n')
            file.write(f'Molecular mass: {self.molecular_mass}\n')
            file.write(f'Valence electrons: {self.valence_electrons}\n')
            file.write(f'Bandgap: {self.bandgap}\n')
            file.write(f'Xray penetration depth: {self.xray_penetration_depth}\n')
        print(f'Material {self._name_} saved to {path+filename}')
    
    @staticmethod
    def load_from_file(filename):
        #os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, 'r') as file:
            lines = file.readlines()
            total_density = float(lines[0].split(': ')[1])
            molecular_mass = float(lines[1].split(': ')[1])
            valence_electrons = float(lines[2].split(': ')[1])
            bandgap = float(lines[3].split(': ')[1])
            xray_penetration_depth = float(lines[4].split(': ')[1])
            name = os.path.basename(filename).split('.')[0]
            return Material(total_density=total_density, molecular_mass=molecular_mass, \
                            valence_electrons=valence_electrons, bandgap=bandgap, xray_penetration_depth=xray_penetration_depth, name=name)

class CoreLevel:
    """An XPS core-level using a material and creating properties like binding energy and its cross-section"""
    material: Material

    def __init__(self, element, level, spin, binding_energy, photon_energy, material, number_density, angle=12, verbose=False):
        """_summary_

        Parameters
        ----------
        element : str, Periodic Table symbol
        level : str, Core level, e.g. '1s', '2p', '3d'
        spin : str, Spin of the core level, e.g. '1_2', '3_2' (the underscore replaces a slash)
        binding_energy : float, Binding energy of the core level in eV
        photon_energy : float, Energy of the incident photon in eV
        number_density : float, Number density of the element in the material (in 1/m^3)
        material : Material, Material object of the material the core level is in
        """
        self.element = element
        self.level = level
        self.spin = spin
        self.binding_energy = binding_energy
        self.photon_energy = photon_energy
        self.kinetic_energy = photon_energy - binding_energy
        self.material = material
        self.number_density = number_density
        self.PI_cross_section = hx.PIC(element=element, core_level=f'{level}_{spin}', energy=photon_energy).integrate_ds_do(theta=angle)
        self.imfp = material.get_imfp(self.kinetic_energy)
        self._name_ = f'{element}_{level}{spin}'
        if verbose:
            print(f'For {self._name_} with rho_n={number_density}, found cross-section {self.PI_cross_section} and IMFP in {self.material._name_}: {self.imfp}')
        
    def save_to_file(self, filename):
        #split path from filename
        path = os.path.dirname(filename)
        #filename_only = os.path.basename(filename)
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # save material, since it is also needed to load the core level
        self.material.save_to_file(path+'/')
        
        with open(filename, 'w') as file:
            file.write(f'Element: {self.element}\n')
            file.write(f'Level: {self.level}\n')
            file.write(f'Spin: {self.spin}\n')
            file.write(f'Binding energy: {self.binding_energy}\n')
            file.write(f'Photon energy: {self.photon_energy}\n')
            file.write(f'Number density: {self.number_density}\n')
            file.write(f'PI cross section: {self.PI_cross_section}\n')
            file.write(f'IMFP: {self.imfp}\n') # This is not saved because it can be calculated from the material
            file.write(f'Material: {self.material._name_}\n') # save only name of the material and then save it separately

        print(f'Core level {self._name_} saved to {filename}')
            
    @staticmethod
    def load_from_file(filename):
        with open(filename, 'r') as file:
            lines = file.readlines()
            element = lines[0].split(': ')[1][:-1]
            level = lines[1].split(': ')[1][:-1]
            spin = lines[2].split(': ')[1][:-1]
            binding_energy = float(lines[3].split(': ')[1])
            photon_energy = float(lines[4].split(': ')[1])
            number_density = float(lines[5].split(': ')[1])
            # PI_cross_section = float(lines[6].split(': ')[1]) # This rather calculated again
            # imfp = float(lines[7].split(': ')[1]) # This is not loaded because it can be calculated from the material
            material_filename = lines[8].split(': ')[1][:-1]+'.txt'
            basepath = os.path.dirname(filename)
            material = Material.load_from_file(os.path.join(basepath,material_filename))
            return CoreLevel(element=element, level=level, spin=spin, binding_energy=binding_energy, \
                             photon_energy=photon_energy, material=material, number_density=number_density)

def simplified_adsorbate_thickness(signal_a: float, core_level_a: CoreLevel, signal_b: float, core_level_b: CoreLevel, normalized = False, verbose=False):
    """
    Calculates the thickness of an adsorbate layer on a substrate based on the signal of an adsorbate core level and a bulk core level.
    Uses the simplified closed-form expression

    Parameters
    ----------
    signal_a : float, Magnitude of adsorbate signal
    core_level_a : CoreLevel, Core level Object of the adsorbate
    signal_b : float, Magnitude of bulk signal
    core_level_b : CoreLevel, Core level Object of the bulk
    normalized : bool, Set to True if the data you are using is already normalized by the PI cross section
    verbose : bool, Print intermediate results or not
    
    Returns
    -------
    float, Thickness of the adsorbate layer in Å
    """
    probe_depth_a = core_level_a.material.get_probe_depth(core_level_a.imfp)
    probe_depth_b = core_level_b.material.get_probe_depth(core_level_b.imfp)
    if verbose:
        print(f'Effective probe depth through adsorbate {core_level_a.material._name_}: {probe_depth_a} Å')
        print(f'Effective probe depth through bulk {core_level_b.material._name_}: {probe_depth_b} Å')
    cs_a = core_level_a.PI_cross_section if not normalized else 1
    cs_b = core_level_b.PI_cross_section if not normalized else 1
    ratio = (signal_a * probe_depth_b * core_level_b.number_density * cs_b) /\
            (signal_b * probe_depth_a * core_level_a.number_density * cs_a)
    return probe_depth_a * np.log(ratio + 1)


def simplified_adsorbate_thickness_double_substrate(signal_a: float, core_level_a: CoreLevel, signal_b: float, core_level_b: CoreLevel, 
                                                    signal_c: float, core_level_c: CoreLevel, normalized = False):
    """
    Similar to simplified_adsorbate_thickness, but for two bulk core levels.
    
    Parameters
    ----------
    signal_a : float, Magnitude of adsorbate signal
    core_level_a : CoreLevel, Core level Object of the adsorbate
    signal_b : float, Magnitude of bulk signal
    core_level_b : CoreLevel, Core level Object of the first bulk
    signal_c : float, Magnitude of bulk signal
    core_level_c : CoreLevel, Core level Object of the second bulk
    normalized : bool, Set to True if the data you are using is already normalized by the PI cross section
    """
    probe_depth_a = core_level_a.material.get_probe_depth(core_level_a.imfp)
    probe_depth_b = core_level_b.material.get_probe_depth(core_level_b.imfp)
    probe_depth_c = core_level_c.material.get_probe_depth(core_level_c.imfp)
    cs_a = core_level_a.PI_cross_section if not normalized else 1
    cs_b = core_level_b.PI_cross_section if not normalized else 1
    cs_c = core_level_c.PI_cross_section if not normalized else 1
    ratio = (signal_a / (signal_b + signal_c)) * ((probe_depth_b * core_level_b.number_density * cs_b) + \
                                                  (probe_depth_c * core_level_c.number_density * cs_c)) / \
                                                  (probe_depth_a * core_level_a.number_density * cs_a)
    return probe_depth_a * np.log(ratio + 1)

def ratio_equation(thickness: float, signal_a: float, core_level_a: CoreLevel, signal_b: float, core_level_b: CoreLevel, normalized=False, verbose=False):
    """
    Equation to solve for the thickness of an adsorbate layer on a substrate.
    This is the equation that is solved by the find_thickness function when not using the simplified closed expression
    """
    lambda_a_A = core_level_a.material.get_probe_depth(core_level_a.imfp)
    lambda_b_B = core_level_b.material.get_probe_depth(core_level_b.imfp)
    outgoing_imfp = core_level_a.material.get_imfp(kinetic_energy=core_level_b.kinetic_energy)
    lambda_a_B = core_level_b.material.get_probe_depth(outgoing_imfp, core_level_a.material.xray_penetration_depth)
    if verbose:
        print(f'Effective probe depth of {core_level_a._name_} through {core_level_a.material._name_}: {lambda_a_A}' )
        print(f'Effective probe depth of {core_level_b._name_} through {core_level_b.material._name_}: {lambda_b_B}' )
        print(f'Effective probe depth of {core_level_b._name_} through {core_level_a.material._name_}: {lambda_a_B}' )

    cs_a = core_level_a.PI_cross_section if not normalized else 1
    cs_b = core_level_b.PI_cross_section if not normalized else 1
    
    adsorbate_signal_calculation =  core_level_a.number_density *\
                                    cs_a * \
                                    lambda_a_A *\
                                    (1 - np.exp((-1) * thickness / lambda_a_A))
    bulk_signal_calculation = core_level_b.number_density * cs_b * lambda_b_B * np.exp((-1) * thickness / lambda_a_B)
    return (adsorbate_signal_calculation / bulk_signal_calculation) - (signal_a / signal_b)

def find_thickness(signal_a: float, core_level_a: CoreLevel, signal_b: float, core_level_b: CoreLevel, normalized = False, verbose = False, all_verbose=False) -> float:
    """
    Calculates the thickness of an adsorbate layer on a substrate based on the signal of an adsorbate core level and a bulk core level.
    Uses the ratio_equation to solve for the thickness.
    
    Parameters
    ----------
    signal_a : float, Magnitude of adsorbate signal
    core_level_a : CoreLevel, Core level Object of the adsorbate
    signal_b : float, Magnitude of bulk signal
    core_level_b : CoreLevel, Core level Object of the bulk
    normalized : bool, Set to True if the data you are using is already normalized by the PI cross section
    verbose : bool, Print intermediate results or not
    all_verbose : bool, Print intermediate results even more

    Returns
    -------
    float, Thickness of the adsorbate
    """
    estimate = simplified_adsorbate_thickness(signal_a, core_level_a, signal_b, core_level_b, normalized, verbose = all_verbose)
    if verbose:
        print(f'Initial thickness estimate of {core_level_a.material._name_} on {core_level_b.material._name_} (based on {core_level_b.element} signal): {estimate} Å')
    thickness = sc.optimize.fsolve(ratio_equation, estimate, args=(signal_a, core_level_a, signal_b, core_level_b, normalized, all_verbose))[0]
    return thickness

def ratio_equation_double_substrate(thickness: float, signal_a: float, core_level_a: CoreLevel, signal_b: float, core_level_b: CoreLevel,
                                    signal_c: float, core_level_c: CoreLevel, normalized=False):
    """
    Similar to find_thickness, but for two bulk core levels.
    
    Parameters
    ----------
    signal_a : float, Magnitude of adsorbate signal
    core_level_a : CoreLevel, Core level Object of the adsorbate
    signal_b : float, Magnitude of bulk signal
    core_level_b : CoreLevel, Core level Object of the first bulk
    signal_c : float, Magnitude of bulk signal
    core_level_c : CoreLevel, Core level Object of the second bulk
    normalized : bool, Set to True if the data you are using is already normalized by the PI cross section
    """
    lambda_a_A = core_level_a.material.get_probe_depth(core_level_a.imfp)
    lambda_b_B = core_level_b.material.get_probe_depth(core_level_b.imfp)
    lambda_c_C = core_level_c.material.get_probe_depth(core_level_c.imfp)
    lambda_a_B = core_level_c.material.get_probe_depth(core_level_a.material.get_imfp(kinetic_energy=core_level_b.kinetic_energy), core_level_a.material.xray_penetration_depth)
    lambda_a_C = core_level_a.material.get_probe_depth(core_level_a.material.get_imfp(kinetic_energy=core_level_c.kinetic_energy), core_level_a.material.xray_penetration_depth)
    cs_a = core_level_a.PI_cross_section if not normalized else 1
    cs_b = core_level_b.PI_cross_section if not normalized else 1
    cs_c = core_level_c.PI_cross_section if not normalized else 1
    
    adsorbate_signal_calculation =  core_level_a.number_density *\
                                    cs_a * \
                                    lambda_a_A*\
                                    (1-np.exp((-1)*thickness/ lambda_a_A))
                                    
    bulk_signal_calculation = core_level_b.number_density * cs_b * lambda_b_B * np.exp((-1)*thickness/ lambda_a_B) +\
                             core_level_c.number_density * cs_c * lambda_c_C * np.exp((-1)*thickness/ lambda_a_C)
    return (adsorbate_signal_calculation/bulk_signal_calculation) - (signal_a/(signal_b+signal_c))

def find_thickness_double_substrate(signal_a:float, core_level_a: CoreLevel, signal_b:float, core_level_b: CoreLevel,
                                     signal_c:float, core_level_c: CoreLevel, normalized=False, verbose = True):
    """First finds a guess of the thickness for a double substrate using simplified_adsorbate_thickness_double_substrate and then refines it using ratio_equation_double_substrate"""
    estimate = simplified_adsorbate_thickness_double_substrate(signal_a, core_level_a, signal_b, core_level_b, signal_c, core_level_c, normalized=normalized)
    if verbose:
        print(f'Initial thickness estimate of {core_level_a.material._name_} on {core_level_b.material._name_} (Based on two signals): {estimate} Å')
    thickness = sc.optimize.fsolve(ratio_equation_double_substrate, estimate, args=(signal_a, core_level_a, signal_b, core_level_b, signal_c, core_level_c, normalized))[0]
    return thickness
