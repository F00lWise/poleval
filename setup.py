from setuptools import setup, find_packages

setup(
    name='poleval',
    version='1.0',
    description='This tool enables convenient loading and plotting of AP-HAXPES data within jupyter notebooks.',
    author='Robin Y. Engel and Patrick Lömker',
    author_email='robin.engel@fysik.su.se, patrick.loemker@fysik.su.se',
    python_requires='>3.10.0',
    packages=find_packages(),
    url='https://gitlab.fysik.su.se/operando-catalysis-spectroscopy/polariseval',
    install_requires=[
        "specqp",
        "lmfit",
        "numpy",
        "pandas",
        "xraylib",
        "scipy",
        "matplotlib",
        "haxquantpy",
        "pyyaml",
        "numba",
        "notebook",
        "ipympl",
        "openpyxl"
    ],
    
)