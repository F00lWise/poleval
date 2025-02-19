from setuptools import setup, find_packages

setup(
    name='poleval',
    version='0.1',
    description='A wrapper around specqp that enables convenient loading and plotting data within jupyter notebooks.',
    author='Robin Y. Engel',
    author_email='robin.engel@fysik.su.se',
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
        "surfsci",
        "pyyaml",
        "numba",
        "notebook",
        "ipympl",
        "openpyxl"
    ],
)