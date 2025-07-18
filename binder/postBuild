#!/bin/bash
# binder/postBuild
set -e  # exit on error

# install package from repo's root folder
echo "Installing poleval in editable mode..."
pip install -e .
# remove package build artifacts
rm -r build/ hello_binder.egg-info
