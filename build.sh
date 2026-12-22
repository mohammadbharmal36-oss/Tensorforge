#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -O3 -std=c++20 -march=native -fopenmp -fPIC -shared -fvisibility=hidden $(python -m pybind11 --includes) engine.cpp -o "forge$(python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')"
