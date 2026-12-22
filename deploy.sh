#!/bin/sh
set -eu
mkdir -p public
sed -e 's|max="256"|max="64"|g;s|setInterval(stats,1500)|setInterval(stats,15000)|;s|1024-token limit|192-token limit|;s|C++20 on CPU|C++20 on CPU · 192 tokens total|' index.html > public/index.html
python3 --version
python3 -m pip install -q --target /tmp/forge-build pybind11 numpy safetensors
export PYTHONPATH="/tmp/forge-build:${PYTHONPATH:-}"
g++ -DFORGE_DEMO -O3 -std=c++20 -march=x86-64-v3 -fopenmp-simd -fPIC -shared -fvisibility=hidden $(python3 -m pybind11 --includes) engine.cpp -o forge.so
sh fetch.sh
python3 pack.py
