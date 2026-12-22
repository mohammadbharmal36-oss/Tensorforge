import os

os.environ["PRECISION"] = "int8"
os.environ["THREADS"] = "1"
os.environ["FORGE_DEMO"] = "1"
from server import app
