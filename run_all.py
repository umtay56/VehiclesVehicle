"""Runs the six notebooks in order, in place. Usage: python run_all.py"""
import subprocess
import sys

NOTEBOOKS = ["BuseNurDemir_23040102052_Vehicles_FEE308_1.ipynb",
             "UmutAy_23040102048_Vehicles_FEE308_2.ipynb",
             "BuseNurDemir_23040102052_Vehicles_FEE308_3.ipynb",
             "UmutAy_23040102048_Vehicles_FEE308_4.ipynb",
             "BuseNurDemir_23040102052_Vehicles_FEE308_5.ipynb",
             "UmutAy_23040102048_Vehicles_FEE308_6.ipynb"]
for nb in NOTEBOOKS:
    print("running", nb, flush=True)
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                    "--inplace", nb], check=True)
