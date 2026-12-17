# Lesson 04: all lecture code in one cell (Colab or Jupyter).
# Paste everything into ONE cell and run it.

%pip install -q qiskit qiskit-aer sympy

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Operator, Statevector
from qiskit_aer import AerSimulator
from IPython.display import display

def show(title):
    print("\n" + "=" * 60 + "\n" + title + "\n" + "=" * 60)
