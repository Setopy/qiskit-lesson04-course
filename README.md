# Lesson 04: Entanglement in action

A slow, step-by-step study course in six sittings, following Lesson 4 "Entanglement in action" of John Watrous, *Basics of Quantum Information* (IBM Quantum Learning).

**Open the course:** https://setopy.github.io/qiskit-lesson04-course/

Earlier lessons: [Lesson 01](https://setopy.github.io/qiskit-lesson01-course/), [Lesson 02](https://setopy.github.io/qiskit-lesson02-course/), [Lesson 03](https://setopy.github.io/qiskit-lesson03-course/).

## How it works

Each sitting is one web page. It opens on step 1 only. Every step teaches one idea (intuition, diagram, definition, derivation, verification, meaning, digest) and ends with a checkpoint question. Answer it, and the next step unlocks. Answers stay folded until you open them.

Each step also has a **Code for step k** box with the Python/Qiskit code for that step and its printed output. Open it after you have answered the checkpoint.

| Sitting | Topic |
|---|---|
| 1 | Alice, Bob and the e-bit: Who can do what, the shared e-bit, entanglement as a resource, why an e-bit alone sends no message. |
| 2 | Teleportation: the protocol and its analysis: The circuit, the state after each gate, Alice's four outcomes and Bob's corrections. |
| 3 | Teleportation in Qiskit: Classically controlled gates, a random-unitary test, uniform outcomes, what teleportation means. |
| 4 | Superdense coding: Two classical bits in one qubit with an e-bit: Bell states, Bob's decoding, the Qiskit test. |
| 5 | The CHSH game and classical strategies: Nonlocal games, the winning rule, why no classical strategy beats 3/4. |
| 6 | The quantum strategy for CHSH: Rotated measurements on an e-bit win with probability cos²(π/8) ≈ 0.854; the geometric picture, Bell tests, a recap. |

## Running the code

`qiskit_lesson04_colab.py` holds the code for all six sittings. Paste it into one Google Colab or Jupyter cell and run it; the first line installs Qiskit and qiskit-aer.

- Each sitting's check questions are variables such as `my_3a = None`. Replace `None` with your answer and run again.
- Each answer key is behind a switch such as `SHOW_ANSWERS_3 = False`. Set it to `True` after you have tried.

`code_sections/` holds the separate pieces the script was assembled from (`setup.py` plus one file per sitting; each sitting runs on its own after `setup.py`).

## Conventions

|x y⟩ = |x⟩ ⊗ |y⟩, and in Qiskit the right-hand factor is qubit 0. The e-bit is |φ+⟩ = (|00⟩ + |11⟩)/√2. Applying U then V is the matrix VU.

## Source

Personal study notes written in our own words, based on J. Watrous, *Basics of Quantum Information*, Lesson 4 "Entanglement in action", IBM Quantum Learning. See the original course for the authoritative text.
