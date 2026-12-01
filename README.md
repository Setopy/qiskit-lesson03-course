# Lesson 03: quantum circuits, inner products, and what quantum mechanics forbids

A slow, step-by-step study course in eight sittings, following Lesson 03 of John Watrous, *Understanding Quantum Information and Computation* (IBM Quantum Learning).

**Open the course:** https://setopy.github.io/qiskit-lesson03-course/

## How it works

Each sitting is one web page. It opens on step 1 only. Every step teaches one idea (intuition, diagram, definition, derivation, verification, meaning, digest) and ends with a checkpoint question. Answer it, and the next step unlocks. Answers stay folded until you open them.

Each step also has a **Code for step k** box with the Python/Qiskit code for that step and its printed output. Open it after you have answered the checkpoint.

| Sitting | Topic |
|---|---|
| 1 | Quantum circuits: gate order vs matrix order, tensor ordering, CNOT, the Bell circuit, measurement, gate gallery |
| 2 | Inner products and their five properties |
| 3a | Orthonormal bases and unitary matrices |
| 3b | Projections |
| 4 | Projective measurements |
| 5 | Global vs relative phase |
| 6 | The no-cloning theorem |
| 7 | Perfect state discrimination, and a recap of the lesson |

## Running the code

`qiskit_lesson03_colab.py` holds the code for all eight sittings in order. Paste it into one Google Colab or Jupyter cell and run it; the first line installs Qiskit.

- Each sitting's check questions are variables such as `my_4a = None`. Replace `None` with your answer (write i as `1j`) and run again.
- Each answer key is behind a switch such as `SHOW_ANSWERS_4 = False`. Set it to `True` after you have tried.

`code_sections/` holds the separate pieces the script was assembled from.

## Conventions

In a two-wire circuit the top wire Y is Qiskit qubit 0 and the right-hand symbol of |x y⟩; the bottom wire X is qubit 1. The basis index of |x y⟩ is 2x + y.

## Source

These are personal study notes based on J. Watrous, *Understanding Quantum Information and Computation*, Lesson 03, IBM Quantum Learning. The lesson content belongs to its authors; see the original course for the authoritative text.
