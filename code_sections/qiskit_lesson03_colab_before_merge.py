# Lesson 3: all lecture code in one Colab cell.
# Paste everything into ONE Colab cell and run it.

%pip install -q qiskit sympy

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from IPython.display import display

def show(title):
    print("\n" + "=" * 60 + "\n" + title + "\n" + "=" * 60)

# ------------------------------------------------------------
show("1.3 Gate order: the last gate is the leftmost matrix")
qc = QuantumCircuit(1)
qc.h(0)
qc.s(0)
qc.h(0)
qc.t(0)
print(qc.draw())

H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]])
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]])

U = Operator(qc).data
print("U = T·H·S·H ?", np.allclose(U, T @ H @ S @ H))   # True
print("U = H·S·H·T ?", np.allclose(U, H @ S @ H @ T))   # False

# ------------------------------------------------------------
show("1.4 Two wires: top wire Y is the RIGHT symbol in |x y>")
# In Qiskit: Y = qubit 0 (top), X = qubit 1
qc = QuantumCircuit(2)
qc.h(0)          # H on Y
print(qc.draw())

I = np.eye(2)
print("H on Y is I⊗H ?", np.allclose(Operator(qc).data, np.kron(I, H)))   # True
display(Statevector(qc).draw('latex'))   # (|00> + |01>)/√2 : the RIGHT symbol changes

# ------------------------------------------------------------
show("1.5 Bell circuit: H on Y, then CNOT (control Y, target X)")
bell = QuantumCircuit(2)
bell.h(0)
bell.cx(0, 1)    # control = qubit 0 (Y), target = qubit 1 (X)
print(bell.draw())

for inp in ['00', '01', '10', '11']:      # inp = 'xy'
    print("input |" + inp + ">  ->")
    display(Statevector.from_label(inp).evolve(bell).draw('latex'))
# expect: Φ+, Φ-, Ψ+, −Ψ-

# ------------------------------------------------------------
show("1.6 The minus sign on −Ψ- is observable")
# Input (|10> + |11>)/√2. Output should be |10>.
# (If the sign were +, the output would be |01> instead.)
qc = QuantumCircuit(2)
qc.x(1)          # X = 1
qc.h(0)          # Y = (|0> + |1>)/√2
qc = qc.compose(bell)
display(Statevector(qc).draw('latex'))    # |10>

# ------------------------------------------------------------
show("1.7 Measuring the Bell state: A and B always agree")
counts = Statevector(bell).sample_counts(1000)
for outcome, n in counts.items():
    print(outcome, n)        # only '00' and '11', about 500 each

print("\nToffoli: both controls = 1, so qubit 2 flips")
qc = QuantumCircuit(3)
qc.x([0, 1])
qc.ccx(0, 1, 2)
display(Statevector(qc).draw('latex'))    # |111>

print("Fredkin: control = 1, so qubits 1 and 2 swap")
qc = QuantumCircuit(3)
qc.x([0, 1])     # control (qubit 0) = 1, qubit 1 = 1
qc.cswap(0, 1, 2)
display(Statevector(qc).draw('latex'))    # |101> : the 1 moved from qubit 1 to qubit 2

# ------------------------------------------------------------
show("2. Inner products <ψ|φ>   (a.inner(b) computes <a|b>)")
zero = Statevector.from_label('0')
plus = Statevector.from_label('+')
print("<0|+> =", zero.inner(plus))        # 1/√2 ≈ 0.7071

print("\nWhy the bra needs the complex conjugate:")
psi = np.array([1, 1j]) / np.sqrt(2)
print("with conjugate   :", np.vdot(psi, psi))   # 1  (correct length²)
print("without conjugate:", psi @ psi)           # 0  (nonsense)

print("\nDocument example: φ at 60°, <−|φ> = cos 105°")
minus_vec = np.array([1, -1]) / np.sqrt(2)
phi = np.array([np.cos(np.radians(60)), np.sin(np.radians(60))])
print("<−|φ>    =", np.vdot(minus_vec, phi))      # -0.2588
print("cos 105° =", np.cos(np.radians(105)))      # -0.2588

# ============================================================
# PART 2: the five properties of the inner product
# ============================================================
show("Property 1: <ψ|ψ> = sum of |amplitude|²  (always real, ≥ 0)")
psi = Statevector(np.array([1, 1j]) / np.sqrt(2))
print("<ψ|ψ> =", psi.inner(psi))                 # 1

show("Property 2: swapping the order conjugates the number")
one = Statevector.from_label('1')
phi = Statevector(np.array([1, 1j]) / np.sqrt(2))
print("<1|φ> =", one.inner(phi))                 # +0.7071j
print("<φ|1> =", phi.inner(one))                 # -0.7071j  (mirror image)

show("Property 3: linear in the RIGHT slot (no conjugates)")
a, b = 0.6, 0.8j
state = Statevector([a, b])                      # a|0> + b|1>
print("<0|(a|0> + b|1>) =", zero.inner(state), "   a =", a)

show("Property 4: ket -> bra conjugates the coefficient")
chi = Statevector([1j, 0])                       # |χ> = i|0>
print("<χ|0> =", chi.inner(zero), "  (−i, not i)")

show("Property 5: Cauchy–Schwarz, |<ψ|φ>| ≤ 1 for unit vectors")
phi60 = Statevector([np.cos(np.radians(60)), np.sin(np.radians(60))])
c = zero.inner(phi60)                            # shadow
r = phi60.data - c * zero.data                   # perpendicular leftover
print("shadow |c|          =", abs(c))                       # 0.5
print("leftover length     =", np.linalg.norm(r))            # 0.866
print("|c|² + |r|²         =", abs(c)**2 + np.linalg.norm(r)**2)   # 1 (Pythagoras)

# ============================================================
# CHECK QUESTIONS: work them out by hand, type your answers,
# then run. Leave a line as None to skip it.
#   Let |χ> = (|0> − i|1>)/√2
#   (a) <χ|+> = ?   and   <+|χ> = ?   Which property links them?
#   (b) Is |<χ|+>| ≤ 1 ?  (Cauchy–Schwarz)
#   (c) <+|−> = ?
# Complex numbers in Python: write i as 1j, e.g. 0.5 + 0.5j
# ============================================================
my_a1 = None      # <χ|+>
my_a2 = None      # <+|χ>
my_b  = None      # |<χ|+>|  (a real number)
my_c  = None      # <+|−>

show("Checking your answers")
chi   = Statevector(np.array([1, -1j]) / np.sqrt(2))
minus = Statevector.from_label('-')
key = {"(a) <χ|+>": (my_a1, chi.inner(plus)),
       "(a) <+|χ>": (my_a2, plus.inner(chi)),
       "(b) |<χ|+>|": (my_b, abs(chi.inner(plus))),
       "(c) <+|−>": (my_c, plus.inner(minus))}
for name, (mine, right) in key.items():
    if mine is None:
        print(name, ": not answered")
    else:
        print(name, ":", "correct" if np.isclose(mine, right, atol=1e-3) else "not yet, try again")

# ============================================================
# ANSWER KEY: set to True only after you have tried
# ============================================================
SHOW_ANSWERS = False

if SHOW_ANSWERS:
    show("Answer key")
    print("(a) <χ|+> =", np.round(chi.inner(plus), 4), " = (1 + i)/2")
    print("    working: bra of χ conjugates its amplitudes: (1/√2, −i/√2) -> (1/√2, +i/√2)")
    print("             (1/√2)(1/√2) + (i/√2)(1/√2) = 1/2 + i/2")
    print("    <+|χ> =", np.round(plus.inner(chi), 4), " = (1 − i)/2")
    print("    Property 2: swapping the order gives the complex conjugate.")
    print("(b) |<χ|+>| =", np.round(abs(chi.inner(plus)), 4), " = 1/√2 ≈ 0.707 ≤ 1 ✓")
    print("    Not equal to 1, so χ and |+> are not multiples of each other.")
    print("(c) <+|−> =", np.round(plus.inner(minus).real, 4), " → |+> and |−> are at 90°")
    print("    working: (1/√2)(1/√2) + (1/√2)(−1/√2) = 1/2 − 1/2 = 0")

# ============================================================
# SITTING 3a: orthonormal bases and unitary matrices
# ============================================================
def gram(*vectors):
    # table of all inner products <v_j|v_k>  (= V†V)
    V = np.column_stack(vectors)
    return np.round(V.conj().T @ V, 3)

ket0, ket1 = np.array([1, 0]), np.array([0, 1])
ketp, ketm = np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)

show("Concept 1: orthonormal means the inner-product table is the identity")
print("{|0>, |1>}  :\n", gram(ket0, ket1))          # identity -> orthonormal
print("{|+>, |->}  :\n", gram(ketp, ketm))          # identity -> orthonormal
print("{|0>, |+>}  :\n", gram(ket0, ketp))          # 0.707 off-diagonal -> NOT orthogonal
print("{|0>, 2|1>} :\n", gram(ket0, 2 * ket1))      # orthogonal, but length² 4 -> NOT orthonormal

show("Concept 2: Gram–Schmidt extends {|+>} with |0>")
v = ket0
w = v - np.vdot(ketp, v) * ketp                     # remove the shadow on |+>
new = w / np.linalg.norm(w)                         # normalise
print("w   =", np.round(w, 4), "  (= ½(|0> − |1>))")
print("new =", np.round(new, 4), "  equals |-> ?", np.allclose(new, ketm))

show("Concept 3: U†U = I  <=>  columns orthonormal  <=>  rows orthonormal")
print("H: U†U =\n", np.round(H.conj().T @ H, 3))
UB = Operator(bell).data                            # the Bell circuit from 1.5
print("Bell U: U†U = I ?", np.allclose(UB.conj().T @ UB, np.eye(4)))
print("Bell U columns (= Bell states) orthonormal ?", np.allclose(gram(*UB.T), np.eye(4)))
print("Bell U rows orthonormal ?", np.allclose(gram(*UB), np.eye(4)))

# ============================================================
# SITTING 3a CHECK QUESTIONS
#   (a) Is { (|0> + i|1>)/√2 , (|0> − i|1>)/√2 } orthonormal?   True / False
#   (b) The first column of a 2x2 unitary is (|0> + i|1>)/√2.
#       Give a second column, as a list [amp0, amp1].  (i = 1j, √2 = np.sqrt(2))
#   (c) Is M = [[1, 1], [0, 1]] unitary?   True / False
# ============================================================
my_3a = None
my_3b = None
my_3c = None

show("Checking your sitting 3a answers")
u1 = np.array([1, 1j]) / np.sqrt(2)
u2 = np.array([1, -1j]) / np.sqrt(2)
M = np.array([[1, 1], [0, 1]])
ans_3a = np.allclose(gram(u1, u2), np.eye(2))
ans_3c = np.allclose(M.conj().T @ M, np.eye(2))
print("(a):", "not answered" if my_3a is None else ("correct" if my_3a == ans_3a else "not yet, try again"))
if my_3b is None:
    print("(b): not answered")
else:
    ok_b = np.allclose(gram(u1, np.array(my_3b, dtype=complex)), np.eye(2), atol=1e-3)
    print("(b):", "correct (any column orthonormal to the first works)" if ok_b else "not yet, try again")
print("(c):", "not answered" if my_3c is None else ("correct" if my_3c == ans_3c else "not yet, try again"))

SHOW_ANSWERS_3 = False

if SHOW_ANSWERS_3:
    show("Sitting 3a answer key")
    print("(a) True.  Lengths: ½(1 + 1) = 1 each.")
    print("    Overlap: ½(1·1 + (i)*·(−i)) = ½(1 + (−i)(−i)) = ½(1 − 1) = 0")
    print("    table:\n", gram(u1, u2))
    print("(b) [1/√2, −i/√2], i.e. (|0> − i|1>)/√2.")
    print("    Any phase times it also works, e.g. [−1/√2, i/√2] or [i/√2, 1/√2].")
    print("    Reason: the columns must be orthonormal, and in 2D the perpendicular")
    print("    direction is fixed up to a phase.")
    print("(c) False.  Columns (1,0) and (1,1): second has length² 2, and <col1|col2> = 1 ≠ 0.")
    print("    M†M =\n", M.conj().T @ M)

# ============================================================
# SITTING 3b: projections
# ============================================================
def proj(v):
    # the outer product |v><v|
    return np.outer(v, v.conj())

def is_projection(P):
    hermitian = np.allclose(P, P.conj().T)
    idempotent = np.allclose(P @ P, P)
    return hermitian, idempotent

show("Concept 1: outer products are matrices")
print("|0><0| =\n", proj(ket0))
print("|+><+| =\n", np.round(proj(ketp), 3))
print("(|+><+|)|0>  =", np.round(proj(ketp) @ ket0, 4))
print("<+|0> * |+>  =", np.round(np.vdot(ketp, ket0) * ketp, 4), "  (same: shadow × direction)")

show("Concept 2: keep, delete, and applying twice changes nothing")
P = proj(ketp)
kept = P @ ket0
deleted = (np.eye(2) - P) @ ket0
print("keep   Π|0>      =", np.round(kept, 4), "   (= (|0>+|1>)/2)")
print("delete (I−Π)|0>  =", np.round(deleted, 4), "  (= (|0>−|1>)/2)")
print("kept ⟂ deleted ?", np.isclose(np.vdot(kept, deleted), 0))
print("Π(Π|0>) = Π|0> ?", np.allclose(P @ kept, kept))
print("|+><+| (Hermitian, idempotent):", is_projection(P))

show("Concept 3: unit length is needed for idempotence")
v = 2 * ket0
print("v = 2|0>:  vv† (Hermitian, idempotent):", is_projection(proj(v)))   # (True, False)

show("Concept 4: sums over orthonormal sets")
print("|0><0| + |1><1| = I ?", np.allclose(proj(ket0) + proj(ket1), np.eye(2)))
print("|+><+| + |-><-| = I ?", np.allclose(proj(ketp) + proj(ketm), np.eye(2)))
print("|0><0| + |+><+| (non-orthogonal):", is_projection(proj(ket0) + proj(ketp)))
psi_minus = np.array([0, 1, -1, 0]) / np.sqrt(2)      # Ψ- = (|01> − |10>)/√2
P1 = proj(psi_minus)
P0 = proj(UB[:, 0]) + proj(UB[:, 1]) + proj(UB[:, 2])  # Φ+, Φ-, Ψ+ (Bell U columns)
print("Π1 = |Ψ-><Ψ-|:", is_projection(P1), "   Π0 (three Bell states):", is_projection(P0))
print("Π0 + Π1 = I ?", np.allclose(P0 + P1, np.eye(4)))

# ============================================================
# SITTING 3b CHECK QUESTIONS
#   (a) Write |1><1| as a 2x2 list, e.g. [[a, b], [c, d]]
#   (b) Write |-><-| as a 2x2 list (decimals are fine)
#   (c) Is |0><0| + |+><+| a projection?   True / False
# ============================================================
my_3b_a = None
my_3b_b = None
my_3b_c = None

show("Checking your sitting 3b answers")
def check_matrix(name, mine, right):
    if mine is None:
        print(name, ": not answered")
    else:
        print(name, ":", "correct" if np.allclose(np.array(mine, dtype=complex), right, atol=1e-3) else "not yet, try again")
check_matrix("(a)", my_3b_a, proj(ket1))
check_matrix("(b)", my_3b_b, proj(ketm))
ans_3b_c = all(is_projection(proj(ket0) + proj(ketp)))
print("(c) :", "not answered" if my_3b_c is None else ("correct" if my_3b_c == ans_3b_c else "not yet, try again"))

SHOW_ANSWERS_3b = False

if SHOW_ANSWERS_3b:
    show("Sitting 3b answer key")
    print("(a) |1><1| = (0,1)ᵀ × (0,1) =\n", proj(ket1))
    print("(b) |-><-| = ½[[1, −1], [−1, 1]] =\n", np.round(proj(ketm), 3))
    print("    entry (j,k) = ψ_j ψ_k*: off-diagonal (1/√2)(−1/√2) = −½")
    print("(c) False. It is Hermitian, but squaring it gives cross terms with <0|+> = 1/√2 ≠ 0:")
    Q = proj(ket0) + proj(ketp)
    print("    Q =\n", np.round(Q, 3), "\n    Q² =\n", np.round(Q @ Q, 3), "  (Q² ≠ Q)")
