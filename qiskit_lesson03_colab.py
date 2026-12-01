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


# ============================================================
# SITTING 4: projective measurements
# (append below sitting 3b; uses proj, ket0, ket1, ketp, ketm, UB, psi_minus)
# ============================================================
def probs4(projs, psi):
    # p(k) = <ψ|Π_k|ψ> for each projection Π_k in the list
    return np.array([np.vdot(psi, Pk @ psi).real for Pk in projs])

def post4(Pk, psi):
    # state after outcome k:  Π_k|ψ> / ||Π_k|ψ>||
    v = Pk @ psi
    return v / np.linalg.norm(v)

show("Step 1: A projective measurement and its probabilities\n        p(k) = ||Π_k|ψ>||² = <ψ|Π_k|ψ>, and the p(k) add to 1")
psi30 = np.array([np.sqrt(3) / 2, 1 / 2])           # |ψ> at 30° = (√3/2)|0> + (1/2)|1>
Pp, Pm = proj(ketp), proj(ketm)                     # Π+ = |+><+|,  Π- = |-><-|
print("Π+ + Π- = I ?", np.allclose(Pp + Pm, np.eye(2)))
print("||Π+|ψ>|| =", round(np.linalg.norm(Pp @ psi30), 4), "  (= cos 15°)")
print("||Π-|ψ>|| =", round(np.linalg.norm(Pm @ psi30), 4), "  (= sin 15°)")
print("p(+): squared length =", round(np.linalg.norm(Pp @ psi30)**2, 4),
      "   <ψ|Π+|ψ> =", round(np.vdot(psi30, Pp @ psi30).real, 4))     # 0.933 both ways
print("p(-): squared length =", round(np.linalg.norm(Pm @ psi30)**2, 4),
      "   <ψ|Π-|ψ> =", round(np.vdot(psi30, Pm @ psi30).real, 4))     # 0.067 both ways
print("p(+) + p(-) =", round(probs4([Pp, Pm], psi30).sum(), 4))       # 1

show("Step 2: The state after the outcome\n        Π_k|ψ> / ||Π_k|ψ>||; a repeat gives the same outcome")
print("Π+|ψ>          =", np.round(Pp @ psi30, 4), "  (= 0.9659 |+>, length 0.9659)")
print("after outcome + =", np.round(post4(Pp, psi30), 4), "  equals |+> ?", np.allclose(post4(Pp, psi30), ketp))
# step 2 checkpoint (predict first): the state after outcome -, and p(-) on a repeat
print("after outcome - =", np.round(post4(Pm, psi30), 4), "  equals |-> ?", np.allclose(post4(Pm, psi30), ketm))
print("repeat on it: p(+), p(-) =", np.round(probs4([Pp, Pm], post4(Pm, psi30)), 4))   # 0, 1

show("Step 3: The standard-basis measurement as a special case\n        p(a) = |α_a|², state = phase × |a>")
psi3 = np.array([1 / 2, 1j * np.sqrt(3) / 2])       # (1/2)|0> + (i√3/2)|1>
print("p(0), p(1)      =", np.round(probs4([proj(ket0), proj(ket1)], psi3), 4))   # 0.25, 0.75
print("after outcome 1 =", np.round(post4(proj(ket1), psi3), 4), "  (= i|1>: |1> times the phase i)")
print("Qiskit agrees   :", np.round(Statevector(psi3).probabilities(), 4))

show("Step 4: Measuring X alone (a partial measurement)\n        Π_a = |a><a| ⊗ I")
psi4 = np.array([1, 1, 1, 0]) / np.sqrt(3)          # (|00> + |01> + |10>)/√3, index 2x+y
PX0, PX1 = np.kron(proj(ket0), I), np.kron(proj(ket1), I)   # X is the LEFT slot
print("Π_0 + Π_1 = I ?", np.allclose(PX0 + PX1, np.eye(4)))
print("p(X=0), p(X=1) =", np.round(probs4([PX0, PX1], psi4), 4))   # 2/3, 1/3
print("after X=0 =", np.round(post4(PX0, psi4), 4), "  (= |0>|+>)")
print("after X=1 =", np.round(post4(PX1, psi4), 4), "  (= |10>)")
print("Qiskit, X = qubit 1:", np.round(Statevector(psi4).probabilities([1]), 4))
# step 4 checkpoint (predict first): Φ+ measured on X
print("Bell Φ+: p(X=0), p(X=1) =", np.round(probs4([PX0, PX1], UB[:, 0]), 4))
print("Φ+ after X=0 =", np.round(post4(PX0, UB[:, 0]), 4), "  (= |00>)")

show("Step 5: SWAP splits the Bell basis\n        Π0 = (I + SWAP)/2 (+1),  Π1 = (I − SWAP)/2 (−1)")
SWAP = np.array([[1, 0, 0, 0],
                 [0, 0, 1, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1]])                     # |x y> -> |y x>
I4 = np.eye(4)
bell4 = {"Φ+": UB[:, 0], "Φ-": UB[:, 1], "Ψ+": UB[:, 2], "Ψ-": psi_minus}
for name, vec in bell4.items():
    sign = "+" if np.allclose(SWAP @ vec, vec) else "−"
    print("SWAP|" + name + "> = " + sign + "|" + name + ">")
# step 5 checkpoint (predict first): |χ> = |0>|+> − |+>|0>, SWAP|χ> = λ|χ>
chi = np.kron(ket0, ketp) - np.kron(ketp, ket0)
print("|χ> =", np.round(chi, 4), "  λ =", round(np.vdot(chi, SWAP @ chi).real / np.vdot(chi, chi).real, 4),
      "  p(Π1) =", round(np.vdot(chi, P1 @ chi).real, 4))     # λ = -1, outcome 1 with certainty
print("(I + SWAP)/2 = Π0 ?", np.allclose((I4 + SWAP) / 2, P0))
print("(I − SWAP)/2 = Π1 ?", np.allclose((I4 - SWAP) / 2, P1))
print("Π0 =\n", np.round(P0.real, 3))

show("Step 6: The Fredkin circuit carries out {Π0, Π1}\n        Y = q0, X = q1, ancilla = q2")
fred = QuantumCircuit(3)
fred.h(2)                 # ancilla: |0> -> |+>
fred.cswap(2, 0, 1)       # if ancilla = 1, swap Y and X
fred.h(2)                 # ancilla: recombine
print(fred.draw())
UF = Operator(fred).data  # ancilla = q2 is the LEFT slot: index 4a + 2x + y
print("block ancilla 0 -> 0 = (I+SWAP)/2 ?", np.allclose(UF[0:4, 0:4], P0))
print("block ancilla 0 -> 1 = (I−SWAP)/2 ?", np.allclose(UF[4:8, 0:4], P1))

def fredkin_out(psi2):
    # ancilla |0> on q2 (left slot) ⊗ two-qubit data |ψ> on q0, q1
    start = Statevector.from_label('0').tensor(Statevector(psi2))
    return start.evolve(fred)

ket01 = np.array([0, 1, 0, 0])
ket00 = np.array([1, 0, 0, 0])
for name, psi2 in [("|01>", ket01), ("|00>", ket00), ("Φ+  ", UB[:, 0]), ("Ψ-  ", psi_minus)]:
    p = fredkin_out(psi2).probabilities([2])
    print(name, " ancilla p(0), p(1) =", np.round(p, 4),
          "   <ψ|Π0|ψ> =", round(np.vdot(psi2, P0 @ psi2).real, 4))

print("\n|01>: full 3-qubit state after the circuit")
out = fredkin_out(ket01)
display(out.draw('latex'))
v = out.data
print("ancilla 0: data =", np.round(v[0:4] / np.linalg.norm(v[0:4]), 4), " = Ψ+ ?", np.allclose(v[0:4] / np.linalg.norm(v[0:4]), UB[:, 2]))
print("ancilla 1: data =", np.round(v[4:8] / np.linalg.norm(v[4:8]), 4), " = Ψ- ?", np.allclose(v[4:8] / np.linalg.norm(v[4:8]), psi_minus))
for name, psi2 in [("|01>", ket01), ("Ψ- ", psi_minus)]:
    counts = fredkin_out(psi2).sample_counts(1000, qargs=[2])   # measure the ancilla only
    print("1000 shots on " + name + ", ancilla:", {str(k): int(n) for k, n in sorted(counts.items())})
# expect: |01> about 500 / 500,  Ψ- always '1'

# ============================================================
# SITTING 4 CHECK QUESTIONS
#   (a) |ψ> = (|00> + |10> + |11>)/√3. Measure X alone (Π_a = |a><a| ⊗ I).
#       p(X=1) = ?   and the state after outcome 1 as a list of 4 amplitudes
#       [amp00, amp01, amp10, amp11]   (√2 = np.sqrt(2))
#   (b) Fredkin circuit, input |ψ> = (√3/2)|01> − (1/2)|10>.
#       p(ancilla = 0) = ?   (hint: <ψ|(I + SWAP)/2|ψ>)
#   (c) Is { |00><00| + |11><11| ,  |01><01| } a projective measurement?  True / False
# ============================================================
my_4a_p = None
my_4a_state = None
my_4b = None
my_4c = None

show("Checking your sitting 4 answers")
psi_4a = np.array([1, 0, 1, 1]) / np.sqrt(3)
psi_4b = np.array([0, np.sqrt(3) / 2, -1 / 2, 0])
ans_4a_p = probs4([PX1], psi_4a)[0]
ans_4a_state = post4(PX1, psi_4a)
ans_4b = np.vdot(psi_4b, (I4 + SWAP) / 2 @ psi_4b).real
Q4 = [proj(np.array([1, 0, 0, 0])) + proj(np.array([0, 0, 0, 1])), proj(np.array([0, 1, 0, 0]))]
ans_4c = all(all(is_projection(Pk)) for Pk in Q4) and np.allclose(sum(Q4), I4)
print("(a) p     :", "not answered" if my_4a_p is None else ("correct" if np.isclose(my_4a_p, ans_4a_p, atol=1e-3) else "not yet, try again"))
if my_4a_state is None:
    print("(a) state : not answered")
else:
    m = np.array(my_4a_state, dtype=complex)
    ok_s = np.isclose(np.linalg.norm(m), 1, atol=1e-3) and np.isclose(abs(np.vdot(ans_4a_state, m)), 1, atol=1e-3)
    print("(a) state :", "correct (a global phase is fine)" if ok_s else "not yet, try again")
print("(b)       :", "not answered" if my_4b is None else ("correct" if np.isclose(my_4b, ans_4b, atol=1e-3) else "not yet, try again"))
print("(c)       :", "not answered" if my_4c is None else ("correct" if my_4c == ans_4c else "not yet, try again"))

SHOW_ANSWERS_4 = False

if SHOW_ANSWERS_4:
    show("Sitting 4 answer key")
    print("(a) Π_1|ψ> = (|1><1| ⊗ I)(|00> + |10> + |11>)/√3 = (|10> + |11>)/√3")
    print("    p(X=1) = ||Π_1|ψ>||² = 1/3 + 1/3 =", round(ans_4a_p, 4), " = 2/3")
    print("    state  = (|10> + |11>)/√3 divided by √(2/3) = (|10> + |11>)/√2 = |1>|+>")
    print("          =", np.round(ans_4a_state, 4))
    print("(b) SWAP|ψ> = (√3/2)|10> − (1/2)|01>")
    print("    <ψ|SWAP|ψ> = (√3/2)(−1/2) + (−1/2)(√3/2) = −√3/2 =", round(np.vdot(psi_4b, SWAP @ psi_4b).real, 4))
    print("    p(0) = (1 + <ψ|SWAP|ψ>)/2 = (1 − √3/2)/2 = (2 − √3)/4 =", round(ans_4b, 4))
    print("    check with the circuit:", np.round(fredkin_out(psi_4b).probabilities([2]), 4))
    print("    same as |<Ψ+|ψ>|² =", round(abs(np.vdot(UB[:, 2], psi_4b))**2, 4), "(ψ has no Φ+ or Φ- part, so only Ψ+ counts)")
    print("(c) False. Each piece is a projection, but they do not add to I:")
    print("    sum =\n", np.round(sum(Q4), 3), "\n    the |10> diagonal entry is 0, not 1.")
    print("    On |10> the probabilities would be", probs4(Q4, np.array([0, 0, 1, 0])), "and add to 0, not 1.")


# ============================================================
# SITTING 5: global phase is unobservable; relative phase is not
# ============================================================
def phase_probs(v):
    # standard-basis probabilities |amplitude|², rounded for printing
    return np.round(Statevector(v).probabilities(), 4)

def phase_factor(a, b):
    # returns α if |b> = α|a> with |α| = 1, otherwise None
    a, b = np.asarray(Statevector(a).data), np.asarray(Statevector(b).data)
    alpha = np.vdot(a, b)                        # <a|b>
    return alpha if np.allclose(b, alpha * a) else None

show("Step 1: What a global phase is")
phase_psi = Statevector([np.cos(np.radians(60)), np.sin(np.radians(60))])   # φ at 60° from sitting 2
phase_alpha = np.exp(1j * np.pi / 4)                                        # α = e^{iπ/4}, |α| = 1
phase_phi = phase_alpha * phase_psi                                          # |φ> = α|ψ>
print("|ψ> =", np.round(phase_psi.data, 4))
print("α   =", np.round(phase_alpha, 4), "  |α| =", round(abs(phase_alpha), 4))
print("|φ> =", np.round(phase_phi.data, 4), "  (every amplitude turned by 45°)")
print("standard basis  p(ψ) =", phase_probs(phase_psi), "  p(φ) =", phase_probs(phase_phi))

# ------------------------------------------------------------
show("Step 2: No projective measurement can see a global phase")
for name, v in [("Π+ = |+><+|", ketp), ("Π- = |-><-|", ketm)]:
    P = proj(v)
    p_psi = np.vdot(phase_psi.data, P @ phase_psi.data).real   # <ψ|Π|ψ>
    p_phi = np.vdot(phase_phi.data, P @ phase_phi.data).real   # <φ|Π|φ> = |α|²<ψ|Π|ψ>
    print(name, ":  <ψ|Π|ψ> =", round(p_psi, 4), "  <φ|Π|φ> =", round(p_phi, 4))

# ------------------------------------------------------------
show("Step 3: No circuit can expose it either")
phase_U = H @ T                                        # circuit: T first, then H
Upsi, Uphi = phase_U @ phase_psi.data, phase_U @ phase_phi.data
print("U|φ> = α U|ψ> ?", np.allclose(Uphi, phase_alpha * Upsi))
print("probabilities after U:  ψ ->", phase_probs(Upsi), "  φ ->", phase_probs(Uphi))
print("Statevector.equiv (equal up to global phase):", phase_phi.equiv(phase_psi))

# ------------------------------------------------------------
show("Step 4: Relative phase: |+> versus |->")
print("p(|+>) =", phase_probs(plus), "   p(|->) =", phase_probs(minus))
print("<+|-> =", round(plus.inner(minus).real, 4), "  -> orthogonal, NOT a global phase apart")

print("\n... but H then measure tells them apart every time")
for label, prep in [("|+>", []), ("|->", ["x"])]:
    qc = QuantumCircuit(1)
    if prep:
        qc.x(0)          # |1>
    qc.h(0)              # prepare |+> (from |0>) or |-> (from |1>)
    qc.barrier()
    qc.h(0)              # the distinguishing step
    print("state", label, ": circuit\n", qc.draw())
    print("  probabilities after H:", phase_probs(Statevector(qc)))
    print("  1000 shots:", {str(k): int(n) for k, n in Statevector(qc).sample_counts(1000).items()})

# ------------------------------------------------------------
show("Step 5: The θ family: p(0) = cos²(θ/2) after H")
print("   θ      p(0) before H   p(0) after H   cos²(θ/2)")
for phase_k, phase_name in [(0, "0"), (1/3, "π/3"), (1/2, "π/2"), (2/3, "2π/3"),
                            (1, "π"), (3/2, "3π/2")]:
    th = phase_k * np.pi
    qc = QuantumCircuit(1)
    qc.h(0)              # (|0> + |1>)/√2
    qc.p(th, 0)          # phase gate diag(1, e^{iθ}): (|0> + e^{iθ}|1>)/√2
    before = Statevector(qc).probabilities()[0]
    qc.h(0)
    after = Statevector(qc).probabilities()[0]
    print(f"{phase_name:>6}   {before:10.4f}   {after:12.4f}   {np.cos(th / 2)**2:10.4f}")

# ------------------------------------------------------------
show("Step 6: The test: global phase  <=>  linearly dependent")
for name, a, b in [("|->  vs  −|->", minus, -1 * minus),
                   ("|+>  vs  |->", plus, minus),
                   ("|0>  vs  |+>", zero, plus)]:
    rank = np.linalg.matrix_rank(np.column_stack([a.data, b.data]))
    f = phase_factor(a, b)
    print(f"{name}:  |<a|b>| = {abs(a.inner(b)):.4f}   rank = {rank}   "
          f"equiv = {a.equiv(b)}   α = {None if f is None else np.round(f, 4)}")

# ------------------------------------------------------------
show("Step 7: Looking back: the Bell minus sign and sitting 4's post-measurement state")
out11 = Statevector.from_label('11').evolve(bell)
print("|11> -> ", np.round(out11.data, 4), "  = −Ψ- ;  equiv to Ψ- ?", out11.equiv(Statevector(psi_minus)))
print("probabilities of −Ψ- and Ψ- equal ?", np.allclose(out11.probabilities(), Statevector(psi_minus).probabilities()))

phase_UB_flip = UB.copy()
phase_UB_flip[:, 3] *= -1                      # pretend |11> went to +Ψ- instead
phase_in = (Statevector.from_label('10') + Statevector.from_label('11')) / np.sqrt(2)
print("\ninput (|10> + |11>)/√2")
print("  real Bell U    ->", np.round(UB @ phase_in.data, 4), "  = |10>  (index 2)")
print("  sign flipped   ->", np.round(phase_UB_flip @ phase_in.data, 4), "  = |01>  (index 1)")
print("  the two outputs are orthogonal: <10|01> =", np.vdot(UB @ phase_in.data, phase_UB_flip @ phase_in.data).real)

print("\nSitting 4 link (step 7, second look): outcome 1 on (1/2)|0> + (i√3/2)|1> leaves (α_1/|α_1|)|1>")
phase_s = np.array([0.5, 1j * np.sqrt(3) / 2])
post = proj(ket1) @ phase_s / np.linalg.norm(proj(ket1) @ phase_s)
print("post-measurement state =", np.round(post, 4), "  = i|1> ; equiv to |1> ?", Statevector(post).equiv(one))

# ============================================================
# SITTING 5 CHECK QUESTIONS (work by hand first; i = 1j, √2 = np.sqrt(2))
#   Let |τ> = (|0> + e^{iπ/4}|1>)/√2   (this is T|+>)
#   (a1) Measure |τ> in the standard basis: p(0) = ?
#   (a2) Apply H, then measure: p(0) = ?
#   (b1) |χ1> = (|0> + i|1>)/√2 and |χ2> = (i|0> − |1>)/√2.
#        Find α with |χ2> = α|χ1>.
#   (b2) Do (|0> + i|1>)/√2 and (|0> − i|1>)/√2 differ only by a global phase?  True / False
#   (c)  Feed (|10> − |11>)/√2 into the Bell circuit. Which basis state comes out?
#        Answer as the label string 'xy', e.g. '00'.
# ============================================================
my_5a1 = None
my_5a2 = None
my_5b1 = None
my_5b2 = None
my_5c  = None

show("Checking your sitting 5 answers")
tau = (ket0 + np.exp(1j * np.pi / 4) * ket1) / np.sqrt(2)
chi1, chi2 = np.array([1, 1j]) / np.sqrt(2), np.array([1j, -1]) / np.sqrt(2)
c_in = (Statevector.from_label('10') - Statevector.from_label('11')) / np.sqrt(2)
c_out = c_in.evolve(bell)
ans_5a1 = abs(tau[0])**2
ans_5a2 = abs((H @ tau)[0])**2
ans_5b1 = phase_factor(chi1, chi2)
ans_5b2 = phase_factor(np.array([1, 1j]) / np.sqrt(2), np.array([1, -1j]) / np.sqrt(2)) is not None
ans_5c = [k for k, p in c_out.probabilities_dict().items() if p > 0.99][0]

def phase_check(name, mine, right):
    if mine is None:
        print(name, ": not answered")
    elif isinstance(right, (bool, np.bool_)):
        print(name, ":", "correct" if mine == right else "not yet, try again")
    elif isinstance(right, str):
        print(name, ":", "correct" if str(mine).strip(" |>⟩") == right else "not yet, try again")
    else:
        print(name, ":", "correct" if np.isclose(complex(mine), right, atol=1e-3) else "not yet, try again")
phase_check("(a1)", my_5a1, ans_5a1)
phase_check("(a2)", my_5a2, ans_5a2)
phase_check("(b1)", my_5b1, ans_5b1)
phase_check("(b2)", my_5b2, ans_5b2)
phase_check("(c) ", my_5c, ans_5c)

SHOW_ANSWERS_5 = False

if SHOW_ANSWERS_5:
    show("Sitting 5 answer key")
    print("(a1) p(0) =", round(ans_5a1, 4), " : |1/√2|² = 1/2. The phase e^{iπ/4} sits on |1> and has modulus 1,")
    print("     so it cannot change any |amplitude|² in the standard basis.")
    print("(a2) p(0) =", round(ans_5a2, 4), " = cos²(π/8)")
    print("     H|τ> = ½[(1 + e^{iπ/4})|0> + (1 − e^{iπ/4})|1>]")
    print("     p(0) = |1 + e^{iπ/4}|²/4 = (2 + 2cos(π/4))/4 = (1 + 1/√2)/2 ≈ 0.8536")
    print("(b1) α =", np.round(ans_5b1, 4), " = i")
    print("     i·(|0> + i|1>)/√2 = (i|0> + i²|1>)/√2 = (i|0> − |1>)/√2 ✓   |i| = 1")
    print("(b2)", ans_5b2, ": inner product ½(1·1 + (i)*·(−i)) = ½(1 + (−i)(−i)) = ½(1 − 1) = 0,")
    print("     orthogonal, so not linearly dependent. Only the |1> amplitude changed (i -> −i):")
    print("     a RELATIVE phase. To see it: S† turns them into |+> and |->, then H, then measure.")
    print("(c) '" + ans_5c + "' :  |10> -> Ψ+,  |11> -> −Ψ-, so by linearity")
    print("     (Ψ+ − (−Ψ-))/√2 = (Ψ+ + Ψ-)/√2 = ½[(|01>+|10>) + (|01>−|10>)] = |01>")
    print("     output vector:", np.round(c_out.data, 4) + 0)


# ============================================================
# SITTING 6: linearity forbids cloning (the no-cloning theorem)
# ============================================================
# Copier convention used all through this sitting:
#   original = qubit 0 = Y = top wire    = RIGHT symbol in |x y>
#   blank    = qubit 1 = X = bottom wire = LEFT symbol in |x y>, starts as |0>
# So "original ψ, blank 0" is the label '0ψ', and a perfect copy is 'ψψ'.
# Statevector.from_label('0+') puts |0> on qubit 1 and |+> on qubit 0,
# so the label you type is exactly the |x y> label.
# The Step titles below match the steps on the sitting 6 page one-to-one.

# ------------------------------------------------------------
show("Step 1: What cloning would mean")
# Checkpoint 1: for ψ = |1>, the input is |0 1> and the wanted output is |1 1>.
clone_in1 = Statevector.from_label('01')                               # |x y> = |0 1>
clone_blank_tensor_orig = Statevector.from_label('0').tensor(Statevector.from_label('1'))
print("label '01' = blank |0> (qubit 1, left) ⊗ original |1> (qubit 0, right)?",
      clone_in1.equiv(clone_blank_tensor_orig))                         # True
print("label '10' would put the original in the LEFT slot instead:  same state?",
      clone_in1.equiv(Statevector.from_label('10')))                    # False
print("wanted output for ψ = |1>: |1>|1> =",
      {str(k): float(v) for k, v in Statevector.from_label('11').probabilities_dict().items()})

# ------------------------------------------------------------
clone_cx = QuantumCircuit(2)
clone_cx.cx(0, 1)       # control = original (qubit 0), target = blank (qubit 1)

show("Step 2: CNOT copies |0> and |1>")
print(clone_cx.draw())
print("CNOT as a matrix (order 00, 01, 10, 11): a permutation matrix")
print(Operator(clone_cx).data.real.astype(int))

for clone_prep in ['0', '1']:
    clone_before = Statevector.from_label('0' + clone_prep)    # |0 ψ>
    clone_after = clone_before.evolve(clone_cx)
    clone_want = Statevector.from_label(clone_prep + clone_prep)   # |ψ ψ>
    print("\noriginal |" + clone_prep + ">, blank |0>.  Before the CNOT:")
    display(clone_before.draw('latex'))
    print("After the CNOT:")
    display(clone_after.draw('latex'))
    print("Two copies |" + clone_prep + clone_prep + ">?", clone_after.equiv(clone_want))
# expect: |0> -> |00> (copy), |1> -> |11> (copy)   [checkpoint 2: |11>]

# ------------------------------------------------------------
show("Step 3: Linearity forces what happens to |+>")
clone_out0 = Statevector.from_label('00').evolve(clone_cx)    # = |00>
clone_out1 = Statevector.from_label('01').evolve(clone_cx)    # = |11>
clone_outp = Statevector.from_label('0+').evolve(clone_cx)
clone_sum = (clone_out0.data + clone_out1.data) / np.sqrt(2)  # (U|00> + U|01>)/√2
print("U|0+>             =", np.round(clone_outp.data.real, 4))
print("(U|00> + U|01>)/√2 =", np.round(clone_sum.real, 4), "  (same: U is linear)")
print("\noriginal |+>, blank |0>.  Before the CNOT:")
display(Statevector.from_label('0+').draw('latex'))
print("After the CNOT (this is Φ+):")
display(clone_outp.draw('latex'))
print("Two copies |++>?", clone_outp.equiv(Statevector.from_label('++')))
# checkpoint 3: [0.7071, 0, 0, 0.7071]; |+> -> Φ+ (NOT a copy)

# ------------------------------------------------------------
show("Step 4: Φ+ is not |+>|+>")
print("-- amplitudes on |00>,|01>,|10>,|11> --")
clone_plus = Statevector.from_label('+')
clone_pp = clone_plus.tensor(clone_plus)          # |+> ⊗ |+>
clone_phi = clone_outp                            # Φ+ from the copier
print("|+>|+> =", np.round(clone_pp.data.real, 4))
print("Φ+     =", np.round(clone_phi.data.real, 4))
# |+>|+> is symmetric, so Qiskit's ordering cannot change it; np.kron agrees:
clone_kp = np.array([1, 1]) / np.sqrt(2)
print("np.kron(|+>,|+>) the same?", np.allclose(np.kron(clone_kp, clone_kp), clone_pp.data))
clone_ov = clone_pp.inner(clone_phi)
print("<++|Φ+>   =", np.round(clone_ov.real, 4), "  (= 1/√2; equal states would give 1)")   # checkpoint 4
print("|<++|Φ+>| =", np.round(abs(clone_ov), 4), " < 1, so not equal even up to a global phase")
print("equiv?", clone_phi.equiv(clone_pp))

print("\n-- how a lab would see it: H on both qubits, then measure --")
clone_hh = QuantumCircuit(2)
clone_hh.h([0, 1])
def clone_probs(state):
    # outcome probabilities, rounded, dropping outcomes that never happen
    return {str(k): round(float(v), 4) for k, v in state.probabilities_dict().items() if v > 1e-9}
print("|+>|+> then H⊗H :", clone_probs(clone_pp.evolve(clone_hh)))    # {'00': 1.0}
print("Φ+    then H⊗H :", clone_probs(clone_phi.evolve(clone_hh)))    # {'00': 0.5, '11': 0.5}
# two true copies of |+> always give 00; the copier's output gives 00 or 11, half the time each

# ------------------------------------------------------------
show("Step 5: A second proof: c = c² forces c in {0, 1}")
clone_zero = Statevector.from_label('0')
clone_c = clone_zero.inner(clone_plus)
print("c = <0|+>                    =", np.round(clone_c.real, 4))
# inputs (blank |0> on qubit 1): <0 0|0 +> = <0|0><0|+> = c
clone_in_ov = Statevector.from_label('00').inner(Statevector.from_label('0+'))
print("inputs   <00|0+>             =", np.round(clone_in_ov.real, 4), "  (= c)")
clone_out_ov = clone_out0.inner(clone_outp)
print("CNOT outputs <00|Φ+>         =", np.round(clone_out_ov.real, 4), "  (kept: CNOT is unitary)")
clone_wish_ov = Statevector.from_label('00').inner(clone_pp)
print("would-be clones <00|++>      =", np.round(clone_wish_ov.real, 4), "  (= c² = 0.5)")
print("angles: inputs", np.round(np.degrees(np.arccos(clone_in_ov.real)), 1), "deg,",
      "would-be clones", np.round(np.degrees(np.arccos(clone_wish_ov.real)), 1), "deg")
print("\nA cloner needs c = c².  Try some overlaps:")
for clone_cv in [0, 0.25, 0.5, 1 / np.sqrt(2), 1]:
    print(f"   c = {clone_cv:.4f}   c² = {clone_cv**2:.4f}   equal? {np.isclose(clone_cv, clone_cv**2)}")
# only c = 0 (orthogonal) and c = 1 (the same state) survive   [checkpoint 5: c = 0.5 needs 0.25]

# ------------------------------------------------------------
show("Step 6: Watrous's three nuances")
# Nuances 1 (approximate cloning is bounded) and 2 (an orthonormal basis can be
# cloned: Step 2 above) are on the page. The code checks nuance 3:
print("-- nuance 3: classical no-cloning, copying a fair random bit --")
# The CNOT matrix is a permutation matrix, so it also acts on probability vectors.
# Same ordering as kets: entries for 00, 01, 10, 11  (x = copy, y = original).
clone_CX = Operator(clone_cx).data.real
clone_bit = np.array([0.5, 0.5])                    # original: 0 or 1, half each
clone_pin = np.kron([1, 0], clone_bit)              # blank x = 0  ->  [0.5, 0.5, 0, 0]
clone_pout = clone_CX @ clone_pin
print("before copying  :", clone_pin)
print("after copying   :", clone_pout, "  (only 00 and 11: the copies always agree)")   # checkpoint 6
print("two independent :", np.kron(clone_bit, clone_bit), "  (what 'two copies' would mean)")
print("copy alone      : P(x=0) =", clone_pout[0] + clone_pout[1], "  original alone: P(y=0) =", clone_pout[0] + clone_pout[2])
print("linear? CX(½e00 + ½e01) = ½CX e00 + ½CX e01 :",
      np.allclose(clone_pout, 0.5 * clone_CX[:, 0] + 0.5 * clone_CX[:, 1]))

# ============================================================
# SITTING 6 CHECK QUESTIONS: work them out by hand first.
#   (a) Feed |−> into the CNOT copier (original |−> on qubit 0, blank |0>).
#       Give the output amplitudes as a list in |x y> order [00, 01, 10, 11].
#       (√2 = np.sqrt(2))
#   (b) What is <−−|output>, the overlap of the true clone |−>|−> with your (a)?
#   (c) Let |φ> = cos θ |0> + sin θ |1>, with θ in degrees, 0 ≤ θ ≤ 90.
#       For which θ could ONE unitary clone both |0> and |φ>?  Give a list.
# ============================================================
my_6a = None
my_6b = None
my_6c = None

show("Checking your sitting 6 answers")
clone_ans_a = Statevector.from_label('0-').evolve(clone_cx)
clone_ans_b = Statevector.from_label('--').inner(clone_ans_a)
clone_ans_c = [0, 90]
if my_6a is None:
    print("(a) : not answered")
else:
    print("(a) :", "correct" if np.allclose(np.array(my_6a, dtype=complex), clone_ans_a.data, atol=1e-3) else "not yet, try again")
print("(b) :", "not answered" if my_6b is None else ("correct" if np.isclose(my_6b, clone_ans_b, atol=1e-3) else "not yet, try again"))
if my_6c is None:
    print("(c) : not answered")
else:
    clone_ok_c = len(my_6c) == 2 and np.allclose(sorted(my_6c), clone_ans_c)
    print("(c) :", "correct" if clone_ok_c else "not yet, try again")

SHOW_ANSWERS_6 = False

if SHOW_ANSWERS_6:
    show("Sitting 6 answer key")
    print("(a) Φ- = (|00> − |11>)/√2  ->", np.round(clone_ans_a.data.real, 4))
    print("    working: |0 −> = (|00> − |01>)/√2.  CNOT: |00> -> |00>, |01> -> |11>.")
    print("             By linearity: (|00> − |11>)/√2.")
    print("(b) <−−|Φ-> =", np.round(clone_ans_b.real, 4))
    print("    working: |−−> = ½(|00> − |01> − |10> + |11>).")
    print("             <−−|Φ-> = ½·(1/√2)·[(1)(1) + (1)(−1)] = 0.")
    print("             The copier's output is orthogonal to the clone it was meant to make.")
    print("(c) [0, 90].  c = <0|φ> = cos θ, and a cloner needs c = c², so cos θ = 0 or 1.")
    for clone_th in [0, 30, 60, 90]:
        clone_cth = np.cos(np.radians(clone_th))
        print(f"    θ = {clone_th:2d}°: c = {clone_cth:.4f}, c² = {clone_cth**2:.4f}")
    print("    θ = 0 gives |φ> = |0> (the same state); θ = 90 gives |φ> = |1> (orthogonal),")
    print("    and CNOT clones that pair.")


# ============================================================
# SITTING 7: perfect state discrimination requires orthogonality
# (uses only np, QuantumCircuit, Operator, Statevector, show
#  from the top of this cell; every new name starts with disc_)
# ============================================================
from qiskit.quantum_info import random_unitary

def disc_probs(state):
    # outcome probabilities of a standard-basis measurement, rounded
    return {str(k): round(float(v), 4) for k, v in state.probabilities_dict().items() if v > 1e-9}

def disc_amps(state):
    # real amplitudes in the order 00, 01, 10, 11 (+0.0 removes "-0.")
    return np.round(state.data.real, 4) + 0.0

disc_0 = Statevector.from_label('0')
disc_1 = Statevector.from_label('1')
disc_p = Statevector.from_label('+')
disc_m = Statevector.from_label('-')

show("Step 1: The task, as a circuit")
# input on the BOTTOM wire(s) = LEFT tensor slot; workspace on top = RIGHT slot
# m input qubits + k workspace qubits  ->  U is 2^(m+k) x 2^(m+k)
disc_nin, disc_nws = 1, 1                    # the concrete example of Step 2
print("m =", disc_nin, ", k =", disc_nws, " ->  U is",
      2**(disc_nin + disc_nws), "x", 2**(disc_nin + disc_nws))
print("basis order 00, 01, 10, 11: the measured top qubit (q0) is the RIGHT symbol")
print("perfect means  P(top = 0 | ψ) = 1  and  P(top = 1 | φ) = 1")

show("Step 2: A concrete machine: |+> versus |->")
print("-- one wire: apply H, then measure")
disc_H = QuantumCircuit(1)
disc_H.h(0)
print("input |+>  ->", disc_probs(disc_p.evolve(disc_H)))     # {'0': 1.0}
print("input |->  ->", disc_probs(disc_m.evolve(disc_H)))     # {'1': 1.0}
print("<+|-> =", round(disc_p.inner(disc_m).real, 4) + 0.0)         # 0 : orthogonal
print("-- two wires, as in the source figure: input on the BOTTOM wire")
# qubit 0 (top) = workspace |0>, the one we measure
# qubit 1 (bottom) = input |+> or |->
# state at the start = |input> ⊗ |0>   (bottom wire = LEFT slot)
disc_U = QuantumCircuit(2)
disc_U.h(1)          # turn |+>/|-> into |0>/|1> on the input wire
disc_U.cx(1, 0)      # copy that bit onto the top wire
print(disc_U.draw())
for name, inp in [("|+>", disc_p), ("|->", disc_m)]:          # Step 2 checkpoint: predict |-> first
    s = inp.tensor(disc_0)                                    # |input> ⊗ |0>
    print("input", name, ": start  ", disc_amps(s))
    s = s.evolve(disc_U)
    print("            after U", disc_amps(s))
    print("            P(top qubit = 0, 1) =", np.round(s.probabilities([0]), 4) + 0.0)
# expect: |+> -> |00> (top reads 0),  |-> -> |11> (top reads 1)

show("Step 3: Three small facts the proof needs")
print("Fact (a): certain readout -> product form")
disc_w = disc_p.tensor(disc_0).evolve(disc_U)                 # teal branch at t2
print("   |+> branch after U, amplitudes (00,01,10,11):", disc_amps(disc_w))
print("   w01, w11 (top qubit = 1) =", disc_amps(disc_w)[[1, 3]],
      "->  |γ0> = (w00, w10) =", disc_amps(disc_w)[[0, 2]])
print("Fact (b): a unitary preserves inner products (random U, fixed seed)")
disc_R = random_unitary(4, seed=7)
disc_psi = disc_0.tensor(disc_0)             # |ψ>⊗|0>,  ψ = |0>
disc_phi = disc_p.tensor(disc_0)             # |φ>⊗|0>,  φ = |+>
before = disc_psi.inner(disc_phi)
after = disc_psi.evolve(disc_R).inner(disc_phi.evolve(disc_R))
print("before U :", np.round(before, 4) + 0)     # 0.7071
print("after  U :", np.round(after, 4) + 0)      # 0.7071 again
print("same ?", np.isclose(before, after))
print("but the individual amplitudes changed a lot, e.g. U|ψ0> =",
      np.round(disc_psi.evolve(disc_R).data, 3))
print("Fact (c): inner products of tensor products factorise")
disc_a = disc_p.tensor(disc_p)               # |+>⊗|+>
disc_b = disc_0.tensor(disc_p)               # |0>⊗|+>
print("<++|0+>     =", round(disc_a.inner(disc_b).real, 4))      # Step 3 checkpoint
print("<+|0><+|+>  =", round((disc_p.inner(disc_0) * disc_p.inner(disc_p)).real, 4))
# the proof's last line: equal left factors, but <0|1> = 0 in the right slot
print("<+0|+1>     =", round(disc_p.tensor(disc_0).inner(disc_p.tensor(disc_1)).real, 4) + 0.0)

show("Step 4: Watrous's proof: perfect discrimination forces <ψ|φ> = 0")
# the chain on Step 2's machine: line 1 = <+|->, line 5 = <γ0|γ1><0|1>
disc_out_p = disc_p.tensor(disc_0).evolve(disc_U)
disc_out_m = disc_m.tensor(disc_0).evolve(disc_U)
print("line 1 : <+|->                      =", round(abs(disc_p.inner(disc_m)), 4))
print("line 3 : <U(+ ⊗ 0)|U(- ⊗ 0)>        =", round(abs(disc_out_p.inner(disc_out_m)), 4))
print("Leftover states need NOT be orthogonal:")
disc_V = QuantumCircuit(2)
disc_V.cx(1, 0)
disc_V.cx(0, 1)      # moves the input bit up to the top wire
for name, inp in [("|0>", disc_0), ("|1>", disc_1)]:
    out = inp.tensor(disc_0).evolve(disc_V)
    print("input", name, "-> output amplitudes (00,01,10,11):", disc_amps(out))
# |0> -> |00> = |0>⊗|0> : γ0 = |0>
# |1> -> |01> = |0>⊗|1> : γ1 = |0>   so <γ0|γ1> = 1, yet <0|1> = 0 kills it

show("Step 5: The converse: orthogonal states can always be discriminated")
print("-- Example A: U = [ |+>  |-> ] as columns")
disc_cols = np.column_stack([disc_p.data, disc_m.data])
print("U = H ?", np.allclose(disc_cols, Operator(disc_H).data), "  so U† = H: apply H, then measure")
print("-- Example B: all four Bell states: run the Bell circuit backwards, measure")
disc_bell = QuantumCircuit(2)                # same as `bell` from 1.5
disc_bell.h(0)
disc_bell.cx(0, 1)
disc_inv = disc_bell.inverse()               # cx(0,1) first, then h(0)
print(disc_inv.draw())
r2 = 1 / np.sqrt(2)
disc_bells = {"Φ+": [r2, 0, 0, r2], "Φ-": [r2, 0, 0, -r2],
              "Ψ+": [0, r2, r2, 0], "Ψ-": [0, r2, -r2, 0]}   # (00,01,10,11)
for name, amps in disc_bells.items():        # Step 5 checkpoint: predict Φ- first
    out = Statevector(amps).evolve(disc_inv)
    print(name, "-> amplitudes", disc_amps(out), " outcome", disc_probs(out))
# Φ+ -> 00, Φ- -> 01, Ψ+ -> 10, Ψ- -> −|11> (sign invisible) -> 11
print("Bell U columns orthonormal (U†U = I) ?",
      np.allclose(Operator(disc_bell).data.conj().T @ Operator(disc_bell).data, np.eye(4)))

show("Step 6: A non-orthogonal pair: |0> versus |+>")
print("<0|+> =", round(disc_0.inner(disc_p).real, 4))
print("Attempt 1, measure directly:")
print("   |0> ->", disc_probs(disc_0), "   |+> ->", disc_probs(disc_p))
print("Attempt 2, H then measure:")
print("   |0> ->", disc_probs(disc_0.evolve(disc_H)), "   |+> ->", disc_probs(disc_p.evolve(disc_H)))
# guess "ψ=|0>" on outcome 0, "φ=|+>" on outcome 1, each input half the time
disc_win = 0.5 * disc_0.probabilities()[0] + 0.5 * disc_p.probabilities()[1]
print("Attempt 1 success rate (inputs 50/50):", round(float(disc_win), 4))   # 0.75  (Step 6 checkpoint)
print("Lower bound on P(wrong | |+>) if never wrong on |0>: |<0|+>|² =",
      round(abs(disc_0.inner(disc_p))**2, 4))                               # 0.5
print("Forward pointer, best possible success (Helstrom):",
      round(0.5 * (1 + np.sqrt(1 - abs(disc_0.inner(disc_p))**2)), 4))     # 0.8536

# ============================================================
# SITTING 7 CHECK QUESTIONS
#   (a) Which pairs can be PERFECTLY discriminated?  Answer a string of letters, e.g. "AC"
#       A: |0>, |1>        B: |+>, |->        C: |0>, |+>
#       D: Φ+, Ψ+          E: |0>, −|0>       F: (|0> + i|1>)/√2, (|0> − i|1>)/√2
#   (b) For pair F, give a 2x2 unitary (as a list) that sends the first state to |0>
#       and the second to |1> (up to a phase), so a standard measurement separates them.
#   (c) ψ = |0>, φ = cos60°|0> + sin60°|1>, each sent half the time.  You measure in the
#       standard basis and guess ψ on 0, φ on 1.  Probability your guess is right?
# ============================================================
my_7a = None
my_7b = None
my_7c = None

show("Checking your sitting 7 answers")
disc_F1 = np.array([1, 1j]) / np.sqrt(2)
disc_F2 = np.array([1, -1j]) / np.sqrt(2)
disc_th = np.radians(60)
disc_ans_7a = {"A", "B", "D", "F"}
disc_ans_7c = 0.5 * 1 + 0.5 * np.sin(disc_th)**2
if my_7a is None:
    print("(a) : not answered")
else:
    disc_mine = {c for c in str(my_7a).upper() if c.isalpha()}
    print("(a) :", "correct" if disc_mine == disc_ans_7a else "not yet, try again")
if my_7b is None:
    print("(b) : not answered")
else:
    W = np.array(my_7b, dtype=complex)
    ok = (W.shape == (2, 2) and np.allclose(W.conj().T @ W, np.eye(2), atol=1e-3)
          and np.isclose(abs((W @ disc_F1)[0]), 1, atol=1e-3)
          and np.isclose(abs((W @ disc_F2)[1]), 1, atol=1e-3))
    print("(b) :", "correct" if ok else "not yet, try again")
if my_7c is None:
    print("(c) : not answered")
else:
    print("(c) :", "correct" if np.isclose(my_7c, disc_ans_7c, atol=1e-3) else "not yet, try again")

SHOW_ANSWERS_7 = False

if SHOW_ANSWERS_7:
    show("Sitting 7 answer key")
    print("(a) ABDF.  Perfect discrimination  <=>  <ψ|φ> = 0.")
    print("    A: <0|1> = 0.   B: <+|-> = 0.   C: <0|+> = 1/√2 ≈ 0.7071, no.")
    print("    D: <Φ+|Ψ+> = ½(1·0 + 0·1 + 0·1 + 1·0) = 0.")
    print("    E: <0|(−|0>)> = −1, |overlap| = 1: same state up to a global phase, no.")
    print("    F: ½(1·1 + (i)*(−i)) = ½(1 + (−i)(−i)) = ½(1 − 1) = 0.")
    print("(b) Columns of U = the two states: U = [[1, 1], [i, −i]]/√2 = S·H.")
    print("    So U† = H·S† = [[1, −i], [1, i]]/√2  (circuit: sdg first, then h).")
    disc_Ud = np.array([[1, -1j], [1, 1j]]) / np.sqrt(2)
    print("    U† (first state) =", np.round(disc_Ud @ disc_F1, 4), "  = |0>")
    print("    U† (second state)=", np.round(disc_Ud @ disc_F2, 4), "  = |1>")
    print("(c) P(right) = ½·P(0 | ψ) + ½·P(1 | φ) = ½·1 + ½·sin²60° = ½ + ½·¾ = 7/8")
    print("    =", round(disc_ans_7c, 4), "  (the 1/8 error is all on φ: it reads 0 with prob cos²60° = ¼)")
