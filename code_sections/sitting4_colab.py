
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
