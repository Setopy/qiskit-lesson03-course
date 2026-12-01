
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
