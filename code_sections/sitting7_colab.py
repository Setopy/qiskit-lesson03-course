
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
