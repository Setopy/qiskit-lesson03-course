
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
