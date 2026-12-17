# ============================================================
# SITTING 2: Teleportation, the protocol and its analysis
# (runs after setup.py; every helper here is prefixed s2_)
# ============================================================
# Qubit convention (same registers as the source's Qiskit code):
#   Q = qubit 0 (Alice's unknown qubit)
#   A = qubit 1 (Alice's half of the e-bit)
#   B = qubit 2 (Bob's half of the e-bit)
# Qiskit writes basis states as |q2 q1 q0> = |B A Q>, which is exactly
# the source's ordering (B, A, Q). Statevector index = 4*B + 2*A + Q.
from qiskit.quantum_info import partial_trace

def s2_amps(sv, title):
    # print every nonzero amplitude of a 3-qubit state, labelled |B A Q>
    print(title)
    for k, amp in enumerate(np.asarray(sv)):
        if abs(amp) > 1e-12:
            shown = round(amp.real, 4) if abs(amp.imag) < 1e-12 else np.round(amp, 4)
            print(f"   |{k:03b}>  (B={k >> 2}, A={(k >> 1) & 1}, Q={k & 1}):  {shown}")

def s2_bob_branch(sv, a, b):
    # the unnormalised 2-vector of Bob's qubit B that sits next to |a b> on (A, Q)
    v = np.asarray(sv)
    return np.array([v[0 * 4 + 2 * a + b], v[1 * 4 + 2 * a + b]])

def s2_same_up_to_phase(u, v):
    # |<u|v>| = ||u|| ||v||  <=>  u and v differ by a global phase
    return bool(np.isclose(abs(np.vdot(u, v)), np.linalg.norm(u) * np.linalg.norm(v)))

s2_X = np.array([[0, 1], [1, 0]])
s2_Z = np.array([[1, 0], [0, -1]])
s2_I = np.eye(2)

show("Step 1: The task and the protocol")
s2_Q = QuantumRegister(1, "Q")
s2_A = QuantumRegister(1, "A")
s2_B = QuantumRegister(1, "B")
s2_a = ClassicalRegister(1, "a")      # outcome of measuring A
s2_b = ClassicalRegister(1, "b")      # outcome of measuring Q
s2_protocol = QuantumCircuit(s2_Q, s2_A, s2_B, s2_a, s2_b)
s2_protocol.h(s2_A)                   # prepare the e-bit |φ+> on (A, B):
s2_protocol.cx(s2_A, s2_B)            #   not part of the protocol itself
s2_protocol.barrier()
s2_protocol.cx(s2_Q, s2_A)            # Alice: CNOT, control Q, target A
s2_protocol.h(s2_Q)                   # Alice: Hadamard on Q
s2_protocol.barrier()
s2_protocol.measure(s2_A, s2_a)       # a = outcome on A
s2_protocol.measure(s2_Q, s2_b)       # b = outcome on Q
s2_protocol.barrier()
with s2_protocol.if_test((s2_a, 1)):  # Bob: X if a = 1 ...
    s2_protocol.x(s2_B)
with s2_protocol.if_test((s2_b, 1)):  # ... then Z if b = 1
    s2_protocol.z(s2_B)
print(s2_protocol.draw("text", fold=-1))
print("qubits:", [s2_protocol.find_bit(q).index for q in (s2_Q[0], s2_A[0], s2_B[0])], "= Q, A, B")
print("classical bits Alice sends to Bob:", s2_protocol.num_clbits)     # 2

show("Step 2: The starting state")
s2_alpha, s2_beta = 0.6, 0.8                 # sample state 0.6|0> + 0.8|1> for Q
s2_psi = np.array([s2_alpha, s2_beta])
s2_phi_plus = np.array([1, 0, 0, 1]) / np.sqrt(2)   # |φ+> on (B, A): (|00> + |11>)/√2
s2_pi0_np = np.kron(s2_phi_plus, s2_psi)             # (B, A) ⊗ Q  ->  |B A Q>
s2_circ = QuantumCircuit(3)
s2_circ.ry(2 * np.arccos(s2_alpha), 0)       # Q = 0.6|0> + 0.8|1>
s2_circ.h(1)
s2_circ.cx(1, 2)                             # (A, B) = |φ+>
s2_pi0 = Statevector(s2_circ)
s2_amps(s2_pi0, "|π0> from Qiskit:")
print("matches np.kron(phi_plus, psi)?", np.allclose(s2_pi0.data, s2_pi0_np))
print("checkpoint: amplitude of |111> =", round(s2_pi0.data[0b111].real, 4),
      "= β/√2 =", round(s2_beta / np.sqrt(2), 4), "; amplitude of |101> =", round(abs(s2_pi0.data[0b101]), 4))

show("Step 3: After the CNOT")
s2_cx = QuantumCircuit(3)
s2_cx.cx(0, 1)                               # control Q (qubit 0), target A (qubit 1)
s2_pi1 = s2_pi0.evolve(s2_cx)
s2_amps(s2_pi1, "|π1> = CNOT(Q -> A)|π0>:")
s2_pi1_formula = np.zeros(8)
s2_pi1_formula[[0b000, 0b110]] = s2_alpha / np.sqrt(2)
s2_pi1_formula[[0b011, 0b101]] = s2_beta / np.sqrt(2)
print("matches (α|000> + α|110> + β|011> + β|101>)/√2?", np.allclose(s2_pi1.data, s2_pi1_formula))
print("checkpoint: amplitude of |101> is now", round(s2_pi1.data[0b101].real, 4))

show("Step 4: After the Hadamard, grouped by Alice's bits")
s2_h = QuantumCircuit(3)
s2_h.h(0)                                    # Hadamard on Q (qubit 0)
s2_pi2 = s2_pi1.evolve(s2_h)
s2_amps(s2_pi2, "|π2> = H on Q applied to |π1>:")
for s2_ai in (0, 1):
    for s2_bi in (0, 1):
        s2_v = s2_bob_branch(s2_pi2, s2_ai, s2_bi)
        print(f"ab = {s2_ai}{s2_bi}:  Bob's part = (1/2)·{np.round(2 * s2_v.real, 4)}"
              f"   Pr = {np.linalg.norm(s2_v) ** 2:.4f}")
s2_rng = np.random.default_rng(7)            # a random complex state gives the same 1/4s
s2_rand = s2_rng.normal(size=2) + 1j * s2_rng.normal(size=2)
s2_rand = s2_rand / np.linalg.norm(s2_rand)
s2_pi2_rand = Statevector(np.kron(s2_phi_plus, s2_rand)).evolve(s2_cx).evolve(s2_h)   # CNOT, then H
print("random state α, β =", np.round(s2_rand, 3))
print("Pr(ab) for 00, 01, 10, 11 =",
      [round(float(np.linalg.norm(s2_bob_branch(s2_pi2_rand, x, y)) ** 2), 4) for x in (0, 1) for y in (0, 1)])

show("Step 5: Bob's corrections")
for s2_ai in (0, 1):
    for s2_bi in (0, 1):
        s2_v = 2 * s2_bob_branch(s2_pi2, s2_ai, s2_bi)           # Bob's qubit, normalised
        s2_fix = np.linalg.matrix_power(s2_Z, s2_bi) @ np.linalg.matrix_power(s2_X, s2_ai)  # X^a first, then Z^b
        s2_out = s2_fix @ s2_v
        print(f"ab = {s2_ai}{s2_bi}: before {np.round(s2_v.real, 4)} -> Z^{s2_bi} X^{s2_ai} -> "
              f"{np.round(s2_out.real, 4)}   equals ψ exactly? {np.allclose(s2_out, s2_psi)}")
s2_v11 = 2 * s2_bob_branch(s2_pi2, 1, 1)
print("outcome 11, other order (Z first, then X): X Z v =", np.round((s2_X @ s2_Z @ s2_v11).real, 4),
      "= -1·ψ (global phase -1)")
print("ZX as a matrix:\n", s2_Z @ s2_X)
# whole protocol, with Bob's classical controls replaced by quantum ones (deferred measurement):
s2_dm = QuantumCircuit(3)
s2_dm.cx(1, 2)                               # X on B controlled by A   (the bit a)
s2_dm.cz(0, 2)                               # Z on B controlled by Q   (the bit b)
s2_rho_B = partial_trace(s2_pi2_rand.evolve(s2_dm), [0, 1])    # keep B only
print("random ψ: Bob's final state equals ψ?",
      np.allclose(s2_rho_B.data, np.outer(s2_rand, s2_rand.conj())))

show("Step 6: What teleportation does and does not do")
for s2_al, s2_be in ((1.0, 0.0), (s2_alpha, s2_beta), tuple(s2_rand)):
    s2_st = Statevector(np.kron(s2_phi_plus, np.array([s2_al, s2_be]))).evolve(s2_cx).evolve(s2_h)
    s2_rhoB = partial_trace(s2_st, [0, 1])   # Bob's qubit before any bits arrive
    print(f"α = {np.round(s2_al, 3)}: Bob's density matrix =", (np.round(s2_rhoB.data.real, 4) + 0.0).tolist(),
          f"  Pr(0) = {s2_rhoB.data[0, 0].real:.4f}")
print("A and Q after Alice measures: |a>|b>, each pair with probability 1/4; Q no longer holds ψ.")
s2_rhoA_before = partial_trace(Statevector(s2_phi_plus), [1])   # Alice's A alone (index 1 = B)
print("before: A alone =", np.round(s2_rhoA_before.data.real, 4).tolist(), "-> entangled with B (e-bit)")
print("after:  A = |a>, Q = |b>, a product with B -> the e-bit is used up")

# ============================================================
# SITTING 2 CHECK QUESTIONS
#   (a) α = 0.6, β = 0.8 and Alice gets ab = 10. If Bob measured B right
#       away, WITHOUT his correction, what is Pr(outcome 0)?
#   (b) Q starts in |-> = (|0> - |1>)/√2 and Alice gets ab = 01. Before
#       Bob's correction, what is the amplitude of |1> on his qubit?
#   (c) Bob mixes up the bits: X if b = 1, Z if a = 1. For how many of the
#       four outcomes ab does he still end with ψ (up to a global phase)?
# Replace None with your answers (fractions such as 1/4 are fine), then run.
# ============================================================
my_2a = None
my_2b = None
my_2c = None
SHOW_ANSWERS_2 = False

def s2_check(name, mine, right, tol=1e-3):
    if mine is None:
        print(f"({name}) not answered")
    elif abs(complex(mine) - right) <= tol:
        print(f"({name}) correct")
    else:
        print(f"({name}) not yet, try again")

# the true answers, computed rather than typed in
s2_key_a = abs(2 * s2_bob_branch(s2_pi2, 1, 0)[0]) ** 2          # B's |0> amplitude, outcome 10
s2_minus = np.array([1, -1]) / np.sqrt(2)                         # Q = |->: α = 1/√2, β = -1/√2
s2_pi2_minus = Statevector(np.kron(s2_phi_plus, s2_minus)).evolve(s2_cx).evolve(s2_h)
s2_key_b = (2 * s2_bob_branch(s2_pi2_minus, 0, 1))[1].real        # |1> amplitude of Bob's qubit, ab = 01
s2_key_c = 0
for s2_ai in (0, 1):
    for s2_bi in (0, 1):
        s2_v = 2 * s2_bob_branch(s2_pi2, s2_ai, s2_bi)
        s2_wrong = np.linalg.matrix_power(s2_Z, s2_ai) @ np.linalg.matrix_power(s2_X, s2_bi)   # roles swapped
        s2_key_c += s2_same_up_to_phase(s2_wrong @ s2_v, s2_psi)

show("Checking your sitting 2 answers")
s2_check("a", my_2a, s2_key_a)
s2_check("b", my_2b, s2_key_b)
s2_check("c", my_2c, s2_key_c, tol=0.01)

if SHOW_ANSWERS_2:
    show("Answer key")
    print(f"(a) {s2_key_a:.4f}: after ab = 10 Bob holds α|1> + β|0> = 0.8|0> + 0.6|1>,")
    print("    so Pr(0) = 0.8² = 0.64 (the uncorrected qubit is the wrong state).")
    print(f"(b) {s2_key_b:.4f}: for ab = 01 Bob holds α|0> - β|1>; with α = 1/√2, β = -1/√2")
    print("    that is (|0> + |1>)/√2 = |+>, so the |1> amplitude is +1/√2. His Z then gives |->.")
    print(f"(c) {s2_key_c}: outcomes 00 (nothing to do) and 11 (both gates anyway) still work;")
    print("    01 gets X instead of Z and 10 gets Z instead of X, which fail.")
