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


# ============================================================
# SITTING 1
# ============================================================
# ============================================================
# LESSON 04, SITTING 1: Alice, Bob and the e-bit
# (runs after setup.py; every helper here is prefixed s1_)
# Qubit names follow the source: Alice holds A, Bob holds B.
# In Qiskit circuits below A is qubit 0 and B is qubit 1, so a
# Qiskit bit string reads "b a" (Bob's bit LEFT, Alice's bit right).
# On paper we write |a b> = |a> ⊗ |b> with Alice's qubit first.
# ============================================================
s1_I = np.eye(2)
s1_X = np.array([[0, 1], [1, 0]])
s1_Z = np.array([[1, 0], [0, -1]])
s1_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)

def s1_op_schmidt_rank(U4):
    # Operator Schmidt rank of a 4x4 two-qubit matrix written in the |a b> order.
    # Rank 1  <=>  U4 = U_A ⊗ V_B  (a product of local operations).
    R = U4.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    return np.linalg.matrix_rank(R, tol=1e-9)

def s1_bob_marginal(psi_ab):
    # psi_ab: 4 amplitudes in the |a b> order (00, 01, 10, 11).
    # Pr(Bob sees b) = sum over Alice's a of |<a b|psi>|^2
    p = np.abs(np.asarray(psi_ab)) ** 2
    return np.array([p[0] + p[2], p[1] + p[3]])

show("Step 1: Alice and Bob")
# A local operation by Alice on A is U ⊗ I; one by Bob on B is I ⊗ V (|a b> order).
s1_alice_H = np.kron(s1_H, s1_I)
s1_bob_X = np.kron(s1_I, s1_X)
s1_both = s1_bob_X @ s1_alice_H                     # Alice then Bob: still a product H ⊗ X
s1_CNOT_AB = np.array([[1, 0, 0, 0],                # control A, target B, in |a b> order
                       [0, 1, 0, 0],
                       [0, 0, 0, 1],
                       [0, 0, 1, 0]])
print("operator Schmidt rank of H on A        :", s1_op_schmidt_rank(s1_alice_H))
print("operator Schmidt rank of (H on A, X on B):", s1_op_schmidt_rank(s1_both))
print("operator Schmidt rank of CNOT (A -> B)   :", s1_op_schmidt_rank(s1_CNOT_AB))
print("rank 1 = something Alice and Bob can do locally; rank 2 = it is NOT U_A ⊗ V_B")
# Qiskit check of the ordering: with A = qubit 0 and B = qubit 1, Qiskit's matrix is
# written in the "b a" order, so Alice's H appears as kron(I, H) there.
s1_qc_local = QuantumCircuit(2)
s1_qc_local.h(0)                                    # Alice's H on A (qubit 0)
print("Qiskit H on qubit 0 equals kron(I, H):",
      np.allclose(Operator(s1_qc_local).data, np.kron(s1_I, s1_H)))
# Checkpoint: allowed = H on A, sending a bit, measuring own qubits -> 3 of 4

show("Step 2: The e-bit |φ+⟩ and its statistics")
s1_A = QuantumRegister(1, "A")
s1_B = QuantumRegister(1, "B")
s1_prep = QuantumCircuit(s1_A, s1_B)
s1_prep.h(s1_A[0])                                  # (|0>+|1>)/√2 on A, |0> on B
s1_prep.cx(s1_A[0], s1_B[0])                        # copy A's basis value onto B
print(s1_prep.draw("text"))
s1_phi = Statevector(s1_prep)
display(s1_phi.draw("latex"))                       # Qiskit prints |b a>; |00>,|11> are symmetric
print("Pr(b a):", {str(k): round(float(v), 4) for k, v in s1_phi.probabilities_dict().items()})
print("Alice alone, Pr(a=0), Pr(a=1):", np.round(s1_phi.probabilities([0]), 4))
print("Bob alone,   Pr(b=0), Pr(b=1):", np.round(s1_phi.probabilities([1]), 4))
s1_meas = s1_prep.copy()
s1_meas.measure_all()
s1_counts = AerSimulator(seed_simulator=11).run(s1_meas, shots=1000).result().get_counts()
print("1000 shots, keys 'b a':", dict(sorted(s1_counts.items())))
print("Pr(Alice 0 and Bob 1) =", round(float(s1_phi.probabilities_dict().get("10", 0.0)), 4))  # key "b a" = "10"

show("Step 3: Entanglement as a resource")
# Same standard-basis statistics, different objects:
s1_rand = np.array([0.5, 0, 0, 0.5])                # shared random bit: Pr(00)=Pr(11)=1/2
s1_ebit = np.array([1, 0, 0, 1]) / np.sqrt(2)       # e-bit amplitudes (|a b> order)
print("e-bit, both measure directly  :", np.round(np.abs(s1_ebit) ** 2, 4))
print("random bit, both read directly:", s1_rand)
# Now both parties first apply H (a different question asked of each qubit).
s1_HH = np.kron(s1_H, s1_H)
print("e-bit, both apply H then measure:", np.round(np.abs(s1_HH @ s1_ebit) ** 2, 4))
# Classical bits: H turns |0> into a 50/50 coin, so each bit is randomised independently.
s1_coin = np.abs(s1_H) ** 2                         # stochastic effect of "H then measure" on a definite bit
print("random bit, both apply H then measure:", np.round(np.kron(s1_coin, s1_coin) @ s1_rand, 4))
# Resource ledger for teleportation (per qubit teleported): 1 e-bit + 2 classical bits
s1_n = 3
print(f"teleport {s1_n} qubits: e-bits used = {s1_n}, classical bits sent = {2 * s1_n}")

show("Step 4: No signalling with an e-bit alone")
for s1_name, s1_U in [("I", s1_I), ("X", s1_X), ("Z", s1_Z), ("H", s1_H)]:
    s1_after = np.kron(s1_U, s1_I) @ s1_ebit        # Alice acts on A only
    print(f"Alice applies {s1_name}: joint Pr(00,01,10,11) =",
          np.round(np.abs(s1_after) ** 2, 4), " Bob's (Pr0, Pr1) =", np.round(s1_bob_marginal(s1_after), 4))
# Alice MEASURES A instead: Bob gets |0> or |1> with probability 1/2 each -> still (1/2, 1/2)
print("Alice measures A: Bob's (Pr0, Pr1) = 0.5*(1,0) + 0.5*(0,1) =", 0.5 * np.array([1, 0]) + 0.5 * np.array([0, 1]))
# Same check in Qiskit: Alice applies H to A after the e-bit is made
s1_qcH = s1_prep.copy()
s1_qcH.h(s1_A[0])
print("Qiskit, H on A: Bob's Pr(b=0), Pr(b=1) =", np.round(Statevector(s1_qcH).probabilities([1]), 4))

show("Step 5: What the e-bit buys: the lesson ahead")
s1_classical = 3 / 4
s1_quantum = np.cos(np.pi / 8) ** 2
print("teleportation    : 1 e-bit + 2 classical bits  ->  1 qubit")
print("superdense coding: 1 e-bit + 1 qubit           ->  2 classical bits")
print(f"CHSH game: best classical win probability = {s1_classical}")
print(f"           e-bit strategy cos²(π/8) = (2+√2)/4 = {s1_quantum:.4f}")
print(f"           gain = {s1_quantum - s1_classical:.4f}")

# ============================================================
# SITTING 1 CHECK QUESTIONS
#   (a) Alice and Bob share |φ+> and both measure. Pr(the two bits differ) = ?
#   (b) Alice applies Z to A, then Bob measures B. Pr(Bob sees 1) = ?
#   (c) Using superdense coding, Alice sends 12 classical bits.
#       How many e-bits do Alice and Bob use up?
# Write fractions as numbers, e.g. 1/2.
# ============================================================
my_1a = None
my_1b = None
my_1c = None
SHOW_ANSWERS_1 = False

def s1_check(label, mine, right, tol):
    if mine is None:
        print(f"({label}) not answered")
        return
    try:
        ok = abs(complex(mine) - right) <= tol
    except (TypeError, ValueError):
        ok = False
    print(f"({label}) " + ("correct" if ok else "not yet, try again"))

show("Checking your sitting 1 answers")
s1_after_Z = np.kron(s1_Z, s1_I) @ s1_ebit
s1_pa = (np.abs(s1_ebit) ** 2)[1] + (np.abs(s1_ebit) ** 2)[2]     # outcomes 01 and 10
s1_check("a", my_1a, s1_pa, 0.005)
s1_check("b", my_1b, s1_bob_marginal(s1_after_Z)[1], 0.005)
s1_check("c", my_1c, 12 / 2, 0.01)

if SHOW_ANSWERS_1:
    print("\nAnswer key")
    print("(a) |φ+> has amplitude 0 on |01> and |10>, so Pr(differ) =", round(s1_pa, 4))
    print("(b) (Z ⊗ I)|φ+> = (|00> − |11>)/√2; Bob sees 1 with probability",
          round(s1_bob_marginal(s1_after_Z)[1], 4), "(no signalling: unchanged)")
    print("(c) each e-bit + 1 qubit carries 2 classical bits: 12 / 2 =", 12 // 2, "e-bits (and 6 qubits sent)")


# ============================================================
# SITTING 2
# ============================================================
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


# ============================================================
# SITTING 3
# ============================================================
# ============================================================
# SITTING 3: Teleportation in Qiskit, and what it means
# (runs after setup.py; every helper here is prefixed s3_)
# Qiskit qubits: Q = qubit 0, A = qubit 1, B = qubit 2.
# Classical bits: a = clbit 0 (outcome of A), b = clbit 1 (outcome of Q).
# Basis-state index = Q + 2*A + 4*B (the RIGHT-most factor of |B A Q> is qubit 0).
# ============================================================
from qiskit.circuit.library import UGate
from qiskit.result import marginal_distribution

s3_SHOTS = 4000          # shots for every simulation on this page
s3_SEED = 1234           # fixed simulator seed, so the output below is reproducible
s3_sim = AerSimulator()

def s3_registers():
    # the five registers of the source: one qubit each, one bit each
    return (QuantumRegister(1, "Q"), QuantumRegister(1, "A"), QuantumRegister(1, "B"),
            ClassicalRegister(1, "a"), ClassicalRegister(1, "b"))

def s3_alice_part(Q, A, B, a, b):
    # e-bit preparation, Alice's two gates, Alice's two measurements
    qc = QuantumCircuit(Q, A, B, a, b)
    qc.h(A)
    qc.cx(A, B)              # (A, B) now hold |phi+> = (|00> + |11>)/sqrt2
    qc.barrier()
    qc.cx(Q, A)              # control Q, target A
    qc.h(Q)
    qc.barrier()
    qc.measure(A, a)         # outcome a comes from A
    qc.measure(Q, b)         # outcome b comes from Q
    qc.barrier()
    return qc

show("Step 1: Building the circuit")
Q, A, B, a, b = s3_registers()
s3_alice = s3_alice_part(Q, A, B, a, b)
for s3_name, s3_reg in [("Q", Q), ("A", A), ("B", B)]:
    print(f"qubit {s3_name} -> Qiskit qubit index {s3_alice.find_bit(s3_reg[0]).index}")
for s3_name, s3_reg in [("a", a), ("b", b)]:
    print(f"bit   {s3_name} -> Qiskit clbit index {s3_alice.find_bit(s3_reg[0]).index}")
print("qubits:", s3_alice.num_qubits, "  classical bits:", s3_alice.num_clbits)
print(s3_alice.draw("text"))
# checkpoint: the basis state with Q = 1, A = 0, B = 1
s3_idx = 1 * 1 + 2 * 0 + 4 * 1
print("index of Q=1, A=0, B=1:", s3_idx, " = binary", format(s3_idx, "03b"), "(read as B A Q)")
print("Statevector label check:", Statevector.from_label("101").probabilities_dict())

show("Step 2: Classically controlled gates")
def s3_protocol(Q, A, B, a, b):
    qc = s3_alice_part(Q, A, B, a, b)
    with qc.if_test((a, 1)):     # Bob: if a = 1, bit flip
        qc.x(B)
    with qc.if_test((b, 1)):     # Bob: if b = 1, phase flip
        qc.z(B)
    return qc

s3_prot = s3_protocol(Q, A, B, a, b)
print(s3_prot.draw("text"))
# Branch-by-branch check with alpha = 0.6, beta = 0.8: build the state just
# before Alice measures, read off Bob's part for each (a, b), apply Z^b X^a.
s3_X = np.array([[0, 1], [1, 0]]); s3_Z = np.array([[1, 0], [0, -1]])
s3_pre = QuantumCircuit(3)
s3_pre.initialize([0.6, 0.8], 0)                 # Q = 0.6|0> + 0.8|1>
s3_pre.h(1); s3_pre.cx(1, 2); s3_pre.cx(0, 1); s3_pre.h(0)
s3_sv = Statevector(s3_pre).data
for s3_a in (0, 1):
    for s3_b in (0, 1):
        s3_bob = np.array([s3_sv[s3_b + 2 * s3_a], s3_sv[s3_b + 2 * s3_a + 4]])  # B = 0, B = 1
        s3_p = np.vdot(s3_bob, s3_bob).real
        s3_bob = s3_bob / np.sqrt(s3_p)
        s3_fix = np.linalg.matrix_power(s3_Z, s3_b) @ np.linalg.matrix_power(s3_X, s3_a)
        s3_gate = {(0, 0): "I", (0, 1): "Z", (1, 0): "X", (1, 1): "ZX"}[(s3_a, s3_b)]
        print(f"a={s3_a} b={s3_b}: Pr = {s3_p:.2f}  Bob before = {np.round(s3_bob.real, 2)}"
              f"  apply {s3_gate:2s} -> {np.round((s3_fix @ s3_bob).real, 2)}")

show("Step 3: Testing with a random unitary")
s3_rng = np.random.default_rng(7)                 # seeded "random" angles
s3_theta, s3_phi, s3_lam = s3_rng.random(3) * 2 * np.pi
s3_U = UGate(theta=s3_theta, phi=s3_phi, lam=s3_lam)
print("angles (theta, phi, lam):", np.round([s3_theta, s3_phi, s3_lam], 4))
print("U =\n", np.round(s3_U.to_matrix(), 4))
print("U unitary?", np.allclose(s3_U.to_matrix().conj().T @ s3_U.to_matrix(), np.eye(2)))
print("state to teleport U|0> =", np.round(s3_U.to_matrix()[:, 0], 4))

s3_test = QuantumCircuit(Q, A, B, a, b)
s3_test.append(s3_U, Q)                           # Q starts in U|0>
s3_test.barrier()
s3_test = s3_test.compose(s3_prot)                # the whole protocol
s3_test.barrier()
s3_test.append(s3_U.inverse(), B)                 # undo U on Bob's qubit
s3_R = ClassicalRegister(1, "Result")
s3_test.add_register(s3_R)
s3_test.measure(B, s3_R)                          # Result = clbit 2
print(s3_test.draw("text"))

s3_counts = s3_sim.run(s3_test, shots=s3_SHOTS, seed_simulator=s3_SEED).result().get_counts()
print("raw counts (key = 'Result b a'):", dict(sorted(s3_counts.items())))
s3_onB = marginal_distribution(s3_counts, [2])
print("marginal on Result (clbit 2):", s3_onB)
print("fraction of 0:", s3_onB.get("0", 0) / s3_SHOTS)

show("Step 4: Alice's outcomes are uniform")
s3_ab = marginal_distribution(s3_counts, [0, 1])  # key = 'b a'
print("marginal on (a, b), key = 'b a':", dict(sorted(s3_ab.items())))
print("expected per outcome: N/4 =", s3_SHOTS / 4,
      "  typical scatter sqrt(N*(1/4)*(3/4)) =", round(np.sqrt(s3_SHOTS * 3 / 16), 1))

def s3_test_with(gate):
    # the same test, but with Q prepared by a different gate
    qc = QuantumCircuit(Q, A, B, a, b)
    qc.append(gate, Q)
    qc = qc.compose(s3_prot)
    qc.append(gate.inverse(), B)
    R = ClassicalRegister(1, "Result")
    qc.add_register(R)
    qc.measure(B, R)
    return qc

for s3_k, (s3_label, s3_g) in enumerate([("U = I (Q = |0>)", UGate(0, 0, 0)),
                                         ("U = H (Q = |+>)", UGate(np.pi / 2, 0, np.pi)),
                                         ("U = RY(1.2)", UGate(1.2, 0, 0))]):
    s3_c = s3_sim.run(s3_test_with(s3_g), shots=s3_SHOTS,
                      seed_simulator=[11, 2222, 98765][s3_k]).result().get_counts()
    print(f"{s3_label:16s} (a,b) counts:", dict(sorted(marginal_distribution(s3_c, [0, 1]).items())),
          "  Result=0 fraction:", marginal_distribution(s3_c, [2]).get("0", 0) / s3_SHOTS)
print("checkpoint: 1800 shots -> expected count per (a, b) =", 1800 / 4)

show("Step 5: Further discussion")
def s3_resources(n_qubits):
    # each teleported qubit burns one e-bit and needs two classical bits
    return {"e-bits": n_qubits, "classical bits": 2 * n_qubits}
for s3_n in (1, 3, 5):
    print(f"teleport {s3_n} qubit(s):", s3_resources(s3_n))
# Why e-bit quality matters: suppose that with probability p the shared pair
# is |phi-> = (|00> - |11>)/sqrt2 instead of |phi+> (a Z error on B).
# Teleport Q = |+> and test with H on B: the error turns |+> into |->, so Result = 1.
def s3_plus_test(bad_ebit):
    qc = QuantumCircuit(Q, A, B, a, b)
    qc.h(Q)                                       # Q = |+>
    qc.h(A); qc.cx(A, B)                          # |phi+>
    if bad_ebit:
        qc.z(B)                                   # ... or |phi-> if the e-bit is faulty
    qc.cx(Q, A); qc.h(Q)
    qc.measure(A, a); qc.measure(Q, b)
    with qc.if_test((a, 1)):
        qc.x(B)
    with qc.if_test((b, 1)):
        qc.z(B)
    qc.h(B)                                       # undo the H that made |+>
    R = ClassicalRegister(1, "Result")
    qc.add_register(R)
    qc.measure(B, R)
    return qc

s3_p_bad = 0.2
s3_n_bad = int(s3_p_bad * s3_SHOTS)
s3_zero = 0
for s3_flag, s3_n in [(False, s3_SHOTS - s3_n_bad), (True, s3_n_bad)]:
    s3_c = s3_sim.run(s3_plus_test(s3_flag), shots=s3_n, seed_simulator=s3_SEED).result().get_counts()
    s3_r = marginal_distribution(s3_c, [2])
    print(f"e-bit {'|phi->' if s3_flag else '|phi+>'}: {s3_n} shots, Result counts {dict(sorted(s3_r.items()))}")
    s3_zero += s3_r.get("0", 0)
print(f"with {s3_p_bad:.0%} faulty e-bits: success fraction = {s3_zero / s3_SHOTS}")
# checkpoint: 5 qubits, 3 noisy e-bits distilled into 1 good e-bit
print("checkpoint: noisy e-bits for 5 qubits at 3 per good e-bit =", 5 * 3,
      "; classical bits sent =", s3_resources(5)["classical bits"])

# ============================================================
# SITTING 3 CHECK QUESTIONS
#   (a) Bob forgets the Z correction entirely (he still applies X when a = 1).
#       Q starts in |+> and the test applies H to B and measures.
#       Fraction of shots with Result = 0 = ?
#   (b) Q = 0.6|0> + 0.8|1>. Before Alice's bits reach him, Bob measures B
#       in the standard basis. Probability of outcome 0 = ?
#   (c) Alice teleports a 3-qubit register to Bob. Classical bits sent = ?
# Write fractions as numbers, e.g. 1/2.
# ============================================================
my_3a = None
my_3b = None
my_3c = None
SHOW_ANSWERS_3 = False

def s3_check(label, mine, right, tol):
    if mine is None:
        print(f"({label}) not answered")
        return
    try:
        ok = abs(complex(mine) - right) <= tol
    except (TypeError, ValueError):
        ok = False
    print(f"({label}) " + ("correct" if ok else "not yet, try again"))

show("Checking your sitting 3 answers")
# (a) the protocol without its Z correction, Q = |+>
s3_qa = QuantumCircuit(Q, A, B, a, b)
s3_qa.h(Q); s3_qa.h(A); s3_qa.cx(A, B); s3_qa.cx(Q, A); s3_qa.h(Q)
s3_qa.measure(A, a); s3_qa.measure(Q, b)
with s3_qa.if_test((a, 1)):
    s3_qa.x(B)
s3_qa.h(B)
s3_Ra = ClassicalRegister(1, "Result")
s3_qa.add_register(s3_Ra)
s3_qa.measure(B, s3_Ra)
s3_ca = s3_sim.run(s3_qa, shots=s3_SHOTS, seed_simulator=s3_SEED).result().get_counts()
s3_frac_a = marginal_distribution(s3_ca, [2]).get("0", 0) / s3_SHOTS
# (b) Bob's qubit before any correction: Pr(B = 0) from the state before Alice measures
s3_pre_b = QuantumCircuit(3)
s3_pre_b.initialize([0.6, 0.8], 0)
s3_pre_b.h(1); s3_pre_b.cx(1, 2); s3_pre_b.cx(0, 1); s3_pre_b.h(0)
s3_prob_b = Statevector(s3_pre_b).probabilities([2])[0]
s3_check("a", my_3a, 0.5, 0.01)
s3_check("b", my_3b, s3_prob_b, 0.005)
s3_check("c", my_3c, s3_resources(3)["classical bits"], 0.01)

if SHOW_ANSWERS_3:
    print("\nAnswer key")
    print("(a) b = 0 (half the shots): Bob holds |+>, H gives |0>, Result 0.")
    print("    b = 1 (half the shots): Bob holds Z|+> = |->, H gives |1>, Result 1.")
    print("    exact 1/2; simulated:", s3_frac_a)
    print("(b) Bob's four branch states (Step 2) have |entry at 0|^2 = 0.36, 0.36, 0.64, 0.64,")
    print("    each branch has probability 1/4: (0.36 + 0.36 + 0.64 + 0.64)/4 = 1/2; computed:", round(s3_prob_b, 4))
    print("(c) two classical bits per teleported qubit: 2 x 3 =", s3_resources(3)["classical bits"],
          "(and 3 e-bits are used up)")


# ============================================================
# SITTING 4
# ============================================================
# ============================================================
# SITTING 4: Superdense coding
# (runs after setup.py; every helper here is prefixed s4_)
# Order: |x y> = |x> ⊗ |y>; in Qiskit the RIGHT-most factor is qubit 0.
# As in the source, qubit 0 = A (Alice) and qubit 1 = B (Bob), so a
# Qiskit ket |q1 q0> reads |B A>: the source's (B,A) order.
# ============================================================
s4_I = np.eye(2)
s4_X = np.array([[0, 1], [1, 0]])
s4_Z = np.array([[1, 0], [0, -1]])
s4_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
s4_ket = {b: np.eye(4)[int(b, 2)] for b in ["00", "01", "10", "11"]}   # |B A>
s4_bell = {
    "phi+": (s4_ket["00"] + s4_ket["11"]) / np.sqrt(2),
    "phi-": (s4_ket["00"] - s4_ket["11"]) / np.sqrt(2),
    "psi+": (s4_ket["01"] + s4_ket["10"]) / np.sqrt(2),
    "psi-": (s4_ket["01"] - s4_ket["10"]) / np.sqrt(2),
}

def s4_alice(c, d):
    # Z on A if d = 1, THEN X on A if c = 1: matrix X^c Z^d (last gate leftmost)
    U = np.linalg.matrix_power(s4_X, c) @ np.linalg.matrix_power(s4_Z, d)
    return np.kron(s4_I, U)            # I on B (left factor), U on A (right factor)

def s4_name(v):
    # which Bell state is v, and with which sign?
    for k, b in s4_bell.items():
        ip = np.vdot(b, v)
        if abs(abs(ip) - 1) < 1e-9:
            return ("+" if ip.real > 0 else "-") + "|" + k + ">"
    return "not a Bell state"

show("Step 1: The task and the protocol")
print("(B,A) starts in |phi+> =", s4_bell["phi+"].round(4), " (entries for |00>,|01>,|10>,|11>)")
for c in (0, 1):
    for d in (0, 1):
        gates = (["Z"] if d else []) + (["X"] if c else [])
        print(f"cd = {c}{d}: Alice applies {' then '.join(gates) or 'nothing'} to A, then sends A")
s4_qubits_sent, s4_bits_learned = 1, 2
print("qubits that travel:", s4_qubits_sent, "   classical bits Bob learns:", s4_bits_learned)

show("Step 2: Alice's four operations make the four Bell states")
for c in (0, 1):
    for d in (0, 1):
        v = s4_alice(c, d) @ s4_bell["phi+"]
        print(f"cd = {c}{d}: (I ⊗ X^{c} Z^{d})|phi+> = {v.round(4)} = {s4_name(v)}")
s4_v11 = s4_alice(1, 1) @ s4_bell["phi+"]
print("cd = 11: amplitude of |10> (B = 1, A = 0) =", round(s4_v11[2], 4))      # -1/√2
s4_four = [s4_alice(c, d) @ s4_bell["phi+"] for c in (0, 1) for d in (0, 1)]
s4_gram = np.array([[np.vdot(u, v) for v in s4_four] for u in s4_four])
print("the four states are orthonormal (Gram matrix = I)?", np.allclose(s4_gram, np.eye(4)))
# ordering trap: X Z on the LEFT factor instead gives the same state up to a sign
print("(XZ ⊗ I)|phi+> =", (np.kron(s4_X @ s4_Z, s4_I) @ s4_bell["phi+"]).round(4))

show("Step 3: Bob's decoding: CNOT, then H")
# CNOT, control A (right factor), target B (left factor): |b a> -> |b⊕a, a>
s4_CX = np.zeros((4, 4))
for b in (0, 1):
    for a in (0, 1):
        s4_CX[2 * (b ^ a) + a, 2 * b + a] = 1
s4_qc_cx = QuantumCircuit(2)
s4_qc_cx.cx(0, 1)                                   # control q0 = A, target q1 = B
print("matches Qiskit cx(0, 1)?", np.allclose(s4_CX, Operator(s4_qc_cx).data))
s4_bob = np.kron(s4_I, s4_H) @ s4_CX                 # CNOT first, then H on A
for k, b in s4_bell.items():
    mid, out = s4_CX @ b, s4_bob @ b
    i = int(np.argmax(abs(out)))
    print(f"|{k}>: after CNOT {mid.round(4)}   after H {out.round(4)} = {'+' if out[i] > 0 else '-'}|{i:02b}>")

show("Step 4: Qiskit implementation and verification")
def s4_protocol(c, d):
    # the source's circuit: q0 = A, q1 = B
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)                  # e-bit |phi+> on (A, B)
    qc.barrier()
    if d == "1":
        qc.z(0)                  # Alice: Z if d = 1
    if c == "1":
        qc.x(0)                  # Alice: X if c = 1
    qc.barrier()
    qc.cx(0, 1)                  # Bob: CNOT (control A, target B)
    qc.h(0)                      # Bob: H on A
    return qc

s4_sim = AerSimulator(seed_simulator=2026)
print(s4_protocol("1", "0").measure_all(inplace=False).draw("text"))
for c in "01":
    for d in "01":
        qc = s4_protocol(c, d)
        sv = Statevector(qc)                       # state just before measuring
        counts = s4_sim.run(qc.measure_all(inplace=False), shots=1024).result().get_counts()
        print(f"c = {c}, d = {d}: state before measuring {sv.data.real.round(4) + 0.0}   counts {counts}")
print("key = meas[1] meas[0] = B A = c d, so c = 1, d = 0 prints '10'")

show("Step 5: The random-bits test and the duality with teleportation")
rbg = QuantumRegister(1, "coin")
ebit0 = QuantumRegister(1, "A")
ebit1 = QuantumRegister(1, "B")
Alice_c = ClassicalRegister(1, "Alice c")
Alice_d = ClassicalRegister(1, "Alice d")
test = QuantumCircuit(rbg, ebit0, ebit1, Alice_d, Alice_c)
test.h(ebit0)
test.cx(ebit0, ebit1)                    # e-bit on (A, B)
test.barrier()
test.h(rbg)
test.measure(rbg, Alice_c)               # coin flip 1 -> c
test.h(rbg)
test.measure(rbg, Alice_d)               # coin flip 2 -> d
test.barrier()
with test.if_test((Alice_d, 1), label="Z"):
    test.z(ebit0)
with test.if_test((Alice_c, 1), label="X"):
    test.x(ebit0)
test.barrier()
test.cx(ebit0, ebit1)                    # Bob's decoding
test.h(ebit0)
test.barrier()
Bob_c = ClassicalRegister(1, "Bob c")
Bob_d = ClassicalRegister(1, "Bob d")
test.add_register(Bob_d)
test.add_register(Bob_c)
test.measure(ebit0, Bob_d)
test.measure(ebit1, Bob_c)
print(test.draw("text"))
s4_counts = s4_sim.run(test, shots=1024).result().get_counts()
print("key = 'Bob c, Bob d, Alice c, Alice d' (last register added is leftmost)")
for key in sorted(s4_counts):
    bc, bd, ac, ad = key.split()
    print(f"{key}: {s4_counts[key]:4d} shots   Alice sent cd = {ac}{ad}, Bob read cd = {bc}{bd}")
print("Bob always agrees with Alice?", all(k.split()[:2] == k.split()[2:] for k in s4_counts))
print("resources: teleportation  1 e-bit + 2 bits  -> 1 qubit")
print("           superdense     1 e-bit + 1 qubit -> 2 bits")
print("bits per qubit sent: with an e-bit", 2, "  without (Holevo bound)", 1)

# ============================================================
# SITTING 4 CHECK QUESTIONS
#   (a) For cd = 11 Alice slips and applies X FIRST, then Z (matrix Z X).
#       Probability that Bob still reads cd = 11 = ?
#   (b) Eve grabs qubit A on its way to Bob (she never has B) and
#       measures it in the standard basis. Probability she sees 1 = ?
#       (Does it depend on cd?)
#   (c) In the coin test, one shot had c = 0, d = 1. Which key string
#       does Qiskit print for that shot? (a string such as "1 1 0 0")
# ============================================================
my_4a = None
my_4b = None
my_4c = None
SHOW_ANSWERS_4 = False

def s4_check(label, mine, right, tol=0.005):
    if mine is None:
        print(f"({label}) not answered")
        return
    try:
        if isinstance(right, str):
            ok = str(mine).replace(" ", "") == right.replace(" ", "")
        else:
            ok = abs(complex(mine) - right) <= tol
    except (TypeError, ValueError):
        ok = False
    print(f"({label}) " + ("correct" if ok else "not yet, try again"))

show("Checking your sitting 4 answers")
# (a) Bob's circuit on (I ⊗ Z X)|phi+>
s4_qa = QuantumCircuit(2)
s4_qa.h(0); s4_qa.cx(0, 1)
s4_qa.x(0); s4_qa.z(0)                               # the slip: X first, then Z
s4_qa.cx(0, 1); s4_qa.h(0)
s4_sva = Statevector(s4_qa)
s4_check("a", my_4a, s4_sva.probabilities_dict()["11"])
# (b) probability that a measurement of A alone (qubit 0) gives 1, for each cd
s4_pb = {}
for c in "01":
    for d in "01":
        qc = QuantumCircuit(2)
        qc.h(0); qc.cx(0, 1)
        if d == "1": qc.z(0)
        if c == "1": qc.x(0)
        s4_pb[c + d] = Statevector(qc).probabilities([0])[1]   # A only, before Bob acts
s4_check("b", my_4b, s4_pb["11"])
# (c) Qiskit key order for the coin test: Bob c, Bob d, Alice c, Alice d
s4_check("c", my_4c, "0 1 0 1")

if SHOW_ANSWERS_4:
    print("\nAnswer key")
    print("(a) Z X = -X Z, so the state is -|psi->; Bob's circuit gives -(-|11>) = |11>,")
    print("    state", s4_sva.data.real.round(4) + 0.0, " Pr(11) =", round(s4_sva.probabilities_dict()["11"], 4),
          " (a global sign changes nothing)")
    print("(b) Pr(A = 1) for cd = 00, 01, 10, 11:", [float(round(s4_pb[k], 4)) for k in sorted(s4_pb)],
          "-> always 1/2; A alone carries no information about cd")
    print("(c) registers were added as Alice d, Alice c, Bob d, Bob c; Qiskit prints the last")
    print("    one leftmost: 'Bob c  Bob d  Alice c  Alice d' = '0 1 0 1';",
          "seen in step 5 run?", "0 1 0 1" in s4_counts)


# ============================================================
# SITTING 5
# ============================================================
# ============================================================
# SITTING 5: The CHSH game and classical strategies
# (runs after setup.py; every helper here is prefixed s5_)
# ============================================================
from itertools import product

s5_bits = (0, 1)
s5_funcs = {"const 0": (0, 0), "identity": (0, 1), "NOT": (1, 0), "const 1": (1, 1)}   # f -> (f(0), f(1))

def s5_win_prob(predicate, alice, bob, p=None):
    # alice, bob: tuples (answer to question 0, answer to question 1)
    # p: dict (x, y) -> probability; default is uniform 1/4 each
    p = p or {(x, y): 0.25 for x, y in product(s5_bits, s5_bits)}
    return sum(p[(x, y)] * predicate(x, y, alice[x], bob[y]) for (x, y) in p)

show("Step 1: Nonlocal games")
# Toy game: x, y uniform bits; Alice and Bob win iff Bob's answer b equals ALICE's question x.
s5_toy = lambda x, y, a, b: int(b == x)
print("Bob's answer is a function of y only.  His 4 possible plans:")
for s5_name, s5_bob in s5_funcs.items():
    s5_best = max(s5_win_prob(s5_toy, s5_alice, s5_bob) for s5_alice in s5_funcs.values())
    print(f"  b(y) = {s5_name:8s} -> Pr(win) = {s5_best}")
print("Best possible without communication: 0.5  (b carries no information about x)")

show("Step 2: The CHSH game")
def s5_chsh(x, y, a, b):
    # win iff a XOR b = x AND y
    return int((a ^ b) == (x & y))

print(" (x,y)  x AND y   winning answers (a,b)     rule")
for x, y in product(s5_bits, s5_bits):
    s5_good = [(a, b) for a, b in product(s5_bits, s5_bits) if s5_chsh(x, y, a, b)]
    print(f" ({x},{y})     {x & y}      {s5_good}   {'a = b' if (x & y) == 0 else 'a != b'}")

show("Step 3: Deterministic strategies")
s5_table = []
for (s5_an, s5_a), (s5_bn, s5_b) in product(s5_funcs.items(), s5_funcs.items()):
    s5_wins = [s5_chsh(x, y, s5_a[x], s5_b[y]) for x, y in product(s5_bits, s5_bits)]
    s5_table.append((s5_an, s5_bn, s5_wins))
print("a(x)      b(y)      wins on (00,01,10,11)  total")
for s5_an, s5_bn, s5_wins in s5_table:
    print(f"{s5_an:9s} {s5_bn:9s} {s5_wins}           {sum(s5_wins)}/4")
s5_totals = [sum(w) for _, _, w in s5_table]
print("number of strategies:", len(s5_table))
print("wins out of 4 that occur:", sorted(set(s5_totals)))          # only 1 and 3: the number lost is odd
print("strategies winning 3 of 4:", s5_totals.count(3), "  winning 1 of 4:", s5_totals.count(1))
# parity argument: the left sides a(x) XOR b(y) add to 0 mod 2; the right sides x AND y add to 1
for _, _, s5_wins in s5_table:
    assert (4 - sum(s5_wins)) % 2 == 1                                # odd number of losses, never 0

show("Step 4: Probabilistic strategies")
s5_rand = 0.5        # independent fair coins for a and b: every (x,y) is won with prob 1/2
s5_mix = 0.5 * 0.75 + 0.5 * s5_rand
print("50/50 mix of a 3/4 strategy and the random-answer (1/2) strategy:", s5_mix)
# random answers are themselves a uniform mixture of all 16 deterministic strategies:
print("average over all 16 deterministic strategies:", np.mean(s5_totals) / 4)
# any probability weights q on the 16 strategies give a weighted average <= 3/4
s5_rng = np.random.default_rng(5)
s5_q = s5_rng.dirichlet(0.2 * np.ones(16), size=10000)           # 10 000 random mixtures
s5_vals = s5_q @ (np.array(s5_totals) / 4)
print("largest win probability among 10 000 random mixtures:", round(s5_vals.max(), 4), "(never above 0.75)")
s5_good = np.array(s5_totals) == 3
print("mixture of only the 3/4 strategies:", np.ones(8) / 8 @ (np.array(s5_totals)[s5_good] / 4), "(equals the max, not more)")

show("Step 5: What 3/4 means")
s5_n = 1000
s5_rng = np.random.default_rng(2026)
s5_x = s5_rng.integers(0, 2, s5_n)                       # referee's questions, uniform
s5_y = s5_rng.integers(0, 2, s5_n)
s5_a = np.zeros(s5_n, dtype=int)                         # best classical: a(x) = 0
s5_b = np.zeros(s5_n, dtype=int)                         #                 b(y) = 0
s5_won = (s5_a ^ s5_b) == (s5_x & s5_y)
print("rounds:", s5_n, "  wins:", s5_won.sum(), "  expected:", 0.75 * s5_n,
      "  std dev:", round(np.sqrt(s5_n * 0.75 * 0.25), 1))
print("question pairs of the lost rounds:", sorted({(int(x), int(y)) for x, y in zip(s5_x[~s5_won], s5_y[~s5_won])}),
      "  (1,1) asked", int(np.sum(s5_x & s5_y)), "times")
print("classical bound 3/4 =", 0.75, "   e-bit strategy (Sitting 6) cos²(π/8) =", round(np.cos(np.pi / 8) ** 2, 4))

# ============================================================
# Check questions for sitting 5: replace None with your answers
# ============================================================
my_5a = None   # (a) Pr(win) for a(x) = x, b(y) = y
my_5b = None   # (b) best classical Pr(win) when p(1,1) = 1/2 and the other pairs have 1/6 each
my_5c = None   # (c) Pr(win): shared coin, 0.7 -> all answers 0, 0.3 -> a(x) = x, b(y) = y
SHOW_ANSWERS_5 = False

show("Checking your sitting 5 answers")
s5_key = {"a": 0.25, "b": 5 / 6, "c": 0.6}
for s5_lab, s5_ans in (("a", my_5a), ("b", my_5b), ("c", my_5c)):
    if s5_ans is None:
        print(f"({s5_lab}) not answered")
    elif abs(float(s5_ans) - s5_key[s5_lab]) < 1e-3:
        print(f"({s5_lab}) correct")
    else:
        print(f"({s5_lab}) not yet, try again")

if SHOW_ANSWERS_5:
    s5_p = {(0, 0): 1 / 6, (0, 1): 1 / 6, (1, 0): 1 / 6, (1, 1): 1 / 2}
    print("(a)", s5_win_prob(s5_chsh, (0, 1), (0, 1)), " wins only (0,0): a = b = 0")
    s5_best_b = max(s5_win_prob(s5_chsh, s5_a2, s5_b2, s5_p)
                    for s5_a2, s5_b2 in product(s5_funcs.values(), s5_funcs.values()))
    print("(b)", round(s5_best_b, 4), " = 5/6: lose only one 1/6 pair, e.g. a(x) = x, b(y) = NOT y loses only (0,0)")
    s5_c = 0.7 * s5_win_prob(s5_chsh, (0, 0), (0, 0)) + 0.3 * s5_win_prob(s5_chsh, (0, 1), (0, 1))
    print("(c)", round(s5_c, 4), " = 0.7*(3/4) + 0.3*(1/4)")


# ============================================================
# SITTING 6
# ============================================================
# ============================================================
# SITTING 6: The quantum strategy for CHSH
# (runs after setup.py; every helper here is prefixed s6_)
# Qiskit order: qubit 0 = A (Alice), qubit 1 = B (Bob), as in the
# source's chsh_circuit; a bitstring 'ba' has Alice's bit on the RIGHT.
# ============================================================
import random
from qiskit.circuit.library import RYGate

def s6_psi(theta):
    # |ψ_θ> = cos θ |0> + sin θ |1>  (a real unit vector at angle θ)
    return np.array([np.cos(theta), np.sin(theta)])

def s6_U(theta):
    # U_θ = |0><ψ_θ| + |1><ψ_{θ+π/2}|  (rows are <ψ_θ| and <ψ_{θ+π/2}|)
    return np.array([s6_psi(theta), s6_psi(theta + np.pi / 2)])

s6_phi_plus = np.array([1, 0, 0, 1]) / np.sqrt(2)      # (|00> + |11>)/√2, order |A B>

show("Step 1: The vectors ψ_θ and the rotation U_θ")
s6_a, s6_b = 0.3, -0.9                                 # any two angles will do
print("<ψ_α|ψ_β>           =", round(s6_psi(s6_a) @ s6_psi(s6_b), 6),
      "  cos(α−β) =", round(np.cos(s6_a - s6_b), 6))
print("<ψ_α ⊗ ψ_β|φ+>      =", round(np.kron(s6_psi(s6_a), s6_psi(s6_b)) @ s6_phi_plus, 6),
      "  cos(α−β)/√2 =", round(np.cos(s6_a - s6_b) / np.sqrt(2), 6))
print("<ψ_θ|ψ_θ+π/2>       =", round(s6_psi(s6_a) @ s6_psi(s6_a + np.pi / 2), 12), " (orthogonal)")
print("U_θ U_θ† = I ?      ", np.allclose(s6_U(s6_a) @ s6_U(s6_a).T, np.eye(2)))
print("U_θ |ψ_θ> =", np.round(s6_U(s6_a) @ s6_psi(s6_a), 6),
      "  U_θ |ψ_θ+π/2> =", np.round(s6_U(s6_a) @ s6_psi(s6_a + np.pi / 2), 6))
print("U_θ = Ry(−2θ) ?     ", np.allclose(s6_U(s6_a), Operator(RYGate(-2 * s6_a)).data))
print("ψ_{π/8} =", np.round(s6_psi(np.pi / 8), 4),
      "  (√(2+√2)/2, √(2−√2)/2) =", np.round([np.sqrt(2 + np.sqrt(2)) / 2, np.sqrt(2 - np.sqrt(2)) / 2], 4))
print("checkpoint: cos²(π/8) =", round(np.cos(np.pi / 8) ** 2, 4),
      "  (2+√2)/4 =", round((2 + np.sqrt(2)) / 4, 4))

show("Step 2: The strategy: Alice's and Bob's angles")
s6_alpha = {0: 0.0, 1: np.pi / 4}                      # Alice: U_0 if x = 0, U_{π/4} if x = 1
s6_beta = {0: np.pi / 8, 1: -np.pi / 8}                # Bob:   U_{π/8} if y = 0, U_{−π/8} if y = 1

def s6_chsh_circuit(x, y):
    # The source's construction: e-bit on qubits (0 = A, 1 = B), then U_θ = Ry(−2θ) on each side.
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()
    qc.ry(-2 * s6_alpha[x], 0)                         # Alice's U_α on A
    qc.measure(0, 0)                                   # a -> classical bit 0
    qc.ry(-2 * s6_beta[y], 1)                          # Bob's U_β on B
    qc.measure(1, 1)                                   # b -> classical bit 1
    return qc

for s6_x in (0, 1):
    print(f"Alice, x = {s6_x}: U_α with α = {s6_alpha[s6_x] / np.pi:+.3f}π  ->  ry({-2 * s6_alpha[s6_x] / np.pi + 0.0:+.3f}π)")
for s6_y in (0, 1):
    print(f"Bob,   y = {s6_y}: U_β with β = {s6_beta[s6_y] / np.pi:+.3f}π  ->  ry({-2 * s6_beta[s6_y] / np.pi + 0.0:+.3f}π)")
print("checkpoint: Bob's y = 1 gate in Qiskit is ry(", round(-2 * s6_beta[1], 4), ") = ry(π/4)")
print("\nCircuit for (x, y) = (1, 1):")
print(s6_chsh_circuit(1, 1).draw("text"))

show("Step 3: Three cases where Alice and Bob should agree")

def s6_final_state(x, y):
    # (U_α ⊗ U_β)|φ+>, amplitudes in the order |ab> = |00>, |01>, |10>, |11>
    return np.kron(s6_U(s6_alpha[x]), s6_U(s6_beta[y])) @ s6_phi_plus

def s6_probs(x, y):
    p = np.abs(s6_final_state(x, y)) ** 2
    return {"00": p[0], "01": p[1], "10": p[2], "11": p[3]}  # keys are 'ab'

s6_amp00 = s6_final_state(0, 0)
s6_pred00 = np.array([np.cos(-np.pi / 8), np.cos(-5 * np.pi / 8), np.cos(3 * np.pi / 8), np.cos(-np.pi / 8)]) / np.sqrt(2)
print("(x,y) = (0,0) amplitudes |00>,|01>,|10>,|11>:", np.round(s6_amp00, 4))
print("cos(α−β ± ...)/√2 prediction:               ", np.round(s6_pred00, 4))
# Qiskit's own statevector (no measurements); its labels read |b a>, Bob on the left
s6_qc00 = QuantumCircuit(2)
s6_qc00.h(0); s6_qc00.cx(0, 1); s6_qc00.ry(0, 0); s6_qc00.ry(-np.pi / 4, 1)
print("Qiskit's statevector: its labels read |b a> (Bob on the left), so the 01 and 10 amplitudes swap:")
display(Statevector(s6_qc00).draw("latex"))
for s6_xy in [(0, 0), (0, 1), (1, 0)]:
    s6_p = s6_probs(*s6_xy)
    print(f"(x,y) = {s6_xy}: Pr(ab) =", {k: round(float(v), 4) for k, v in s6_p.items()},
          f" Pr(a = b) = {s6_p['00'] + s6_p['11']:.4f}")
print("(2+√2)/8 =", round((2 + np.sqrt(2)) / 8, 4), "  (2−√2)/8 =", round((2 - np.sqrt(2)) / 8, 4))

show("Step 4: The (1,1) case, where they must differ")
s6_p11 = s6_probs(1, 1)
print("(x,y) = (1,1): α − β =", round((s6_alpha[1] - s6_beta[1]) / np.pi, 4), "π")
print("Pr(ab) =", {k: round(float(v), 4) for k, v in s6_p11.items()})
print("Pr(a ≠ b) =", round(s6_p11["01"] + s6_p11["10"], 4),
      "  sin²(3π/8) =", round(np.sin(3 * np.pi / 8) ** 2, 4), "  cos²(π/8) =", round(np.cos(np.pi / 8) ** 2, 4))
s6_win = {}
for s6_x in (0, 1):
    for s6_y in (0, 1):
        s6_p = s6_probs(s6_x, s6_y)
        s6_win[(s6_x, s6_y)] = (s6_p["01"] + s6_p["10"]) if (s6_x & s6_y) else (s6_p["00"] + s6_p["11"])
print("win probability per question pair:", {k: round(float(v), 4) for k, v in s6_win.items()})
print("overall (questions uniform):", round(np.mean(list(s6_win.values())), 4), "  vs classical best 0.75")

show("Step 5: The geometric picture")
s6_names = {"Alice x=0": s6_alpha[0], "Alice x=1": s6_alpha[1], "Bob y=0": s6_beta[0], "Bob y=1": s6_beta[1]}
for s6_k, s6_v in s6_names.items():
    print(f"{s6_k}: angle {np.degrees(s6_v):+6.1f}°")
for s6_x in (0, 1):
    for s6_y in (0, 1):
        s6_d = s6_alpha[s6_x] - s6_beta[s6_y]
        print(f"(x,y)=({s6_x},{s6_y}): angle between vectors {abs(np.degrees(s6_d)):5.1f}°   "
              f"cos² = {np.cos(s6_d) ** 2:.4f}   sin² = {np.sin(s6_d) ** 2:.4f}   "
              f"wins on {'a ≠ b' if s6_x & s6_y else 'a = b'}")
s6_grid = np.linspace(-np.pi / 2, np.pi / 2, 721)     # Pr(a = b) = cos²(α − β) for ANY angles
print("Pr(a=b) = cos²(α−β) on a grid of α (β = 0.2):",
      np.allclose([(np.abs(np.kron(s6_U(t), s6_U(0.2)) @ s6_phi_plus) ** 2)[[0, 3]].sum()
                   for t in s6_grid], np.cos(s6_grid - 0.2) ** 2))

show("Step 6: Simulating the game in Qiskit")
s6_rng = random.Random(2022)                           # fixed seed for the referee's questions
s6_sim = AerSimulator()

def s6_chsh_game(strategy, k):
    # One round: random x, y; strategy returns (a, b); 1 = win, 0 = loss
    x, y = s6_rng.randint(0, 1), s6_rng.randint(0, 1)
    a, b = strategy(x, y, k)
    return 1 if (a != b) == (x & y) else 0

def s6_quantum_strategy(x, y, k):
    res = s6_sim.run(s6_chsh_circuit(x, y), shots=1, seed_simulator=k).result()
    bits = list(res.get_counts())[0]                   # 'ba': bits[1] is Alice's a, bits[0] is Bob's b
    return int(bits[1]), int(bits[0])

def s6_classical_strategy(x, y, k):
    # The source's optimal classical strategy: a = x, b = 1 − y (loses only on (0,0))
    return x, 1 - y

s6_N = 1000
s6_q_wins = sum(s6_chsh_game(s6_quantum_strategy, k) for k in range(s6_N))
s6_c_wins = sum(s6_chsh_game(s6_classical_strategy, k) for k in range(s6_N))
print(f"quantum strategy:   {s6_q_wins} wins of {s6_N}  -> fraction {s6_q_wins / s6_N:.3f}")
print(f"classical strategy: {s6_c_wins} wins of {s6_N}  -> fraction {s6_c_wins / s6_N:.3f}")
print(f"expected quantum wins: {s6_N} × (2+√2)/4 = {s6_N * (2 + np.sqrt(2)) / 4:.1f}"
      f"   (spread ± {np.sqrt(s6_N * 0.8536 * 0.1464):.1f})")
# Many shots per question pair, for a sharper estimate of each case
for s6_x in (0, 1):
    for s6_y in (0, 1):
        s6_c = s6_sim.run(s6_chsh_circuit(s6_x, s6_y), shots=10_000, seed_simulator=7 + 2 * s6_x + s6_y).result().get_counts()
        s6_same = s6_c.get("00", 0) + s6_c.get("11", 0)
        s6_w = (10_000 - s6_same) if (s6_x & s6_y) else s6_same
        print(f"(x,y)=({s6_x},{s6_y}) 10000 shots: counts {dict(sorted(s6_c.items()))}  win fraction {s6_w / 10_000:.4f}")

# ============================================================
# SITTING 6 CHECK QUESTIONS
#   (a) Bob forgets his question and always uses β = π/8 (Alice unchanged).
#       Overall winning probability (questions uniform) = ?
#   (b) In the real strategy, for (x, y) = (1, 1): Pr((a, b) = (0, 1)) = ?
#   (c) Over 2000 rounds, how many MORE wins does the quantum strategy
#       expect than the best classical strategy?
# Write numbers or expressions, e.g. (2 + np.sqrt(2)) / 4.
# ============================================================
my_6a = None
my_6b = None
my_6c = None
SHOW_ANSWERS_6 = False

def s6_check(label, mine, right, tol):
    if mine is None:
        print(f"({label}) not answered")
        return
    try:
        ok = abs(float(mine) - right) <= tol
    except (TypeError, ValueError):
        ok = False
    print(f"({label}) " + ("correct" if ok else "not yet, try again"))

def s6_win_prob(alpha, beta):
    # average over the four question pairs of cos²(α−β) (agree) or sin²(α−β) (differ on (1,1))
    tot = 0.0
    for x in (0, 1):
        for y in (0, 1):
            d = alpha[x] - beta[y]
            tot += (np.sin(d) ** 2) if (x & y) else (np.cos(d) ** 2)
    return tot / 4

show("Checking your sitting 6 answers")
s6_ans_a = s6_win_prob(s6_alpha, {0: np.pi / 8, 1: np.pi / 8})
s6_ans_b = s6_probs(1, 1)["01"]
s6_ans_c = 2000 * ((2 + np.sqrt(2)) / 4 - 3 / 4)
s6_check("a", my_6a, s6_ans_a, 0.005)
s6_check("b", my_6b, s6_ans_b, 0.005)
s6_check("c", my_6c, s6_ans_c, 1.0)

if SHOW_ANSWERS_6:
    print("\nAnswer key")
    print("(a) angles between vectors: (0,0) π/8, (0,1) π/8, (1,0) π/8, (1,1) π/8, but (1,1) now")
    print("    wants a ≠ b: sin²(π/8) ≈ 0.1464.  (3 × 0.8536 + 0.1464)/4 =", round(s6_ans_a, 4))
    print("(b) amplitude of |01> is cos(−π/8)/√2, so Pr = cos²(π/8)/2 = (2+√2)/8 =", round(s6_ans_b, 4))
    print("(c) 2000 × ((2+√2)/4 − 3/4) = 500(√2 − 1) =", round(s6_ans_c, 1))
