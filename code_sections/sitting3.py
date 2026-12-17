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
