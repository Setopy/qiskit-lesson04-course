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
