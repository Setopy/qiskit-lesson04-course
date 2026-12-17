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
