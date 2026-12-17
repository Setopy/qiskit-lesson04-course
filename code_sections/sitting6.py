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
