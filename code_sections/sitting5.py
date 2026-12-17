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
