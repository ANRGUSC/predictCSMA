"""
Markove_Ti.py
Exact Markov-chain saturation throughput for p-persistent CSMA on a conflict graph,
with a packet length T[i] of each node's own.

Companion to Markove.py. Function names, argument order and return types are the same,
so existing code keeps working. Wherever the original code takes the packet length T
you can pass either

    an int   -> every node uses that length (same numbers as Markove.py), or
    a list   -> T[i] is the packet length of node i, in slots.

Model (Markove.py / Simulation.py with T replaced by T[i]):
  * a node may start only in a slot where it is idle and all its neighbours in G are idle;
  * such a node starts with probability transmission_prob[i], independently of the others;
  * a node that starts is busy for T[i] slots, whether it succeeds or collides
    (no RTS/CTS: a collided packet is sent in full);
  * a start succeeds if no neighbour starts in the same slot;
  * throughput of node i = T[i] * (long-run rate of successful starts of node i).

`sigma` stays in the signatures for compatibility. As in Markove.py it is not used:
the chain assumes an idle slot of length 1.

Main entry points
    markov_throughput(transmission_prob, T, sigma, G)        exact throughput, list of n values
    markov_throughput_full(transmission_prob, T, sigma, G)   same numbers, enumerates every state
                                                             (Algorithm 1 of the paper; small cases only)

Only numpy is needed.
"""
import warnings

import numpy as np

DENSE_LIMIT = 2500      # chains with at most this many states are solved directly, larger ones by power iteration
MAX_STATES = 2_000_000  # safety limit on the number of reachable states (about 1.4 GB of memory); raise it if needed


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def as_T_list(T, n):
    """Per-node packet lengths as a list of n ints. T may be an int or a sequence of n ints."""
    if np.ndim(T) == 0:
        values = [T] * n
    else:
        values = list(T)
        if len(values) != n:
            raise ValueError(f"T has {len(values)} entries but there are {n} nodes")
    out = []
    for t in values:
        if int(t) != t or int(t) < 1:
            raise ValueError(f"packet lengths must be integers >= 1, got {t!r}")
        out.append(int(t))
    return out


def neighbour_lists(G, n):
    """neighbours[i] = nodes that conflict with node i (G[i][k] == 1). The diagonal of G is ignored."""
    return [[k for k in range(n) if k != i and G[i][k] == 1] for i in range(n)]


def _place_values(Tl):
    mult, m = [], 1
    for t in Tl:
        mult.append(m)
        m *= t
    return mult, m  # place value of each node, total number of states


# --------------------------------------------------------------------------- #
# State numbering (same convention as Markove.py: node 0 is the least-significant digit)
# --------------------------------------------------------------------------- #
def convert_num_to_state(n, T, num):
    """Integer -> state vector of residual timers. Base-T digits for an int T, mixed radix for a list."""
    Tl = as_T_list(T, n)
    st = [0] * n
    for i in range(n):
        st[i] = num % Tl[i]
        num //= Tl[i]
    return st


def convert_state_to_num(n, T, state):
    """State vector of residual timers -> integer (inverse of convert_num_to_state)."""
    Tl = as_T_list(T, n)
    total, mult = 0, 1
    for j in range(n):
        total += mult * state[j]
        mult *= Tl[j]
    return total


def convert_num_to_trans(n, num):
    """Integer -> binary transmission vector of length n."""
    return [(num >> i) & 1 for i in range(n)]


# --------------------------------------------------------------------------- #
# One slot of the chain
# --------------------------------------------------------------------------- #
def _moves(n, Tl, nbrs, probs, st):
    """
    Every one-slot move out of state st, as a list of
        (next_state, probability, nodes that start successfully in this slot).
    st[j] is the number of slots before node j is free again (0 = idle).
    """
    eligible = [j for j in range(n) if st[j] == 0 and all(st[k] == 0 for k in nbrs[j])]
    base = [s - 1 if s > 0 else 0 for s in st]
    moves = []
    for mask in range(1 << len(eligible)):
        pr = 1.0
        nxt = list(base)
        started = []
        for b, j in enumerate(eligible):
            if (mask >> b) & 1:
                pr *= probs[j]
                nxt[j] = Tl[j] - 1          # node j is busy for T[j] slots, counting this one
                started.append(j)
            else:
                pr *= 1.0 - probs[j]
        if pr == 0.0:
            continue
        if len(started) > 1:
            s = set(started)
            winners = [j for j in started if not any(k in s for k in nbrs[j])]
        else:
            winners = started
        moves.append((tuple(nxt), pr, winners))
    return moves


def transition_from_state(n, T, G, probs, st):
    """
    Same outputs as Markove.transition_from_state:
      tr_probs   -- row of the transition matrix out of state st (one entry per state),
      tot_reward -- tot_reward[i] = probability that node i starts successfully in this slot.
    """
    Tl = as_T_list(T, n)
    nbrs = neighbour_lists(G, n)
    mult, num_states = _place_values(Tl)
    tr_probs = [0.0] * num_states
    tot_reward = [0.0] * n
    for nxt, pr, winners in _moves(n, Tl, nbrs, probs, st):
        tr_probs[sum(m * a for m, a in zip(mult, nxt))] += pr
        for j in winners:
            tot_reward[j] += pr
    return tr_probs, tot_reward


# --------------------------------------------------------------------------- #
# Stationary distribution
# --------------------------------------------------------------------------- #
def _looks_stationary(pi, step):
    if not np.all(np.isfinite(pi)) or pi.min() < -1e-9:
        return False
    total = pi.sum()
    if total <= 0:
        return False
    pi = pi / total
    return np.abs(step(pi) - pi).sum() < 1e-9


def _clean(pi):
    pi = np.clip(pi, 0.0, None)
    return pi / pi.sum()


def _power(step, m, tol, max_iter, lazy):
    """
    Long-run distribution of the chain started all-idle (state 0), by power iteration.
    With lazy=True it iterates (I + P)/2, which also converges when the chain is periodic or has
    several closed classes (some p_i equal to 0 or 1); it then gives what a simulation started idle measures.
    """
    pi = np.zeros(m)
    pi[0] = 1.0
    best, since_best = np.inf, 0
    for _ in range(max_iter):
        new = step(pi)
        if lazy:
            new = 0.5 * (pi + new)
        new /= new.sum()
        change = np.abs(new - pi).sum()
        pi = new
        if change < tol:
            return pi
        if change < best:
            best, since_best = change, 0
        else:
            since_best += 1
            if since_best > 5000 and best < 1e-10:  # rounding floor reached
                return pi
    warnings.warn("stationary distribution: power iteration stopped before reaching the tolerance")
    return pi


def stationary_distribution(P, tol=1e-12, max_iter=1_000_000):
    """Stationary distribution of a dense transition matrix P whose state 0 is the all-idle state."""
    P = np.asarray(P, dtype=np.float64)
    m = P.shape[0]
    step = lambda v: v @ P
    if m == 1:
        return np.ones(1)
    A = P.T - np.eye(m)
    A[-1, :] = 1.0
    b = np.zeros(m)
    b[-1] = 1.0
    try:
        pi = np.linalg.solve(A, b)
        if _looks_stationary(pi, step):
            return _clean(pi)
    except np.linalg.LinAlgError:
        pass
    return _power(step, m, tol, max_iter, lazy=True)


def _stationary_from_triplets(m, rows, cols, vals, interior, tol=1e-13, max_iter=5_000_000):
    """Stationary distribution of a chain given as (row, col, probability) triplets; state 0 is all-idle."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float64)
    if m <= DENSE_LIMIT:
        P = np.zeros((m, m))
        np.add.at(P, (rows, cols), vals)
        return stationary_distribution(P, tol, max_iter)
    step = lambda v: np.bincount(cols, weights=v[rows] * vals, minlength=m)
    return _power(step, m, tol, max_iter, lazy=not interior)


# --------------------------------------------------------------------------- #
# Throughput
# --------------------------------------------------------------------------- #
def markov_throughput(transmission_prob, T, sigma, G):
    """
    Exact per-node saturation throughput.

    Same call and return as Markove.markov_throughput (a list with one value per node).
    T may be an int or a list with one packet length per node.

    Only the states that can be reached from the all-idle state are built, so this handles
    much larger cases than enumerating all prod(T) states, and gives the same numbers.
    """
    n = len(transmission_prob)
    probs = [float(p) for p in transmission_prob]
    Tl = as_T_list(T, n)
    nbrs = neighbour_lists(G, n)

    start = (0,) * n
    index = {start: 0}
    order = [start]
    rows, cols, vals = [], [], []
    rew_rows, rew_cols, rew_vals = [], [], []
    k = 0
    while k < len(order):
        for nxt, pr, winners in _moves(n, Tl, nbrs, probs, order[k]):
            j = index.get(nxt)
            if j is None:
                j = index[nxt] = len(order)
                order.append(nxt)
                if j >= MAX_STATES:
                    raise MemoryError(f"more than {MAX_STATES:,} reachable states; this case is too large "
                                      f"for the exact chain (use the simulator instead)")
            rows.append(k)
            cols.append(j)
            vals.append(pr)
            for i in winners:
                rew_rows.append(k)
                rew_cols.append(i)
                rew_vals.append(pr)
        k += 1

    m = len(order)
    interior = all(0.0 < p < 1.0 for p in probs)
    pi = _stationary_from_triplets(m, rows, cols, vals, interior)
    R = np.zeros((m, n))
    if rew_rows:
        np.add.at(R, (np.asarray(rew_rows), np.asarray(rew_cols)), np.asarray(rew_vals))
    succ = pi @ R  # long-run rate of successful starts
    return [float(Tl[i] * succ[i]) for i in range(n)]


def build_transition_matrix_and_rewards(G, probs, T):
    """
    Dense transition matrix P over all prod(T) states and per-state success probabilities R
    (same outputs as in GNN_Code/Utilization_comparison_10_NodesGraph.py). Small cases only.
    """
    n = len(probs)
    probs = [float(p) for p in probs]
    Tl = as_T_list(T, n)
    nbrs = neighbour_lists(G, n)
    mult, num_states = _place_values(Tl)
    P = np.zeros((num_states, num_states), dtype=np.float64)
    R = np.zeros((num_states, n), dtype=np.float64)
    for s in range(num_states):
        st = convert_num_to_state(n, Tl, s)
        for nxt, pr, winners in _moves(n, Tl, nbrs, probs, st):
            P[s, sum(a * b for a, b in zip(mult, nxt))] += pr
            for j in winners:
                R[s, j] += pr
    return P, R


def markov_throughput_full(transmission_prob, T, sigma, G):
    """
    Same numbers as markov_throughput, computed as in Markove.py / Algorithm 1 of the paper:
    every one of the prod(T) states is enumerated and a dense matrix is solved. Small cases only.
    """
    n = len(transmission_prob)
    Tl = as_T_list(T, n)
    P, R = build_transition_matrix_and_rewards(G, transmission_prob, Tl)
    succ = stationary_distribution(P) @ R
    return [float(Tl[i] * succ[i]) for i in range(n)]


# --------------------------------------------------------------------------- #
# Names used elsewhere in the repository
# --------------------------------------------------------------------------- #
def theoretical_saturation_throughput_new(transmission_prob, T, sigma, G):
    """Name used in MethodComparison.py. Returns the per-node list, as there."""
    return markov_throughput(transmission_prob, T, sigma, G)


def compute_mc_throughput(p, G, T):
    """Name used in GNN_Code/Utilization_comparison_10_NodesGraph.py. Returns a numpy array, as there."""
    return np.asarray(markov_throughput(p, T, 1, G), dtype=np.float64)


# --------------------------------------------------------------------------- #
# Example: the 11-node graph of Markove.py with one packet length per node
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    transmission_prob = [0.2, 0.1, 0.7, 0.5, 0.6, 0.5, 0.7, 0.6, 0.6, 0.2, 0.2]
    G = [
        [0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
        [1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1],
        [0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
        [1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1],
        [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1],
        [1, 0, 1, 1, 1, 1, 0, 1, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
    ]
    sigma = 1  # idle slot duration

    # One packet length per node. Use T = 2 to reproduce the output of Markove.py.
    T = [2, 5, 3, 4, 2, 5, 3, 2, 4, 5, 3]

    throughputs = markov_throughput(transmission_prob, T=T, sigma=sigma, G=G)
    print("T =", T)
    for i in range(len(transmission_prob)):
        print(f"Node {i}: Markov Throughput: {throughputs[i]:.4f}")
