"""
Simulation_Ti.py
Slot-by-slot simulation of p-persistent CSMA on a conflict graph, with a packet
length T[i] of each node's own.

Companion to Simulation.py and GNN_Code/Generate_data_simulation.py. The logic is the
same, with `T` replaced by `T[i]`:
  * a node that is idle draws a random number each slot and wants to transmit with
    probability transmission_prob[i];
  * if a neighbour is already transmitting it defers, otherwise it starts and stays busy
    for T[i] slots, whether it succeeds or collides;
  * a start succeeds if no neighbour starts in the same slot;
  * throughput of node i = (successful starts of node i) * T[i] / total_time_slots.

Wherever the original code takes the packet length T you can pass either
    an int   -> every node uses that length, or
    a list   -> T[i] is the packet length of node i, in slots.

With an int T and the same numpy seed, simulate_csma returns exactly the numbers of
Generate_data_simulation.simulate_csma, because it draws np.random.rand() in the same order.

`sigma` is kept for compatibility and is handled as in Simulation.py. Use sigma = 1,
which is what the Markov chain assumes.
"""
import numpy as np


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


# --------------------------------------------------------------------------- #
# Collision checks (same names and arguments as in Generate_data_simulation.py)
# --------------------------------------------------------------------------- #
def check_for_collision1(node, prev_busy_slot_counter, G, num_nodes):
    """True if a neighbour of `node` was already transmitting when the slot began, so the node must defer."""
    for neighbor in range(num_nodes):
        if neighbor != node and G[node][neighbor] == 1 and prev_busy_slot_counter[neighbor] != 0:
            return True
    return False


def check_for_collision2(node, busy_slot_counter, G, num_nodes, T):
    """True if a neighbour of `node` started in this same slot (its busy counter equals its own packet length)."""
    Tl = as_T_list(T, num_nodes)
    for neighbor in range(num_nodes):
        if neighbor != node and G[node][neighbor] == 1 and busy_slot_counter[neighbor] == Tl[neighbor]:
            return True
    return False


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def simulate_csma(transmission_prob, G, num_nodes, total_time_slots, T, sigma, seed=None):
    """
    Same call as GNN_Code/Generate_data_simulation.simulate_csma, plus an optional seed.

    T may be an int or a list with one packet length per node.
    Returns a numpy array with the saturation throughput of every node:
        (number of successful starts of node i) * T[i] / total_time_slots.
    """
    if seed is not None:
        np.random.seed(seed)
    n = num_nodes
    Tl = as_T_list(T, n)
    probs = [float(p) for p in transmission_prob]
    nbrs = neighbour_lists(G, n)
    rand = np.random.rand

    busy = [0] * n     # slots left in node i's current packet, counting the present slot (0 = idle)
    idle = [0] * n     # wait after a deferred attempt, as in Simulation.py (no effect when sigma = 1)
    success = [0] * n  # number of successful starts

    for t in range(total_time_slots):
        if t > 0:
            for i in range(n):
                if busy[i] > 0:
                    busy[i] -= 1
                if idle[i] > 0:
                    idle[i] -= 1
        prev_busy = busy[:]  # who is on the air before this slot's new starts

        started = []
        for i in range(n):
            if prev_busy[i] == 0 and idle[i] == 0:
                if rand() < probs[i]:
                    for k in nbrs[i]:
                        if prev_busy[k] != 0:  # a neighbour is transmitting: defer
                            idle[i] = sigma
                            break
                    else:
                        busy[i] = Tl[i]        # busy for T[i] slots, counting this one
                        started.append(i)

        for i in started:
            for k in nbrs[i]:
                if busy[k] == Tl[k]:           # a neighbour started in this same slot: collision
                    break
            else:
                success[i] += 1

    return np.array(success, dtype=np.int64) * np.array(Tl, dtype=np.int64) / total_time_slots


def simulate_csma_mean(G, transmission_prob, T, sigma, total_time_slots, seed=None):
    """
    Argument order and return value of MethodComparison.simulate_csma:
    the throughput averaged over the nodes (a single number).
    """
    per_node = simulate_csma(transmission_prob, G, len(transmission_prob), total_time_slots, T, sigma, seed=seed)
    return float(np.mean(per_node))


# --------------------------------------------------------------------------- #
# Example: the 11-node graph of Simulation.py with one packet length per node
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
    sigma = 1
    total_time_slots = 1000000
    num_nodes = len(transmission_prob)

    # One packet length per node. Use T = 2 to reproduce the setting of Simulation.py.
    T = [2, 5, 3, 4, 2, 5, 3, 2, 4, 5, 3]

    saturation_throughput = simulate_csma(transmission_prob, G, num_nodes, total_time_slots, T, sigma)
    print("T =", T)
    for i in range(num_nodes):
        print(f"Node {i}: Simulation_Throughput: {saturation_throughput[i]:.4f}")
