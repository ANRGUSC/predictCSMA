"""
Generate_data_simulation_Ti.py
Dataset generation with a packet length of each node's own.

Same as GNN_Code/Generate_data_simulation.py, with two changes:
  * every node of every graph gets its own packet length, drawn uniformly from T_min..T_max;
  * the CSV has one extra column, 'packet_lengths'.

The three original columns ('adj_matrix', 'transmission_prob', 'saturation_throughput') are
unchanged, so the existing loaders, AggregateData.py and Data_cleaning.py read the file as before.

To train with per-node lengths, add packet_lengths as a second node feature in make_data
(x = [p_i, T_i]) and set input_dim = 2.

Simulation_Ti.py may sit next to this file or one folder up.
"""
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
from Simulation_Ti import simulate_csma  # noqa: E402

# -------------------------------
# Simulation Parameters
# -------------------------------
num_nodes = 6               # Number of nodes per network
num_graphs = 5000           # Number of different random topologies to simulate
prob_edge = 0.5             # Edge creation probability for random graphs
total_time_slots = 1000000  # Total number of time slots per simulation run
T_min, T_max = 2, 8         # Each node's packet length is drawn uniformly from T_min..T_max
sigma = 1                   # Idle slot duration


# -------------------------------
# Random graph, transmission probabilities and packet lengths
# -------------------------------
def generate_random_graph_and_prob(num_nodes, prob_edge):
    G = nx.erdos_renyi_graph(num_nodes, prob_edge)
    # Convert graph to adjacency matrix (as a list of lists)
    G_matrix = nx.to_numpy_array(G, dtype=int).tolist()
    # Assign a random transmission probability to each node
    transmission_prob = np.random.rand(num_nodes).tolist()
    return G_matrix, transmission_prob


def generate_packet_lengths(num_nodes, T_min, T_max):
    """One packet length per node, uniform on T_min..T_max (both included)."""
    return np.random.randint(T_min, T_max + 1, size=num_nodes).tolist()


# -------------------------------
# Data Generation: Run Simulations Over Multiple Topologies
# -------------------------------
def generate_dataset(num_graphs, num_nodes, prob_edge, total_time_slots, T_min, T_max, sigma, verbose=True):
    all_data = []
    for sim in range(num_graphs):
        G_matrix, transmission_prob = generate_random_graph_and_prob(num_nodes, prob_edge)
        packet_lengths = generate_packet_lengths(num_nodes, T_min, T_max)
        throughput = simulate_csma(transmission_prob, G_matrix, num_nodes, total_time_slots, packet_lengths, sigma)

        # One row per simulation run: the three original fields plus the packet lengths
        all_data.append({
            'adj_matrix': G_matrix,
            'transmission_prob': transmission_prob,
            'saturation_throughput': throughput.tolist(),
            'packet_lengths': packet_lengths,
        })
        if verbose and (sim + 1) % 10 == 0:
            print(f"Completed simulation {sim + 1}/{num_graphs}")
    return pd.DataFrame(all_data)


# -------------------------------
# Save Results to CSV
# -------------------------------
if __name__ == "__main__":
    print(f"T in {T_min}..{T_max}", num_nodes)
    results_df = generate_dataset(num_graphs, num_nodes, prob_edge, total_time_slots, T_min, T_max, sigma)
    csv_filename = f"T{T_min}-{T_max}_{num_nodes}_node_simulation_data_million.csv"
    results_df.to_csv(csv_filename, index=False)
    print(f"Data generation complete. Results saved to '{csv_filename}'")
