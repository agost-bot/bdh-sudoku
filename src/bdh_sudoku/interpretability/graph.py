"""The neuron graph of the weights: the modular graph claim of question 5 (plan 3.5, M5.3, T2, T3).

Section 5.5 of the BDH paper (arXiv 2509.26507) makes a graph from the weights of each head. Here,
for head a and kind k (x or y), entry (j, i) of G = E_a D_k,a is the write vector of neuron j (row j
of E) times the read vector of neuron i (column i of D_k). A large entry means that what neuron j
writes, neuron i reads. The graph has an edge from j to i for each of the 11,705 largest entries
with j different from i: 5.7 edges for each neuron, as in the paper (46,820 edges on 8,192 neurons).

Q is the best directed Newman modularity of the Louvain communities (networkx) over 5 seeds. The
baselines use the same edge count and the same Q:

- G(n, m): random directed edges.
- The thresholded product P1 P2^T of two random Gaussian matrices (2,048 x 256).
- The graph of the untrained model.
- The stratified reader relabel: the readers (the end nodes of the edges) get new labels from a
  random permutation inside bins of 32 neurons with about the same in-degree. The null keeps the
  edges of each writer and about the in-degree of each neuron. It breaks the link between neuron i
  as a reader and neuron i as a writer. It makes no self-loop.

The secondary, descriptive graph has all 8,192 neurons in the cosine form: each entry divided by
the norm of its row of E and of its column of D, with 5.9 edges for each neuron.
"""

import concurrent.futures
import os

import networkx as nx
import numpy as np

from bdh_sudoku.interpretability import samples
from bdh_sudoku.model import HEADS

EDGES_PER_HEAD = 46_820 // 4
LOUVAIN_SEEDS = 5
RELABELS = 200
RANDOM_DRAWS = 10
STRATUM = 32
SWAPS = 100 * STRATUM
SECONDARY_EDGES_PER_NEURON = 5.9
SECONDARY_RELABELS = 20
TESTS_5 = 3
MODULAR_MARGIN = 0.05
RELABEL_MARGIN = 0.01


def weights_of(model):
    """Return D_x, D_y (HEADS, 256, neurons) and E (neurons of all heads, 256) as float64."""
    return tuple(
        getattr(model, name).detach().double().cpu().numpy() for name in ("D_x", "D_y", "E")
    )


def head_matrix(weights, kind, head):
    """Return G (2,048 x 2,048) of one head: writers in the rows, readers in the columns."""
    d_x, d_y, e = weights
    d = d_x if kind == "x" else d_y
    size = d.shape[-1]
    return e[head * size : (head + 1) * size] @ d[head]


def full_cosine_matrix(weights, kind):
    """Return G (8,192 x 8,192) of all heads in the cosine form."""
    d_x, d_y, e = weights
    d = np.concatenate(list(d_x if kind == "x" else d_y), axis=1)  # (256, all neurons)
    write = np.maximum(np.linalg.norm(e, axis=1), 1e-12)
    read = np.maximum(np.linalg.norm(d, axis=0), 1e-12)
    return (e @ d) / write[:, None] / read[None, :]


def top_edges(matrix, count):
    """Return the rows and columns of the `count` largest entries that are not on the diagonal."""
    values = np.array(matrix, dtype=np.float64, copy=True)
    np.fill_diagonal(values, -np.inf)
    flat = np.argpartition(values.ravel(), -count)[-count:]
    return np.unravel_index(flat, values.shape)


def louvain_seeds():
    return [int(seed) for seed in samples.generator("graph").integers(0, 2**31, LOUVAIN_SEEDS)]


def touched(rows, columns):
    """Return the number of neurons with at least one edge."""
    return len(np.union1d(rows, columns))


def modularity(size, rows, columns, seeds):
    """Return the best directed modularity over the seeds, and the number of its communities."""
    graph = nx.DiGraph()
    graph.add_nodes_from(range(size))
    graph.add_edges_from(zip(np.asarray(rows).tolist(), np.asarray(columns).tolist(), strict=True))
    best, communities = -1.0, 0
    for seed in seeds:
        found = nx.community.louvain_communities(graph, seed=seed)
        value = nx.community.modularity(graph, found)
        if value > best:
            best, communities = value, len(found)
    return float(best), int(communities)


def relabel(size, rows, columns, random, tie_random=None):
    """Return the readers after a random permutation inside bins of neurons with the same in-degree.

    The bins have STRATUM neurons in the order of the in-degree. Equal in-degrees get a random
    order from `tie_random`. Thus the same `tie_random` gives the same bins for each draw. The
    neurons with no in-edge make their own bins. The permutation of each bin comes from
    `swap_chain`. Thus the null graphs have no self-loop, as the graphs of `top_edges`.
    """
    rows, columns = np.asarray(rows), np.asarray(columns)
    in_degree = np.bincount(columns, minlength=size)
    tie_random = random if tie_random is None else tie_random
    order = np.lexsort((tie_random.random(size), in_degree))
    edges = set(zip(rows.tolist(), columns.tolist(), strict=True))
    permutation = np.arange(size)
    for group in (order[in_degree[order] == 0], order[in_degree[order] > 0]):
        for start in range(0, len(group), STRATUM):
            block = group[start : start + STRATUM]
            permutation[block] = swap_chain(block.tolist(), edges, random)
    return permutation[columns]


def swap_chain(block, edges, random):
    """Return the new labels of the neurons in `block`: a random permutation with no self-loop.

    Reader i with the new label j makes the edge (j, i) a self-loop. Thus reader i cannot get
    label j if the edge (j, i) is in `edges`. The chain starts with the old labels. At each of
    SWAPS steps, two random readers swap their labels if the swap makes no self-loop. In the
    stationary distribution of the chain, each permutation that the swaps can reach has the same
    probability. A permutation of the full bin with a test for self-loops can need too many
    tries: some bins of the y graphs hold hubs with many edges between them.
    """
    allowed = [[(j, i) not in edges for j in block] for i in block]
    labels = list(range(len(block)))
    for a, b in random.integers(0, len(block), (SWAPS, 2)).tolist():
        if allowed[a][labels[b]] and allowed[b][labels[a]]:
            labels[a], labels[b] = labels[b], labels[a]
    return [block[j] for j in labels]


def random_edges(size, count, random):
    """Return `count` different random directed edges with no self-loop: the graph G(n, m)."""
    chosen = set()
    while len(chosen) < count:
        rows, columns = random.integers(0, size, (2, 2 * count))
        for row, column in zip(rows.tolist(), columns.tolist(), strict=True):
            if row != column:
                chosen.add((row, column))
                if len(chosen) == count:
                    break
    edges = np.array(sorted(chosen))
    return edges[:, 0], edges[:, 1]


def draw_generator(*key):
    return np.random.Generator(np.random.PCG64([samples.SEEDS["graph"], *key]))


def null_q(task):
    """Return Q of one null draw and the number of its neurons with an edge.

    `task` is (kind of null, size, rows, columns, key).
    """
    kind, size, rows, columns, key = task
    random = draw_generator(*key)
    if kind == "relabel":
        # The bins come from the key without the draw number: the same bins for all draws.
        columns = relabel(size, rows, columns, random, draw_generator(*key[:-1]))
    elif kind == "gnm":
        rows, columns = random_edges(size, len(rows), random)
    elif kind == "product":
        first, second = random.normal(size=(2, size, 256))
        rows, columns = top_edges(first @ second.T, len(rows))
    return modularity(size, rows, columns, louvain_seeds())[0], touched(rows, columns)


def run_tasks(tasks, workers=None):
    workers = workers or min(32, os.cpu_count() or 1)
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        return list(pool.map(null_q, tasks, chunksize=4))


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)), "draws": len(values)}


def question_5_graph(official, untrained, relabels=RELABELS, random_draws=RANDOM_DRAWS):
    """Return the graph part of question 5. The models are `BDH` modules."""
    seeds = louvain_seeds()
    weights = {"official": weights_of(official), "untrained": weights_of(untrained)}
    size = weights["official"][0].shape[-1]
    out = {"edges": EDGES_PER_HEAD, "neurons_per_head": size, "heads": {}}
    tasks, places = [], []
    graphs = {}
    for kind in ("x", "y"):
        for head in range(HEADS):
            rows, columns = top_edges(head_matrix(weights["official"], kind, head), EDGES_PER_HEAD)
            graphs[(kind, head)] = (rows, columns)
            for draw in range(relabels):
                key = (0 if kind == "x" else 1, head, draw)
                tasks.append(("relabel", size, rows, columns, key))
                places.append((kind, head))
    for kind_number, null in enumerate(("gnm", "product")):
        for draw in range(random_draws):
            tasks.append((null, size, np.zeros(EDGES_PER_HEAD, int), None, (9, kind_number, draw)))
            places.append(null)
    found = run_tasks(tasks)
    random_q = {}
    for null in ("gnm", "product"):
        values = [v for v, p in zip(found, places, strict=True) if p == null]
        random_q[null] = mean_sd([q for q, _ in values]) | {
            "neurons_with_edges_mean": float(np.mean([n for _, n in values]))}
    out["random_baselines"] = random_q
    rules = {}
    for kind in ("x", "y"):
        p_values, heads = [], []
        for head in range(HEADS):
            q, communities = modularity(size, *graphs[(kind, head)], seeds)
            draws = np.array([v[0] for v, p in zip(found, places, strict=True)
                              if p == (kind, head)])
            untrained = top_edges(head_matrix(weights["untrained"], kind, head), EDGES_PER_HEAD)
            untrained_q = modularity(size, *untrained, seeds)[0]
            p = (1 + int((draws >= q).sum())) / (1 + len(draws))
            baselines = [random_q["gnm"]["mean"], random_q["product"]["mean"], untrained_q,
                         float(draws.mean())]
            heads.append({
                "q": q, "communities": communities, "untrained_q": untrained_q,
                "neurons_with_edges": touched(*graphs[(kind, head)]),
                "untrained_neurons_with_edges": touched(*untrained),
                "relabel": mean_sd(draws), "relabel_p": p,
                "modular_descriptive": bool(q >= max(baselines) + MODULAR_MARGIN),
            })
            p_values.append(p)
        out["heads"][kind] = heads
        order = np.argsort(p_values, kind="stable")
        combined = min(1.0, 2 * p_values[order[2]])
        margins = all(heads[h]["q"] >= heads[h]["relabel"]["mean"] + RELABEL_MARGIN
                      for h in order[:3])
        rules[f"T{2 if kind == 'x' else 3}_{kind}_neuron_level_part"] = {
            "partial_conjunction_p": combined,
            "level": 0.05 / TESTS_5,
            "answer": bool(combined <= 0.05 / TESTS_5 and margins),
        }
    out["rules"] = rules
    return out


def secondary_graph(official, relabels=SECONDARY_RELABELS):
    """Return the descriptive graph of all neurons in the cosine form, with the relabel null."""
    weights = weights_of(official)
    seeds = louvain_seeds()
    out = {}
    for number, kind in enumerate(("x", "y")):
        matrix = full_cosine_matrix(weights, kind)
        size = len(matrix)
        count = int(round(SECONDARY_EDGES_PER_NEURON * size))
        rows, columns = top_edges(matrix, count)
        q, communities = modularity(size, rows, columns, seeds)
        tasks = [("relabel", size, rows, columns, (5, number, draw)) for draw in range(relabels)]
        out[kind] = {"edges": count, "q": q, "communities": communities,
                     "relabel": mean_sd([q for q, _ in run_tasks(tasks)])}
    return out
