"""Step 4: Vector and scalar network propagation engine.

Random walk with restart for vector-valued and scalar-valued node features
through protein interaction networks.
"""

import numpy as np
from scipy import sparse


def propagate_vectors(adjacency_matrix, node_vectors_matrix, alpha=0.25, max_iter=100, tol=1e-6):
    """
    Random walk with restart for vector-valued node features.

    Uses sparse matrix operations for efficiency.

    Math: V_{t+1} = (1 - alpha) * W_norm @ V_t + alpha * V_0
    where W_norm is row-normalised weighted adjacency matrix,
    V_t is the N x 480 matrix of current node vectors,
    V_0 is the N x 480 matrix of initial node vectors (variant effects),
    alpha is the restart probability.

    Args:
        adjacency_matrix: scipy sparse matrix (N x N), weighted
        node_vectors_matrix: numpy array (N x D), initial vectors
        alpha: restart probability (0.25 = 25% chance of returning to original)
        max_iter: maximum iterations
        tol: convergence threshold (max L2 norm of per-node change)

    Returns:
        propagated_matrix: numpy array (N x D), propagated vectors
        n_iterations: number of iterations to converge
        max_change: final maximum per-node L2 change
    """
    N = adjacency_matrix.shape[0]
    V_0 = node_vectors_matrix.copy()

    # Row-normalise adjacency matrix
    W = adjacency_matrix.tocsr().astype(np.float64)
    row_sums = np.array(W.sum(axis=1)).flatten()
    # Handle isolated nodes (zero degree)
    row_sums[row_sums == 0] = 1.0
    inv_row_sums = sparse.diags(1.0 / row_sums)
    W_norm = inv_row_sums @ W

    V_t = V_0.copy()
    coeff = 1.0 - alpha

    for iteration in range(1, max_iter + 1):
        V_next = coeff * (W_norm @ V_t) + alpha * V_0
        # Convergence check: max L2 norm of per-node change
        diff = V_next - V_t
        per_node_change = np.sqrt(np.sum(diff ** 2, axis=1))
        max_change = np.max(per_node_change)
        V_t = V_next
        if max_change < tol:
            return V_t, iteration, max_change

    return V_t, max_iter, max_change


def propagate_scalar(adjacency_matrix, node_scores, alpha=0.25, max_iter=100, tol=1e-6):
    """
    Same as propagate_vectors but node_scores is N x 1 (scalar values).

    Args:
        adjacency_matrix: scipy sparse matrix (N x N), weighted
        node_scores: numpy array (N,) or (N, 1), initial scores
        alpha: restart probability
        max_iter: maximum iterations
        tol: convergence threshold

    Returns:
        propagated_scores: numpy array (N,), propagated scores
        n_iterations: number of iterations to converge
        max_change: final maximum change
    """
    if node_scores.ndim == 1:
        node_scores = node_scores.reshape(-1, 1)
    result, n_iter, max_change = propagate_vectors(
        adjacency_matrix, node_scores, alpha=alpha, max_iter=max_iter, tol=tol
    )
    return result.flatten(), n_iter, max_change


def graph_to_sparse(graph, node_list):
    """Convert NetworkX graph to scipy sparse matrix given ordered node list.

    Args:
        graph: NetworkX graph with 'weight' edge attributes
        node_list: ordered list of node IDs

    Returns:
        adjacency_matrix: scipy sparse CSR matrix (N x N)
    """
    node_idx = {node: i for i, node in enumerate(node_list)}
    N = len(node_list)
    rows, cols, data = [], [], []
    for u, v, w in graph.edges(data='weight', default=1.0):
        if u in node_idx and v in node_idx:
            i, j = node_idx[u], node_idx[v]
            rows.extend([i, j])
            cols.extend([j, i])
            data.extend([w, w])
    A = sparse.csr_matrix((data, (rows, cols)), shape=(N, N))
    return A
