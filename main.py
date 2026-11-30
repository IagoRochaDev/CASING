import numpy as np


def extractSINGEdges(dist_mat, epsilon: float = 1.0):
    """
    Extrai as arestas estáveis do grafo SING/CASING a partir da matriz de distâncias
    simétrica, mantendo pares (i, j) com dist_mat[i, j] <= epsilon.
    """
    n_points = len(dist_mat)
    edges = []
    adj_mat = np.zeros((n_points, n_points))

    for i in range(n_points):
        for j in range(i):
            if dist_mat[i][j] <= epsilon:
                edges.append((i, j))
                adj_mat[i][j] = 1
                adj_mat[j][i] = 1

    return edges, adj_mat