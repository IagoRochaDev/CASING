import gudhi
import numpy as np


def compute_persistence_diagram(distance_matrix):
    """
    Calcula o diagrama de persistência (até dimensão 1) do complexo de Vietoris-Rips
    associado à matriz de distâncias do grafo.
    """
    rips_complex = gudhi.RipsComplex(
        distance_matrix=distance_matrix, max_edge_length=np.inf
    )
    simplex_tree = rips_complex.create_simplex_tree(max_dimension=1)
    return simplex_tree.persistence()
