import numpy as np
import open3d as o3d


def prepare_casing_normals(pcd, k_neighbors: int = 30):
    """
    Processa a nuvem de pontos para calcular e orientar consistentemente os vetores normais
    caso não estejam presentes.
    """
    if not pcd.has_normals():
        print(f"\n[CASING Geometry] Estimando vetores normais (k={k_neighbors})...")
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k_neighbors)
        )
        pcd.orient_normals_consistent_tangent_plane(k=k_neighbors)
        print("-> Normais estimadas e orientadas com sucesso.")
    else:
        print("-> A nuvem de pontos já possui normais.")
    return pcd


def add_gaussian_noise(pcd, std_dev: float = 0.01):
    """Adiciona ruído gaussiano às coordenadas da nuvem de pontos."""
    points = np.asarray(pcd.points)
    noise = np.random.normal(0, std_dev, size=points.shape)
    pcd.points = o3d.utility.Vector3dVector(points + noise)
    return pcd
