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
    """
    Adiciona ruído gaussiano aos vetores normais da nuvem de pontos.

    O ruído é aplicado independentemente às três componentes
    de cada vetor normal. Após a perturbação, os vetores são
    normalizados para preservar seu módulo unitário.
    """
    if not pcd.has_normals():
        raise ValueError(
            "A nuvem de pontos precisa possuir normais antes da aplicação do ruído."
        )

    normals = np.asarray(pcd.normals).copy()

    noise = np.random.normal(
        loc=0.0,
        scale=std_dev,
        size=normals.shape
    )

    noisy_normals = normals + noise

    # Normalização dos vetores
    norms = np.linalg.norm(
        noisy_normals,
        axis=1,
        keepdims=True
    )

    norms = np.maximum(norms, 1e-12)

    noisy_normals = noisy_normals / norms

    pcd.normals = o3d.utility.Vector3dVector(noisy_normals)

    return pcd