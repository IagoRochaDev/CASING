import numpy as np
import open3d as o3d


def readPointCloud(filename: str):
    """
    Carrega uma nuvem de pontos 3D usando Open3D a partir de um arquivo (.ply, .pcd, .xyz, etc.).
    Retorna os pontos (Nx3), normais (Nx3) e o objeto PointCloud.
    """
    pcd = o3d.io.read_point_cloud(filename)
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals) if pcd.has_normals() else np.empty((0, 3))
    print(f"PointCloud carregada de {filename}: {len(points)} pontos.")
    return points, normals, pcd


def generateCubePointCloud(n_points_per_face: int = 150, noise_std: float = 0.0):
    """
    Gera uma nuvem de pontos sintética para um cubo 3D [0, 1]^3 com 6 faces bem definidas
    e normais analíticas unitárias.
    Permite adicionar opcionalmente ruído gaussiano para simulação de dados de scanner.
    """
    faces_pts = []
    faces_normals = []

    face_configs = [
        (2, 0.0, [0.0, 0.0, -1.0]),  # Face Z = 0
        (2, 1.0, [0.0, 0.0, 1.0]),   # Face Z = 1
        (0, 0.0, [-1.0, 0.0, 0.0]),  # Face X = 0
        (0, 1.0, [1.0, 0.0, 0.0]),   # Face X = 1
        (1, 0.0, [0.0, -1.0, 0.0]),  # Face Y = 0
        (1, 1.0, [0.0, 1.0, 0.0]),   # Face Y = 1
    ]

    for axis, val, norm in face_configs:
        pts = np.random.uniform(0.02, 0.98, size=(n_points_per_face, 3))
        pts[:, axis] = val
        if noise_std > 0.0:
            noise = np.random.normal(0, noise_std, size=pts.shape)
            pts += noise
        faces_pts.append(pts)
        faces_normals.append(np.tile(norm, (len(pts), 1)))

    points = np.vstack(faces_pts)
    normals = np.vstack(faces_normals)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.normals = o3d.utility.Vector3dVector(normals)

    print(f"Cubo 3D sintético gerado: {len(points)} pontos ({n_points_per_face} por face).")
    return points, normals, pcd
