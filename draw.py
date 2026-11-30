import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d


def drawPointCloudClusters(
    pcd,
    n_components: int,
    labels: np.ndarray,
    window_name: str = "CASING 3D Clusters",
    show_normals: bool = False
):
    """
    Renderiza uma nuvem de pontos 3D no Open3D, atribuindo uma cor distinta para cada cluster.
    """
    n_colors = 10 if n_components <= 10 else 20
    cmap = plt.colormaps["tab10" if n_components <= 10 else "tab20"]
    colors = cmap(labels % n_colors)[:, :3]

    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries(
        [pcd],
        window_name=window_name,
        point_show_normal=show_normals,
        width=1024,
        height=768
    )
