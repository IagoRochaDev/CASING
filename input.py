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


def _build_point_cloud(points: np.ndarray, normals: np.ndarray):
    """Constrói e retorna (points, normals, o3d.geometry.PointCloud)."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.normals = o3d.utility.Vector3dVector(normals)
    return points, normals, pcd


def _apply_noise(points: np.ndarray, noise_std: float) -> np.ndarray:
    """Aplica ruído gaussiano isotrópico às coordenadas dos pontos quando noise_std > 0."""
    if noise_std > 0.0:
        return points + np.random.normal(0.0, noise_std, size=points.shape)
    return points


def _distribute_counts(total_points: int, weights) -> list[int]:
    """Distribui total_points proporcionalmente aos pesos garantindo soma exata."""
    weights_arr = np.asarray(weights, dtype=float)
    weights_arr = weights_arr / weights_arr.sum()
    raw = weights_arr * total_points
    counts = np.floor(raw).astype(int)
    if total_points >= len(weights_arr):
        for i in range(len(counts)):
            if counts[i] == 0:
                counts[i] = 1
    diff = total_points - int(counts.sum())
    remainders = raw - counts
    if diff > 0:
        for idx in np.argsort(-remainders)[:diff]:
            counts[idx] += 1
    elif diff < 0:
        for idx in np.argsort(remainders):
            if counts[idx] > 1 and diff < 0:
                take = min(int(counts[idx]) - 1, -diff)
                counts[idx] -= take
                diff += take
    return counts.tolist()


def _sample_triangle(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, n_points: int, margin: float = 0.03) -> np.ndarray:
    """Amostra pontos uniformemente no interior de um triângulo com margem das arestas."""
    r1 = np.random.uniform(0.0, 1.0, n_points)
    r2 = np.random.uniform(0.0, 1.0, n_points)
    mask = (r1 + r2) > 1.0
    r1[mask] = 1.0 - r1[mask]
    r2[mask] = 1.0 - r2[mask]

    w0 = margin + (1.0 - 3.0 * margin) * (1.0 - r1 - r2)
    w1 = margin + (1.0 - 3.0 * margin) * r1
    w2 = margin + (1.0 - 3.0 * margin) * r2
    return w0[:, None] * v0 + w1[:, None] * v1 + w2[:, None] * v2


def _sample_rectangle(origin: np.ndarray, u_vec: np.ndarray, v_vec: np.ndarray,
                      n_points: int, margin: float = 0.02) -> np.ndarray:
    """Amostra pontos uniformemente no interior de um paralelogramo/retângulo."""
    u = np.random.uniform(margin, 1.0 - margin, n_points)
    v = np.random.uniform(margin, 1.0 - margin, n_points)
    return origin + u[:, None] * u_vec + v[:, None] * v_vec


def _sample_disk(z_val: float, radius: float, n_points: int, normal_z: float,
                 margin_ratio: float = 0.96) -> tuple[np.ndarray, np.ndarray]:
    """Amostra pontos uniformemente em um disco horizontal z = z_val."""
    r = margin_ratio * radius * np.sqrt(np.random.uniform(0.0, 1.0, n_points))
    theta = np.random.uniform(0.0, 2.0 * np.pi, n_points)
    pts = np.column_stack([r * np.cos(theta), r * np.sin(theta), np.full(n_points, z_val)])
    norms = np.tile([0.0, 0.0, normal_z], (n_points, 1))
    return pts, norms


def _outward_triangle_normal(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, interior_point: np.ndarray) -> np.ndarray:
    """Calcula a normal unitária de um triângulo apontando para fora em relação a interior_point."""
    normal = np.cross(v1 - v0, v2 - v0)
    normal = normal / np.linalg.norm(normal)
    centroid = (v0 + v1 + v2) / 3.0
    if np.dot(normal, centroid - interior_point) < 0.0:
        normal = -normal
    return normal


def _sample_triangulated_polyhedron(vertices: np.ndarray, faces: list[tuple[int, int, int]],
                                    counts: list[int], interior_point: np.ndarray,
                                    noise_std: float = 0.0, margin: float = 0.03):
    """Amostra pontos e normais analíticas em poliedros de faces triangulares."""
    faces_pts = []
    faces_normals = []
    for (a, b, c), n_pts in zip(faces, counts):
        v0, v1, v2 = vertices[a], vertices[b], vertices[c]
        pts = _apply_noise(_sample_triangle(v0, v1, v2, n_pts, margin=margin), noise_std)
        norm = _outward_triangle_normal(v0, v1, v2, interior_point)
        faces_pts.append(pts)
        faces_normals.append(np.tile(norm, (n_pts, 1)))
    return np.vstack(faces_pts), np.vstack(faces_normals)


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


def generateTetrahedronPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera um tetraedro regular com 4 faces triangulares e normais analíticas."""
    vertices = np.array([
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ], dtype=float) * 0.5
    faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    counts = _distribute_counts(num_points, [1] * 4) if num_points is not None else [n_points_per_face] * 4

    points, normals = _sample_triangulated_polyhedron(
        vertices, faces, counts, interior_point=np.zeros(3), noise_std=noise_std
    )
    print(f"Tetraedro 3D sintético gerado: {len(points)} pontos (4 faces).")
    return _build_point_cloud(points, normals)


def generateOctahedronPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera um octaedro regular com 8 faces triangulares e normais analíticas."""
    vertices = np.array([
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ], dtype=float) * 0.6
    faces = [
        (0, 2, 4), (0, 4, 3), (0, 3, 5), (0, 5, 2),
        (1, 4, 2), (1, 3, 4), (1, 5, 3), (1, 2, 5),
    ]
    counts = _distribute_counts(num_points, [1] * 8) if num_points is not None else [n_points_per_face] * 8

    points, normals = _sample_triangulated_polyhedron(
        vertices, faces, counts, interior_point=np.zeros(3), noise_std=noise_std
    )
    print(f"Octaedro 3D sintético gerado: {len(points)} pontos (8 faces).")
    return _build_point_cloud(points, normals)


def generatePyramidPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera uma pirâmide de base quadrada (5 faces: 1 base + 4 faces laterais)."""
    base_verts = [
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    ]
    apex = np.array([0.5, 0.5, 1.0])
    interior = np.array([0.5, 0.5, 0.25])
    counts = _distribute_counts(num_points, [1] * 5) if num_points is not None else [n_points_per_face] * 5

    faces_pts = []
    faces_normals = []

    base_pts = _sample_rectangle(base_verts[0], np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), counts[0])
    faces_pts.append(_apply_noise(base_pts, noise_std))
    faces_normals.append(np.tile([0.0, 0.0, -1.0], (counts[0], 1)))

    for idx in range(4):
        v0 = base_verts[idx]
        v1 = base_verts[(idx + 1) % 4]
        n_pts = counts[idx + 1]
        pts = _apply_noise(_sample_triangle(v0, v1, apex, n_pts), noise_std)
        norm = _outward_triangle_normal(v0, v1, apex, interior)
        faces_pts.append(pts)
        faces_normals.append(np.tile(norm, (n_pts, 1)))

    points = np.vstack(faces_pts)
    normals = np.vstack(faces_normals)
    print(f"Pirâmide 3D sintética gerada: {len(points)} pontos (5 faces).")
    return _build_point_cloud(points, normals)


def generatePrismPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera um prisma triangular reto (5 faces: 2 bases triangulares + 3 faces laterais)."""
    angles = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    radius = 0.55
    tri_xy = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    counts = _distribute_counts(num_points, [1] * 5) if num_points is not None else [n_points_per_face] * 5

    faces_pts = []
    faces_normals = []

    for idx, (z_val, nz) in enumerate([(0.0, -1.0), (1.0, 1.0)]):
        v0 = np.array([tri_xy[0, 0], tri_xy[0, 1], z_val])
        v1 = np.array([tri_xy[1, 0], tri_xy[1, 1], z_val])
        v2 = np.array([tri_xy[2, 0], tri_xy[2, 1], z_val])
        pts = _apply_noise(_sample_triangle(v0, v1, v2, counts[idx]), noise_std)
        faces_pts.append(pts)
        faces_normals.append(np.tile([0.0, 0.0, nz], (counts[idx], 1)))

    for k in range(3):
        a = tri_xy[k]
        b = tri_xy[(k + 1) % 3]
        n_pts = counts[k + 2]
        origin = np.array([a[0], a[1], 0.0])
        u_vec = np.array([b[0] - a[0], b[1] - a[1], 0.0])
        v_vec = np.array([0.0, 0.0, 1.0])
        pts = _apply_noise(_sample_rectangle(origin, u_vec, v_vec, n_pts), noise_std)
        midpoint = (a + b) / 2.0
        norm = np.array([midpoint[0], midpoint[1], 0.0])
        norm = norm / np.linalg.norm(norm)
        faces_pts.append(pts)
        faces_normals.append(np.tile(norm, (n_pts, 1)))

    points = np.vstack(faces_pts)
    normals = np.vstack(faces_normals)
    print(f"Prisma triangular 3D sintético gerado: {len(points)} pontos (5 faces).")
    return _build_point_cloud(points, normals)


def generateLBlockPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera um bloco em L não-convexo com 8 faces planas (quinas convexas e côncavas)."""
    counts = _distribute_counts(num_points, [1] * 8) if num_points is not None else [n_points_per_face] * 8
    faces_pts = []
    faces_normals = []

    for idx, (z_val, nz) in enumerate([(0.0, -1.0), (1.0, 1.0)]):
        cap_pts = []
        n_cap = counts[idx]
        while len(cap_pts) < n_cap:
            xy = np.random.uniform(0.02, 0.98, 2)
            if not (xy[0] > 0.48 and xy[1] > 0.48):
                cap_pts.append([xy[0], xy[1], z_val])
        faces_pts.append(_apply_noise(np.array(cap_pts), noise_std))
        faces_normals.append(np.tile([0.0, 0.0, nz], (n_cap, 1)))

    rect_faces = [
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), [-1.0, 0.0, 0.0]),
        (np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), [0.0, -1.0, 0.0]),
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.5, 0.0]), np.array([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]),
        (np.array([0.5, 0.5, 0.0]), np.array([0.5, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0]),
        (np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.5, 0.0]), np.array([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]),
        (np.array([0.0, 1.0, 0.0]), np.array([0.5, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0]),
    ]
    for idx, (origin, u_vec, v_vec, norm) in enumerate(rect_faces):
        n_pts = counts[idx + 2]
        pts = _apply_noise(_sample_rectangle(origin, u_vec, v_vec, n_pts), noise_std)
        faces_pts.append(pts)
        faces_normals.append(np.tile(norm, (n_pts, 1)))

    points = np.vstack(faces_pts)
    normals = np.vstack(faces_normals)
    print(f"Bloco em L 3D sintético gerado: {len(points)} pontos (8 faces).")
    return _build_point_cloud(points, normals)


def generateCylinderPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera um cilindro fechado (2 tampas circulares + 1 superfície lateral curva)."""
    radius, height = 0.5, 1.0
    total = num_points if num_points is not None else 6 * n_points_per_face
    # Área tampa = pi*R^2, área lateral = 2*pi*R*H = 4 * área tampa
    n_bottom, n_top, n_lat = _distribute_counts(total, [1.0, 1.0, 4.0])

    pts_b, norms_b = _sample_disk(0.0, radius, n_bottom, -1.0)
    pts_t, norms_t = _sample_disk(height, radius, n_top, 1.0)

    theta = np.random.uniform(0.0, 2.0 * np.pi, n_lat)
    z = np.random.uniform(0.02 * height, 0.98 * height, n_lat)
    pts_l = np.column_stack([radius * np.cos(theta), radius * np.sin(theta), z])
    norms_l = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n_lat)])

    points = _apply_noise(np.vstack([pts_b, pts_t, pts_l]), noise_std)
    normals = np.vstack([norms_b, norms_t, norms_l])
    print(f"Cilindro 3D sintético gerado: {len(points)} pontos (2 tampas + lateral).")
    return _build_point_cloud(points, normals)


def generateConePointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera um cone fechado (1 base circular + 1 superfície lateral cônica)."""
    radius, height = 0.5, 1.0
    total = num_points if num_points is not None else 6 * n_points_per_face
    slant = np.hypot(radius, height)
    # Área base = pi*R^2, área lateral = pi*R*slant
    n_base, n_lat = _distribute_counts(total, [radius, slant])

    pts_base, norms_base = _sample_disk(0.0, radius, n_base, -1.0)

    s = np.sqrt(np.random.uniform(0.08 ** 2, 0.97 ** 2, n_lat))
    theta = np.random.uniform(0.0, 2.0 * np.pi, n_lat)
    pts_lat = np.column_stack([s * radius * np.cos(theta), s * radius * np.sin(theta), height * (1.0 - s)])
    norms_raw = np.column_stack([height * np.cos(theta), height * np.sin(theta), np.full(n_lat, radius)])
    norms_lat = norms_raw / np.linalg.norm(norms_raw, axis=1, keepdims=True)

    points = _apply_noise(np.vstack([pts_base, pts_lat]), noise_std)
    normals = np.vstack([norms_base, norms_lat])
    print(f"Cone 3D sintético gerado: {len(points)} pontos (base + lateral).")
    return _build_point_cloud(points, normals)


def generateSpherePointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera uma esfera 3D de raio 0.5 com amostragem uniforme de área e normais analíticas."""
    total = num_points if num_points is not None else 6 * n_points_per_face
    radius = 0.5
    z = np.random.uniform(-1.0, 1.0, total)
    theta = np.random.uniform(0.0, 2.0 * np.pi, total)
    r_xy = np.sqrt(1.0 - z ** 2)

    normals = np.column_stack([r_xy * np.cos(theta), r_xy * np.sin(theta), z])
    points = _apply_noise(radius * normals, noise_std)
    print(f"Esfera 3D sintética gerada: {len(points)} pontos.")
    return _build_point_cloud(points, normals)


def generateTorusPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera um toro 3D (R=0.5, r=0.2) com amostragem uniforme de área e normais analíticas."""
    total = num_points if num_points is not None else 6 * n_points_per_face
    major_r, minor_r = 0.5, 0.2
    pts_list = []
    norms_list = []

    while len(pts_list) < total:
        theta = np.random.uniform(0.0, 2.0 * np.pi)
        phi = np.random.uniform(0.0, 2.0 * np.pi)
        if np.random.uniform(0.0, 1.0) <= (major_r + minor_r * np.cos(phi)) / (major_r + minor_r):
            ring = major_r + minor_r * np.cos(phi)
            pts_list.append([ring * np.cos(theta), ring * np.sin(theta), minor_r * np.sin(phi)])
            norms_list.append([np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)])

    points = _apply_noise(np.array(pts_list), noise_std)
    normals = np.array(norms_list)
    print(f"Toro 3D sintético gerado: {len(points)} pontos.")
    return _build_point_cloud(points, normals)


def generateTesseractPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """
    Gera a projeção perspectiva 4D->3D (diagrama de Schlegel) de um hipercubo/cubo 4D [-1, 1]^4,
    com suas 24 faces quadradas/trapezoidais (6 do cubo interno, 6 do cubo externo e 12 faces de conexão).
    """
    total = num_points if num_points is not None else 8 * n_points_per_face
    w_cam, focal_d = 2.4, 1.4

    def _project_4d(pts4: np.ndarray) -> np.ndarray:
        scale = focal_d / (w_cam - pts4[:, 3:4])
        return pts4[:, :3] * scale

    faces, areas, is_inner = [], [], []
    for a1 in range(4):
        for a2 in range(a1 + 1, 4):
            free = [k for k in range(4) if k != a1 and k != a2]
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    corners4 = []
                    for u, v in [(-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)]:
                        c = np.zeros(4)
                        c[a1] = s1
                        c[a2] = s2
                        c[free[0]] = u
                        c[free[1]] = v
                        corners4.append(c)
                    c3 = _project_4d(np.array(corners4))
                    a_pt, b_pt, c_pt, d_pt = c3[0], c3[1], c3[2], c3[3]
                    area = 0.5 * (
                        np.linalg.norm(np.cross(b_pt - a_pt, c_pt - a_pt))
                        + np.linalg.norm(np.cross(c_pt - a_pt, d_pt - a_pt))
                    )
                    faces.append((a_pt, b_pt, c_pt, d_pt))
                    areas.append(area)
                    is_inner.append(a2 == 3 and s2 == -1.0)

    counts = _distribute_counts(total, areas)
    all_pts, all_norms = [], []
    for (a_pt, b_pt, c_pt, d_pt), n_pts, inner in zip(faces, counts, is_inner):
        normal = np.cross(b_pt - a_pt, c_pt - a_pt)
        normal = normal / np.linalg.norm(normal)
        center = 0.25 * (a_pt + b_pt + c_pt + d_pt)
        if np.dot(normal, center) < 0.0:
            normal = -normal
        if inner:
            normal = -normal

        u = np.random.uniform(0.05, 0.95, n_pts)
        v = np.random.uniform(0.05, 0.95, n_pts)
        pts_face = (
            ((1.0 - u) * (1.0 - v))[:, None] * a_pt
            + ((1.0 - u) * v)[:, None] * b_pt
            + (u * v)[:, None] * c_pt
            + (u * (1.0 - v))[:, None] * d_pt
        )
        all_pts.append(_apply_noise(pts_face * 0.5, noise_std))
        all_norms.append(np.tile(normal, (n_pts, 1)))

    points = np.vstack(all_pts)
    normals = np.vstack(all_norms)
    print(f"Cubo 4D (Tesseract) projetado em 3D gerado: {len(points)} pontos (24 faces).")
    return _build_point_cloud(points, normals)


def _rot_x(angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


class _EllipsoidPart:
    """Superfície elipsoidal paramétrica com normal analítica e teste de interior."""

    def __init__(self, center, radii, rot=None):
        self.center = np.asarray(center, dtype=float)
        self.radii = np.asarray(radii, dtype=float)
        self.rot = np.eye(3) if rot is None else np.asarray(rot, dtype=float)

    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        z = np.random.uniform(-1.0, 1.0, n)
        th = np.random.uniform(0.0, 2.0 * np.pi, n)
        r_xy = np.sqrt(1.0 - z ** 2)
        unit = np.column_stack([r_xy * np.cos(th), r_xy * np.sin(th), z])
        local_pts = unit * self.radii
        local_norms = unit / self.radii
        local_norms /= np.linalg.norm(local_norms, axis=1, keepdims=True)
        return local_pts @ self.rot.T + self.center, local_norms @ self.rot.T

    def inside_mask(self, pts: np.ndarray, margin: float = 0.96) -> np.ndarray:
        local = (pts - self.center) @ self.rot
        return np.sum((local / self.radii) ** 2, axis=1) < (margin ** 2)

    @property
    def area(self) -> float:
        a, b, c = self.radii
        p = 1.6075
        return 4.0 * np.pi * (((a * b) ** p + (a * c) ** p + (b * c) ** p) / 3.0) ** (1.0 / p)


class _ConePart:
    """Cone elíptico orientado com normal analítica e teste de interior."""

    def __init__(self, base_center, tip, rx: float, ry: float | None = None):
        self.base = np.asarray(base_center, dtype=float)
        self.tip = np.asarray(tip, dtype=float)
        self.rx = float(rx)
        self.ry = float(rx if ry is None else ry)
        axis = self.tip - self.base
        self.height = float(np.linalg.norm(axis))
        w = axis / self.height
        ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(w, ref)
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
        self.basis = np.column_stack([u, v, w])

    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        s = np.sqrt(np.random.uniform(0.10 ** 2, 0.98 ** 2, n))
        th = np.random.uniform(0.0, 2.0 * np.pi, n)
        local_pts = np.column_stack([s * self.rx * np.cos(th), s * self.ry * np.sin(th), self.height * (1.0 - s)])
        ds = np.column_stack([self.rx * np.cos(th), self.ry * np.sin(th), np.full(n, -self.height)])
        dth = np.column_stack([-self.rx * np.sin(th), self.ry * np.cos(th), np.zeros(n)])
        local_norms = np.cross(dth, ds)
        local_norms /= np.linalg.norm(local_norms, axis=1, keepdims=True)
        return local_pts @ self.basis.T + self.base, local_norms @ self.basis.T

    def inside_mask(self, pts: np.ndarray, margin: float = 0.94) -> np.ndarray:
        local = (pts - self.base) @ self.basis
        z = local[:, 2]
        in_z = (z > 0.02 * self.height) & (z < 0.98 * self.height)
        s = np.clip(1.0 - z / self.height, 1e-6, 1.0)
        r2 = (local[:, 0] / (s * self.rx)) ** 2 + (local[:, 1] / (s * self.ry)) ** 2
        return in_z & (r2 < margin ** 2)

    @property
    def area(self) -> float:
        r = 0.5 * (self.rx + self.ry)
        return np.pi * r * np.hypot(r, self.height)


class _CurvedTubePart:
    """Tubo curvo varrido ao longo de uma curva de Bézier cúbica 3D com afilamento."""

    def __init__(self, control_pts, r_start: float, r_end: float, ry_scale: float = 1.0):
        self.ctrl = np.asarray(control_pts, dtype=float)
        self.r_start = float(r_start)
        self.r_end = float(r_end)
        self.ry_scale = float(ry_scale)

    def _eval_curve(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        omt = 1.0 - t
        p = (
            (omt ** 3)[:, None] * self.ctrl[0]
            + (3.0 * (omt ** 2) * t)[:, None] * self.ctrl[1]
            + (3.0 * omt * (t ** 2))[:, None] * self.ctrl[2]
            + (t ** 3)[:, None] * self.ctrl[3]
        )
        dp = (
            (3.0 * (omt ** 2))[:, None] * (self.ctrl[1] - self.ctrl[0])
            + (6.0 * omt * t)[:, None] * (self.ctrl[2] - self.ctrl[1])
            + (3.0 * (t ** 2))[:, None] * (self.ctrl[3] - self.ctrl[2])
        )
        return p, dp

    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        n_cap = max(8, n // 8)
        n_tube = max(1, n - n_cap)
        t = np.random.uniform(0.02, 0.98, n_tube)
        th = np.random.uniform(0.0, 2.0 * np.pi, n_tube)
        centers, tangents = self._eval_curve(t)
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
        ref = np.array([0.0, 1.0, 0.0])
        u = np.cross(tangents, ref)
        u_norm = np.linalg.norm(u, axis=1, keepdims=True)
        u = np.where(u_norm > 1e-4, u / np.maximum(u_norm, 1e-8), np.array([1.0, 0.0, 0.0]))
        v = np.cross(tangents, u)

        r = self.r_start + (self.r_end - self.r_start) * t
        pts_tube = centers + (r * np.cos(th))[:, None] * u + (r * self.ry_scale * np.sin(th))[:, None] * v
        norms_tube = (np.cos(th) * self.ry_scale)[:, None] * u + np.sin(th)[:, None] * v
        norms_tube /= np.linalg.norm(norms_tube, axis=1, keepdims=True)

        end_c, end_dp = self._eval_curve(np.array([1.0]))
        w = end_dp[0] / np.linalg.norm(end_dp[0])
        u0 = np.cross(w, ref)
        u0 /= np.linalg.norm(u0)
        v0 = np.cross(w, u0)
        z_c = np.random.uniform(0.05, 1.0, n_cap)
        th_c = np.random.uniform(0.0, 2.0 * np.pi, n_cap)
        r_xy = np.sqrt(1.0 - z_c ** 2)
        n_cap_arr = (r_xy * np.cos(th_c))[:, None] * u0 + (r_xy * np.sin(th_c))[:, None] * v0 + z_c[:, None] * w
        p_cap_arr = end_c[0] + self.r_end * (
            (r_xy * np.cos(th_c))[:, None] * u0
            + (r_xy * np.sin(th_c) * self.ry_scale)[:, None] * v0
            + z_c[:, None] * w
        )
        return np.vstack([pts_tube, p_cap_arr]), np.vstack([norms_tube, n_cap_arr])

    def inside_mask(self, pts: np.ndarray, margin: float = 0.90) -> np.ndarray:
        ts = np.linspace(0.0, 1.0, 25)
        cs, _ = self._eval_curve(ts)
        rs = self.r_start + (self.r_end - self.r_start) * ts
        dists = np.linalg.norm(pts[:, None, :] - cs[None, :, :], axis=2)
        return np.any(dists < (rs[None, :] * min(1.0, self.ry_scale) * margin), axis=1)

    @property
    def area(self) -> float:
        ts = np.linspace(0.0, 1.0, 25)
        cs, _ = self._eval_curve(ts)
        length = float(np.sum(np.linalg.norm(np.diff(cs, axis=0), axis=1)))
        return 2.0 * np.pi * 0.5 * (self.r_start + self.r_end) * length


def _assemble_organic_parts(parts, total_points: int, min_per_part: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Amostra cada subsuperfície orgânica proporcionalmente à área e remove pontos internos ocultos."""
    areas = np.array([p.area for p in parts], dtype=float)
    raw = (areas / areas.sum()) * total_points
    targets = np.maximum(min_per_part, np.round(raw).astype(int))
    targets = _distribute_counts(total_points, targets)

    all_pts, all_norms = [], []
    for i, part in enumerate(parts):
        target_n = targets[i]
        oversample = int(target_n * 1.8) + 30
        pts, norms = part.sample(oversample)
        keep = np.ones(len(pts), dtype=bool)
        for j, other in enumerate(parts):
            if i != j:
                keep &= ~other.inside_mask(pts)
        pts, norms = pts[keep], norms[keep]
        if len(pts) > target_n:
            pts, norms = pts[:target_n], norms[:target_n]
        if len(pts) > 0:
            all_pts.append(pts)
            all_norms.append(norms)
    return np.vstack(all_pts), np.vstack(all_norms)


def generateCatPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera um modelo 3D orgânico curvo de um gato sentado com normais analíticas."""
    total = num_points if num_points is not None else 7 * n_points_per_face
    parts = [
        _EllipsoidPart([-0.06, 0.0, 0.34], [0.21, 0.19, 0.31], rot=_rot_y(-18)),
        _EllipsoidPart([0.13, 0.0, 0.71], [0.175, 0.185, 0.165]),
        _EllipsoidPart([0.28, 0.0, 0.66], [0.065, 0.075, 0.055]),
        _ConePart([0.12, 0.11, 0.82], [0.14, 0.18, 1.07], rx=0.062, ry=0.085),
        _ConePart([0.12, -0.11, 0.82], [0.14, -0.18, 1.07], rx=0.062, ry=0.085),
        _EllipsoidPart([0.15, 0.09, 0.18], [0.062, 0.058, 0.185]),
        _EllipsoidPart([0.15, -0.09, 0.18], [0.062, 0.058, 0.185]),
        _EllipsoidPart([-0.12, 0.15, 0.14], [0.13, 0.085, 0.13]),
        _EllipsoidPart([-0.12, -0.15, 0.14], [0.13, 0.085, 0.13]),
        _CurvedTubePart(
            [[-0.22, 0.0, 0.12], [-0.48, 0.02, 0.08], [-0.56, 0.10, 0.36], [-0.42, 0.14, 0.60]],
            r_start=0.052, r_end=0.038,
        ),
    ]
    points, normals = _assemble_organic_parts(parts, total, min_per_part=45)
    points = _apply_noise(points, noise_std)
    print(f"Gato 3D orgânico curvo gerado: {len(points)} pontos.")
    return _build_point_cloud(points, normals)


def generateChickenPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera um modelo 3D orgânico curvo de uma galinha com normais analíticas."""
    total = num_points if num_points is not None else 7 * n_points_per_face
    parts = [
        _EllipsoidPart([0.0, 0.0, 0.36], [0.28, 0.21, 0.22], rot=_rot_y(10)),
        _CurvedTubePart(
            [[0.16, 0.0, 0.42], [0.26, 0.0, 0.50], [0.27, 0.0, 0.60], [0.27, 0.0, 0.68]],
            r_start=0.12, r_end=0.088,
        ),
        _EllipsoidPart([0.28, 0.0, 0.72], [0.115, 0.105, 0.105]),
        _ConePart([0.37, 0.0, 0.71], [0.54, 0.0, 0.68], rx=0.050, ry=0.045),
        _EllipsoidPart([0.27, 0.0, 0.84], [0.085, 0.035, 0.055]),
        _EllipsoidPart([-0.02, 0.21, 0.38], [0.18, 0.065, 0.12], rot=_rot_y(12)),
        _EllipsoidPart([-0.02, -0.21, 0.38], [0.18, 0.065, 0.12], rot=_rot_y(12)),
        _CurvedTubePart(
            [[-0.22, 0.0, 0.42], [-0.34, 0.0, 0.52], [-0.42, 0.0, 0.64], [-0.46, 0.0, 0.74]],
            r_start=0.09, r_end=0.115, ry_scale=0.45,
        ),
        _EllipsoidPart([0.02, 0.09, 0.09], [0.042, 0.042, 0.11]),
        _EllipsoidPart([0.02, -0.09, 0.09], [0.042, 0.042, 0.11]),
        _EllipsoidPart([0.05, 0.09, 0.02], [0.08, 0.055, 0.028]),
        _EllipsoidPart([0.05, -0.09, 0.02], [0.08, 0.055, 0.028]),
    ]
    points, normals = _assemble_organic_parts(parts, total, min_per_part=40)
    points = _apply_noise(points, noise_std)
    print(f"Galinha 3D orgânica curva gerada: {len(points)} pontos.")
    return _build_point_cloud(points, normals)


def generateFishPointCloud(n_points_per_face: int = 150, num_points: int | None = None, noise_std: float = 0.0):
    """Gera um modelo 3D orgânico curvo de um peixe nadando em S com barbatanas e normais analíticas."""
    total = num_points if num_points is not None else 7 * n_points_per_face
    n_body = max(1, int(total * 0.62))
    n_fins = max(1, total - n_body)

    u = np.random.uniform(-0.97, 0.97, n_body)
    th = np.random.uniform(0.0, 2.0 * np.pi, n_body)
    prof = np.sqrt(np.maximum(1e-4, 1.0 - u ** 2)) * (0.75 - 0.35 * u)
    ry = 0.14 * prof
    rz = 0.24 * prof
    yc = 0.07 * np.sin(np.pi * u)
    dyc_du = 0.07 * np.pi * np.cos(np.pi * u)

    x = -0.55 * u
    y = yc + ry * np.cos(th)
    z = rz * np.sin(th)
    pts_body = np.column_stack([x, y, z])

    eps = 1e-4
    u2 = np.minimum(0.999, u + eps)
    du = u2 - u
    prof2 = np.sqrt(np.maximum(1e-4, 1.0 - u2 ** 2)) * (0.75 - 0.35 * u2)
    du_vec = np.column_stack([
        np.full(n_body, -0.55),
        dyc_du + ((0.14 * prof2 - ry) / du) * np.cos(th),
        ((0.24 * prof2 - rz) / du) * np.sin(th),
    ])
    dth_vec = np.column_stack([np.zeros(n_body), -ry * np.sin(th), rz * np.cos(th)])
    norms_body = np.cross(dth_vec, du_vec)
    norms_body /= np.linalg.norm(norms_body, axis=1, keepdims=True)
    radial = np.column_stack([np.zeros(n_body), y - yc, z])
    flip = np.sum(norms_body * radial, axis=1) < 0.0
    norms_body[flip] = -norms_body[flip]

    fin_parts = [
        _EllipsoidPart([-0.68, -0.02, 0.13], [0.16, 0.036, 0.12], rot=_rot_y(-28)),
        _EllipsoidPart([-0.68, -0.02, -0.13], [0.16, 0.036, 0.12], rot=_rot_y(28)),
        _EllipsoidPart([-0.06, 0.01, 0.25], [0.16, 0.036, 0.10], rot=_rot_y(20)),
        _EllipsoidPart([0.12, 0.15, -0.04], [0.11, 0.085, 0.032], rot=_rot_x(-30)),
        _EllipsoidPart([0.12, -0.11, -0.04], [0.11, 0.085, 0.032], rot=_rot_x(30)),
    ]
    pts_fins, norms_fins = _assemble_organic_parts(fin_parts, n_fins, min_per_part=45)
    points = _apply_noise(np.vstack([pts_body, pts_fins]), noise_std)
    normals = np.vstack([norms_body, norms_fins])
    print(f"Peixe 3D orgânico curvo gerado: {len(points)} pontos.")
    return _build_point_cloud(points, normals)


SHAPE_GENERATORS = {
    "cube": generateCubePointCloud,
    "tesseract": generateTesseractPointCloud,
    "tetrahedron": generateTetrahedronPointCloud,
    "pyramid": generatePyramidPointCloud,
    "octahedron": generateOctahedronPointCloud,
    "prism": generatePrismPointCloud,
    "l_block": generateLBlockPointCloud,
    "cylinder": generateCylinderPointCloud,
    "cone": generateConePointCloud,
    "sphere": generateSpherePointCloud,
    "torus": generateTorusPointCloud,
    "cat": generateCatPointCloud,
    "chicken": generateChickenPointCloud,
    "fish": generateFishPointCloud,
}

AVAILABLE_SHAPES = tuple(SHAPE_GENERATORS.keys())

SHAPE_ALIASES = {
    "cubo": "cube",
    "cubo4d": "tesseract",
    "cubo_4d": "tesseract",
    "cubo-4d": "tesseract",
    "cube4d": "tesseract",
    "cube_4d": "tesseract",
    "cube-4d": "tesseract",
    "hipercubo": "tesseract",
    "hypercube": "tesseract",
    "tetraedro": "tetrahedron",
    "piramide": "pyramid",
    "pirâmide": "pyramid",
    "octaedro": "octahedron",
    "prisma": "prism",
    "bloco_l": "l_block",
    "bloco-l": "l_block",
    "lblock": "l_block",
    "l-block": "l_block",
    "cilindro": "cylinder",
    "esfera": "sphere",
    "toro": "torus",
    "gato": "cat",
    "galinha": "chicken",
    "peixe": "fish",
}


def normalize_shape_name(shape: str) -> str:
    """Normaliza o nome da figura geométrica (aceitando aliases em português)."""
    key = shape.strip().lower()
    return SHAPE_ALIASES.get(key, key)


def generateShapePointCloud(shape: str = "cube", n_points_per_face: int = 150,
                            num_points: int | None = None, noise_std: float = 0.0):
    """
    Despachante unificado para geração de figuras geométricas 3D sintéticas com normais analíticas.
    Mantém o comportamento idêntico de generateCubePointCloud quando shape='cube' e num_points=None.
    """
    canonical = normalize_shape_name(shape)
    if canonical not in SHAPE_GENERATORS:
        valid = ", ".join(AVAILABLE_SHAPES)
        raise ValueError(f"Forma geométrica desconhecida: '{shape}'. Opções disponíveis: {valid}")
    if n_points_per_face < 1:
        raise ValueError("--pointsPerFace deve ser maior ou igual a 1.")
    if num_points is not None and num_points < 1:
        raise ValueError("--numPoints deve ser maior ou igual a 1.")

    if canonical == "cube":
        per_face = max(1, num_points // 6) if num_points is not None else n_points_per_face
        return generateCubePointCloud(n_points_per_face=per_face, noise_std=noise_std)

    return SHAPE_GENERATORS[canonical](
        n_points_per_face=n_points_per_face,
        num_points=num_points,
        noise_std=noise_std,
    )
