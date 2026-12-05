"""固定相机的 CPU 光栅化，仅绘制本场景用到的 box 和 cylinder。"""
from functools import lru_cache

import mujoco
import numpy as np
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 960, 540
AA = 2


@lru_cache(maxsize=32)
def mesh(kind, size):
    """返回几何体局部坐标中的顶点与面；圆柱用 32 边形近似。"""
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size[:2]
        half_height = size[2]
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        angle = np.arange(32) * (2 * np.pi / 32)
        ring = np.column_stack((np.cos(angle), np.sin(angle))) * size[0]
        half_height = size[1]
    else:
        raise ValueError(f"相机无法绘制 geom 类型 {kind}")
    n = len(ring)
    lower = np.column_stack((ring, np.full(n, -half_height)))
    upper = np.column_stack((ring, np.full(n, half_height)))
    faces = [list(range(n - 1, -1, -1)), list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return np.vstack((lower, upper)), faces


def render(env):
    model, data = env.model, env.data
    mujoco.mj_kinematics(model, data)
    camera = model.camera("desk").id
    rotation = data.cam_xmat[camera].reshape(3, 3)
    origin = data.cam_xpos[camera]
    focal = HEIGHT * .5 / np.tan(np.deg2rad(model.cam_fovy[camera]) / 2)

    def project(points):
        local = (points - origin) @ rotation
        xy = local[:, :2] / -local[:, 2:3]
        return AA * (xy * [focal, -focal] + [WIDTH / 2, HEIGHT / 2])

    image = Image.new("RGB", (WIDTH * AA, HEIGHT * AA), (36, 49, 61))
    draw = ImageDraw.Draw(image)
    light = np.array([-.35, -.45, .82])
    # 桌面、轨线、目标区为底层。滑块顶面标线最后绘制。
    for i in range(model.ngeom):
        vertices, faces = mesh(model.geom_type[i], tuple(model.geom_size[i]))
        world = vertices @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
        xy = project(world)
        color = model.geom_rgba[i, :3] * 255.
        for face in faces:
            points = world[face]
            normal = np.cross(points[1] - points[0], points[2] - points[0])
            if normal @ (origin - points[0]) <= 0:
                continue
            normal /= np.linalg.norm(normal)
            shade = .65 + .40 * max(0, normal @ light)
            fill = tuple(np.clip(shade * color, 0, 255).astype(int))
            draw.polygon([tuple(p) for p in xy[face]], fill=fill)
    return image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
