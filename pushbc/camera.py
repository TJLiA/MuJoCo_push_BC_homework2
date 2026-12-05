"""MuJoCo 原生离屏渲染。macOS 的软件 CGL 上下文无需窗口或 GPU。"""
import ctypes
from contextlib import ExitStack
import sys

import mujoco as mj
import numpy as np
from PIL import Image

WIDTH, HEIGHT = 960, 540


class Camera:
    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.resources = ExitStack()
        try:
            if sys.platform == "darwin":
                from mujoco.cgl import cgl
                # CGLRenderers.h: kCGLRendererGenericFloatID (Apple Software Renderer).
                attr = cgl.CGLPixelFormatAttribute
                attrs = (ctypes.c_int * 6)(attr.CGLPFARendererID, 0x00020400,
                                           attr.CGLPFAAllowOfflineRenderers,
                                           attr.CGLPFADepthSize, 24, 0)
                fmt, count = cgl.CGLPixelFormatObj(), cgl.GLint()
                cgl.CGLChoosePixelFormat(attrs, ctypes.byref(fmt), ctypes.byref(count))
                self.resources.callback(cgl.CGLReleasePixelFormat, fmt)
                ctx = cgl.CGLContextObj()
                cgl.CGLCreateContext(fmt, 0, ctypes.byref(ctx))
                self.resources.callback(cgl.CGLReleaseContext, ctx)
                previous = cgl._CGL.CGLGetCurrentContext
                previous.restype = ctypes.c_void_p
                old = previous()
                cgl.CGLSetCurrentContext(ctx)
                self.resources.callback(cgl.CGLSetCurrentContext, old)
            else:
                ctx = mj.GLContext(WIDTH, HEIGHT)
                self.resources.callback(ctx.free)
                ctx.make_current()
            self.context = mj.MjrContext(self.model, mj.mjtFontScale.mjFONTSCALE_100)
            self.resources.callback(self.context.free)
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
            self.scene = mj.MjvScene(self.model, maxgeom=800)
            self.cam = mj.MjvCamera()
            self.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            self.opt = mj.MjvOption()
            self.rect = mj.MjrRect(0, 0, WIDTH, HEIGHT)
            self.rgb = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
            return self
        except BaseException:
            self.resources.close()
            raise

    def __exit__(self, *exc):
        self.resources.close()

    def frame(self, env, view="desk", trail=()):
        mj.mj_kinematics(self.model, env.data)
        self.cam.fixedcamid = self.model.camera(view).id
        mj.mjv_updateScene(self.model, env.data, self.opt, None, self.cam,
                           mj.mjtCatBit.mjCAT_ALL, self.scene)
        # mjv scene 中的轨迹只参与回放，不属于动力学模型或策略输入。
        for a, b in zip(trail, trail[1:]):
            if np.linalg.norm(b - a) < .0001:
                continue
            g = self.scene.geoms[self.scene.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
                            a, np.eye(3).ravel(), np.array([.12,.88,.90,1.],np.float32))
            mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, .0015, a, b)
            self.scene.ngeom += 1
        mj.mjr_render(self.rect, self.scene, self.context)
        mj.mjr_readPixels(self.rgb, None, self.rect, self.context)
        return Image.fromarray(self.rgb[::-1])
