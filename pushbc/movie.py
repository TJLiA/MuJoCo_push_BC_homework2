"""固定相机、中文叠字、流式 H.264 编解码。所有画面来自同一物理运行器。"""
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import os
import tempfile

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .camera import HEIGHT as H, WIDTH as W, render
from .experiment import RESULTS, controller, read_csv
from .task import Desk, ROOT, REST_MPS, TOL_M

FPS = 25
FINAL = ROOT / "media/demo.mp4"
LABEL = {"expert": "规则专家", "bc10": "行为克隆 · 10 条示范",
         "bc30": "行为克隆 · 30 条示范", "bc100": "行为克隆 · 100 条示范"}
INK = (236, 241, 244)
PANEL = (21, 34, 46)
GREEN = (104, 231, 158)


@lru_cache
def font(size):
    for path in [os.getenv("PUSHBC_FONT"), "/System/Library/Fonts/STHeiti Medium.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "C:/Windows/Fonts/msyh.ttc"]:
        if path and Path(path).is_file():
            return ImageFont.truetype(path, size)
    raise RuntimeError("请用 PUSHBC_FONT 指定中文字体路径")


def caption(image, heading, sub, footer):
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, W, 84), fill=PANEL)
    draw.text((28, 8), heading, font=font(31), fill=INK)
    draw.text((30, 52), sub, font=font(19), fill=GREEN)
    draw.rectangle((0, H - 50, W, H), fill=PANEL)
    draw.text((28, H - 40), footer, font=font(22), fill=INK)
    return image


@contextmanager
def writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = ffmpeg.write_frames(str(path), (W, H), fps=FPS, codec="libx264",
                                 quality=None, macro_block_size=1,
                                 output_params=["-crf", "22", "-movflags", "+faststart"],
                                 ffmpeg_log_level="error")
    stream.send(None)
    try:
        yield lambda img: stream.send(img.tobytes())
    finally:
        stream.close()


def decode(path, frames, contact_sheet=None):
    reader = ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    shots = []
    count = 0
    block_x = []
    tip_x = []
    try:
        meta = next(reader)
        for idx, pixels in enumerate(reader):
            if frames == 75:
                rgb = np.frombuffer(pixels, np.uint8).reshape(H, W, 3)[90:-55:2, ::2]
                red, green, blue = rgb.astype(float).transpose(2, 0, 1)
                masks = ((red > 1.28 * green) & (green > 1.35 * blue) & (red > 95),
                         (blue > 2.0 * red) & (blue > 1.2 * green) & (blue > 95))
                for mask, track in zip(masks, (block_x, tip_x)):
                    _, xs = np.nonzero(mask)
                    if len(xs) < 15:
                        raise ValueError("短片中央未检测到滑块或推头")
                    track.append(2 * np.median(xs))
            if idx in {0, frames // 2, frames - 1}:
                img = Image.frombytes("RGB", (W, H), pixels)
                if np.array(img).std() < 5:
                    raise ValueError("检测到空白帧")
                shots.append(img.resize((480, 270)))
            count += 1
    finally:
        reader.close()
    if block_x:
        dx = np.subtract(block_x, tip_x)
        if block_x[-1] - block_x[0] < 30 or dx.min() > dx[0] - 10:
            raise ValueError("短片中未检测到接近与推移")
    size = path.stat().st_size
    if (count != frames or meta["size"] != (W, H) or meta["codec"] != "h264"
            or meta["fps"] != FPS or size >= 30_000_000):
        raise ValueError((count, frames, size, meta))
    if contact_sheet:
        sheet = Image.new("RGB", (480, len(shots) * 270))
        for i, img in enumerate(shots):
            sheet.paste(img, (0, 270 * i))
        sheet.save(contact_sheet)
    return dict(file=path.name, frames=count, seconds=count / FPS,
                resolution=f"{W}x{H}", codec=meta["codec"], bytes=size)


def clip(env, send, policy_name, seed, seconds):
    # 测量实际步数后，用同一种子再次闭环运行并按展示时长取帧。
    policy = controller(policy_name)
    run = env.rollout(policy, seed)
    indices = Counter(np.rint(np.linspace(0, run["steps"], seconds * FPS)).astype(int))

    def frame(desk, idx):
        if idx not in indices:
            return
        image = render(desk)
        error_mm = 1000 * (desk.goal - desk.data.qpos[2])
        speed = abs(desk.data.qvel[2])
        status = "推头接近滑块" if desk.data.ncon == 0 else "接触推移"
        if abs(error_mm) <= TOL_M * 1000 and speed <= REST_MPS:
            status = "目标区内停稳计时"
        if idx == run["steps"] and run["success"]:
            status = "已连续停稳 0.50 秒"
        caption(image, LABEL[policy_name], f"场景 {seed}   /   仿真时刻 {desk.data.time:.2f} s",
                f"{status}      目标 − 滑块  {error_mm:+.1f} mm      滑块速率  {1000 * speed:.1f} mm/s")
        for _ in range(indices[idx]):
            send(image)

    replay = env.rollout(policy, seed, frame=frame)
    np.testing.assert_allclose(replay["block_end_m"], run["block_end_m"], atol=1e-10)
    return replay


def result_card():
    image = Image.new("RGB", (W, H), PANEL)
    draw = ImageDraw.Draw(image)
    draw.text((54, 38), "相同测试起点上的闭环定位", font=font(36), fill=INK)
    draw.text((56, 100), "各 60 局   /   全回合统计   /   误差取终点绝对值的均值",
              font=font(22), fill=GREEN)
    for x, label in [(56, "控制方式"), (530, "成功率"), (720, "平均误差")]:
        draw.text((x, 173), label, font=font(23), fill=INK)
    for i, r in enumerate(read_csv(RESULTS / "summary.csv")):
        y = 224 + 58 * i
        for x, label in [(56, LABEL[r["policy"]]), (530, f'{float(r["success_pct"]):.1f}%'),
                         (720, f'{float(r["mean_final_abs_error_mm"]):.2f} mm')]:
            draw.text((x, y), label, font=font(25), fill=INK)
    draw.text((56, 475), "定位容差 ±10 mm，速度 ≤12 mm/s，连续保持 0.50 s。",
              font=font(21), fill=GREEN)
    return image


def make_video(path=FINAL, smoke=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = Desk()
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        with writer(tmp) as send:
            if smoke:
                run = clip(env, send, "expert", 7, 3)
                if (not run["success"] or run["peak_normal_N"] <= 0
                        or run["block_end_m"] - run["block_start_m"] < .06):
                    raise RuntimeError(run)
                print(run)
                duration = 3
            else:
                env.reset(9000)
                intro = caption(render(env), "两轴桌面机器人推块定位",
                                "蓝色推头对准橙块左侧，沿导轨向右推移",
                                "让滑块顶面的中心线停在绿色目标带内，并连续停稳半秒。")
                for _ in range(4 * FPS):
                    send(intro)
                for name, seed in [("expert", 9000), ("bc100", 9000), ("bc100", 9001)]:
                    clip(env, send, name, seed, 9)
                end = result_card()
                for _ in range(6 * FPS):
                    send(end)
                duration = 37
        meta = decode(tmp, duration * FPS)
        tmp.replace(path)
    return meta
