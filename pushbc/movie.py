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

from .camera import HEIGHT as H, WIDTH as W, Camera
from .experiment import RESULTS, POLICIES, controller, read_csv
from .task import Desk, ROOT, REST_MPS, TOL_M, TIMEOUT_S, SCENE_NAMES

FPS = 25
DURATION = 50
DEMO_REVERSE, DEMO_SIDE = 42002, 42001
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
        if block_x[-1] - block_x[0] < 30 or np.ptp(tip_x) < 30:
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


def clip(env, camera, send, policy_name, seed, seconds, view="desk", show_trail=False):
    policy = controller(policy_name)
    run = env.rollout(policy, seed)
    # 保留最后一小段静帧供阅读。每个运动帧都取自该控制器的闭环重放。
    total = seconds * FPS
    hold = total // 9
    indices = Counter(np.rint(np.linspace(0, run["steps"], total - hold)).astype(int))
    indices[run["steps"]] += hold
    trail = []

    def frame(desk, idx):
        if show_trail:
            trail.append(np.array([*desk.data.qpos[:2], .009]))
        if idx not in indices:
            return
        image = camera.frame(desk, view, trail)
        error = 1000 * (desk.goal - desk.data.qpos[2])
        speed = abs(desk.data.qvel[2])
        status = "接近 / 绕行" if desk.data.ncon == 0 else "接触推移"
        if abs(error) <= TOL_M * 1000 and speed <= REST_MPS:
            status = "目标区内停稳计时"
        if idx == run["steps"]:
            status = "完成，连续停稳 0.50 秒" if run["success"] else "达到时限"
        heading = "俯视轨迹回放" if show_trail else SCENE_NAMES[desk.scenario]
        caption(image, f"{heading}    /    {LABEL[policy_name]}",
                f"种子 {seed}    仿真 {desk.data.time:.2f} s" +
                ("    青线为推头中心的实测轨迹" if show_trail else ""),
                f"{status}      有符号偏差 {error:+.1f} mm      滑块速率 {1000*speed:.1f} mm/s")
        for _ in range(indices[idx]):
            send(image)

    replay = env.rollout(policy, seed, frame=frame)
    np.testing.assert_allclose(replay["block_end_m"], run["block_end_m"], atol=1e-10)
    return replay


def result_card(grouped):
    image = Image.new("RGB", (W, H), PANEL)
    draw = ImageDraw.Draw(image)
    title = "三类起点，哪一类更难？" if grouped else "最终定位精度与完成率"
    draw.text((48, 40), title, font=font(36), fill=INK)
    subtitle = "每格为成功局数 / 30 局，相同的 90 个未见起点" if grouped else "误差覆盖全部 90 局，超时回合也纳入均值"
    draw.text((50, 108), subtitle, font=font(22), fill=GREEN)
    cols = (48, 464, 635, 800)
    headers = ["控制方式", "正面", "侧向", "反侧"] if grouped else ["控制方式", "成功率", "平均误差", "误移局数"]
    def row(y, cells, size):
        for x, cell in zip(cols, cells):
            draw.text((x, y), cell, font=font(size), fill=INK)
    row(176, headers, 23)
    rows = read_csv(RESULTS / ("by_scenario.csv" if grouped else "summary.csv"))
    for i, name in enumerate(POLICIES):
        selected = [r for r in rows if r["policy"] == name]
        if grouped:
            cells = [f"{r['successes']}/{r['episodes']}" for r in selected]
        else:
            r = selected[0]
            cells = [f"{float(r['success_pct']):.1f}%", f"{float(r['mean_final_abs_error_mm']):.2f} mm",
                     r["misplaced_episodes"]]
        row(229 + i * 55, [LABEL[name], *cells], 24)
    draw.text((48, 478), "定位 ±10 mm   /   速率 ≤12 mm/s   /   保持 0.50 s   /   时限 6 s",
              font=font(21), fill=GREEN)
    return image


def error_chart(env):
    """两条曲线截至各自回合终点；采样点来自回放时的控制步。"""
    image = Image.new("RGB", (W, H), PANEL)
    draw = ImageDraw.Draw(image)
    draw.text((48, 29), "同一起点：接近目标之后发生了什么？", font=font(34), fill=INK)
    draw.text((50, 87), f"侧向种子 {DEMO_SIDE}    有符号偏差 = 目标 X − 滑块 X",
              font=font(22), fill=GREEN)
    traces = {}
    for name in ("bc30", "bc100"):
        points = []
        def sample(desk, _step):
            points.append((desk.data.time, (desk.goal - desk.data.qpos[2]) * 1000))
        env.rollout(controller(name), DEMO_SIDE, frame=sample)
        traces[name] = points
    extent = max(abs(v) for points in traces.values() for _, v in points)
    bound = max(25, int(np.ceil(extent / 25) * 25))
    left, right, top, bottom = 105, 861, 171, 405
    def project(t, v):
        return left + t / TIMEOUT_S * (right - left), (top + bottom) / 2 - v / bound * (bottom - top) / 2
    draw.rectangle((left, project(0, 10)[1], right, project(0, -10)[1]), fill=(44, 78, 66))
    for v in (bound, 0, -bound):
        y = project(0, v)[1]
        draw.line((left, y, right, y), fill=(89, 109, 119))
        draw.text((14, y - 12), f"{v:+d}", font=font(19), fill=INK)
    for t in (0, 2, 4, 6):
        draw.text((project(t, 0)[0] - 5, bottom + 8), f"{t} s", font=font(19), fill=INK)
    draw.text((50, 138), "mm", font=font(18), fill=INK)
    for (name, points), color, x in zip(traces.items(), (GREEN, (255, 164, 88)), (440, 635)):
        xy = [project(t, v) for t, v in points]
        draw.line(xy, fill=color, width=4)
        ex, ey = xy[-1]
        draw.ellipse((ex-5, ey-5, ex+5, ey+5), fill=color)
        draw.text((x, 134), name.upper(), font=font(23), fill=color)
    draw.text((48, 478), "绿带为 ±10 mm；负值表示推过目标。曲线终点是成功或超时时刻。",
              font=font(21), fill=INK)
    return image


def make_video(path=FINAL, smoke=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = Desk()
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        with Camera(env.model) as camera, writer(tmp) as send:
            if smoke:
                run = clip(env, camera, send, "expert", 602, 3)
                if (not run["success"] or not run["first_left_contact_s"] or
                        run["peak_normal_N"] <= 0 or run["block_end_m"] - run["block_start_m"] < .06):
                    raise RuntimeError(run)
                print(run)
                duration = 3
            else:
                env.reset(DEMO_REVERSE)
                intro = caption(camera.frame(env), "两轴桌面机器人推块定位",
                                "蓝色推头绕到橙块左面，沿导轨把中心线推入绿色目标带",
                                "原生 MuJoCo 相机     /     三类起点     /     专家示范与行为克隆")
                for _ in range(4 * FPS):
                    send(intro)
                clip(env, camera, send, "expert", DEMO_REVERSE, 8)
                clip(env, camera, send, "bc30", DEMO_REVERSE, 8)
                clip(env, camera, send, "bc30", DEMO_REVERSE, 8, "top", True)
                clip(env, camera, send, "bc100", DEMO_SIDE, 6)
                chart = error_chart(env)
                for _ in range(5 * FPS):
                    send(chart)
                for grouped, seconds in ((True, 5), (False, 6)):
                    card = result_card(grouped)
                    for _ in range(seconds * FPS):
                        send(card)
                duration = DURATION
        meta = decode(tmp, duration * FPS)
        tmp.replace(path)
    return meta
