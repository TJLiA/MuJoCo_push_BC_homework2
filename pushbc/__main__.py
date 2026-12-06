"""在项目根目录运行 python -m pushbc --help。"""
import argparse
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess


def parser():
    p = argparse.ArgumentParser(description="两轴桌面机器人推块定位")
    sub = p.add_subparsers(dest="command", required=True)
    for name, desc in [
        ("smoke", "临时 3 秒视频、接触位移与解码验证"),
        ("dev", "开发集专家检验"), ("collect", "生成整回合专家示范"),
        ("train", "训练三组行为克隆策略"), ("evaluate", "统一闭环测试并汇总"),
        ("summary", "从逐回合 CSV 重新汇总"), ("video", "导出仿真结果视频"),
        ("verify", "核对模型独立执行、原始 CSV、视频及文档链接"),
        ("all", "按顺序执行所有实验并记录结果")]:
        sub.add_parser(name, help=desc)
    p_demo = sub.add_parser("demo", help="从磁盘加载指定控制器，闭环运行一局")
    p_demo.add_argument("--policy", choices=["expert", "bc10", "bc30", "bc100"],
                        default="bc30")
    p_demo.add_argument("--seed", type=int, default=42002)
    p_demo.add_argument("--video", type=Path, help="同时导出这一局的 9 秒回放")
    return p


def smoke():
    from .movie import decode, make_video
    from .task import ROOT
    path = ROOT / "tmp/smoke.mp4"
    meta = make_video(path, smoke=True)
    decode(path, 75, path.with_suffix(".jpg"))
    return meta


def dev():
    from .experiment import DEV, Desk, RESULTS, expert, write_csv
    env = Desk()
    rows = [env.rollout(expert, seed) for seed in DEV]
    write_csv(RESULTS / "expert_dev.csv", rows)
    n = sum(r["success"] for r in rows)
    if n != len(rows):
        raise RuntimeError(f"专家开发集 {n}/{len(rows)}，见 results/expert_dev.csv")
    return f"专家开发集 {n}/{len(rows)}"


def demo(args):
    from .experiment import Desk, controller
    if args.video:
        from .movie import FINAL, FPS, Camera, clip, decode, writer
        if args.video.resolve() == FINAL:
            raise ValueError("media/demo.mp4 由 video 命令生成，请另选单局回放路径")
        env = Desk()
        with Camera(env.model) as camera, writer(args.video) as send:
            result = clip(env, camera, send, args.policy, args.seed, 9)
        print(decode(args.video, 9 * FPS))
        return result
    return Desk().rollout(controller(args.policy), args.seed)


def video():
    from .experiment import ROOT, replace_section
    from .movie import make_video
    m = make_video()
    replace_section(ROOT / "README.md", "video",
                    f'[仿真结果视频](media/demo.mp4) · H.264 · {m["seconds"]:.1f} 秒 · '
                    f'{m["resolution"]} · {m["bytes"]:,} 字节。')
    return m


def verify():
    import numpy as np
    from .experiment import (Desk, POLICIES, RESULTS, ROOT, TEST, aggregate,
                             controller, read_csv)
    from .movie import FINAL, FPS, DURATION, decode
    from .task import REST_MPS, TOL_M, SCENARIOS, TIMEOUT_S
    episodes = read_csv(RESULTS / "episodes.csv")
    assert len(episodes) == len(TEST) * len(POLICIES)
    for file, grouped in (("summary.csv", False), ("by_scenario.csv", True)):
        saved = read_csv(RESULTS / file)
        expected = aggregate(episodes, grouped)
        for actual, calc in zip(saved, expected, strict=True):
            for key, value in calc.items():
                if isinstance(value, str):
                    assert actual[key] == value
                else:
                    np.testing.assert_allclose(float(actual[key]), value, atol=1e-10)
    for seed in TEST:
        rows = [r for r in episodes if int(r["seed"]) == seed]
        for key in ("scenario", "tip_start_x_m", "tip_start_y_m", "block_start_m", "goal_m"):
            assert len({r[key] for r in rows}) == 1
    for row in episodes:
        err = abs(float(row["goal_m"]) - float(row["block_end_m"]))
        np.testing.assert_allclose(err * 1000, float(row["final_abs_error_mm"]))
        assert row["scenario"] == SCENARIOS[int(row["seed"]) % 3]
        assert int(row["misplaced"]) == (float(row["pre_left_motion_mm"]) > 1.)
        if not int(row["success"]):
            np.testing.assert_allclose(float(row["elapsed_s"]), TIMEOUT_S, atol=1e-8)
        if int(row["success"]):
            assert err <= TOL_M and float(row["final_speed_mps"]) <= REST_MPS
    for name in POLICIES:
        policy = controller(name)
        for seed in TEST[:3]:
            row = next(r for r in episodes if r["policy"] == name and int(r["seed"]) == seed)
            replay = Desk().rollout(policy, seed)
            for key in ("success", "elapsed_s", "final_abs_error_mm", "pre_left_motion_mm"):
                np.testing.assert_allclose(replay[key], float(row[key]), atol=1e-8)
    (ROOT / "tmp").mkdir(exist_ok=True)
    meta = decode(FINAL, DURATION * FPS, ROOT / "tmp/video-check.jpg")
    for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", (ROOT / "README.md").read_text()):
        if not link.startswith(("http", "#")):
            assert (ROOT / link).exists(), link
    return dict(episodes=len(episodes), verified_video=meta)


def record_sizes():
    from .experiment import ROOT, replace_section
    dirs = ("pushbc/*.py", "scene/*.xml", "models/*.npz", "results/*.csv", "media/demo.mp4")
    files = [ROOT / name for name in (".gitignore", "README.md", "requirements.txt")]
    files.extend(file for pattern in dirs for file in ROOT.glob(pattern))
    total = sum(file.stat().st_size for file in files)
    size_text = f"项目文件共 {len(files)} 个，内容合计 {total:,} 字节。"
    venv = ROOT / ".venv"
    if venv.is_dir():
        size_kib = int(subprocess.check_output(["du", "-sk", str(venv)], text=True).split()[0])
        size_text += f"项目虚拟环境单独占用 {size_kib:,} KiB（du -sk）。"
    replace_section(ROOT / "RUN_LOG.md", "size", size_text)


def main():
    args = parser().parse_args()
    from . import experiment as e
    jobs = dict(smoke=smoke, dev=dev, collect=e.collect, train=e.train,
                evaluate=e.evaluate, summary=e.summarize, video=video, verify=verify)
    if args.command == "demo":
        print(json.dumps(demo(args), ensure_ascii=False, indent=2))
        return
    if args.command != "all":
        result = jobs[args.command]()
        if result is not None:
            print(result)
        return
    packages = ["mujoco", "numpy", "scikit-learn", "Pillow", "imageio-ffmpeg",
                "scipy", "threadpoolctl"]
    lines = [f"运行开始于 {datetime.now().astimezone().isoformat(timespec='seconds')}。",
             f"Python {platform.python_version()}，{platform.machine()}，{platform.platform()}。",
             "依赖版本 " + "、".join(f"{p} {version(p)}" for p in packages) + "。", ""]
    for name in ("smoke", "dev", "collect", "train", "evaluate", "video", "verify"):
        print(f"\n[{name}]", flush=True)
        result = jobs[name]()
        print(result if result is not None else "OK", flush=True)
        lines.append(f"- `{name}` 完成。{result if result is not None else ''}")
    lines += ["", e.result_text(e.aggregate(e.read_csv(e.RESULTS / "episodes.csv")),
                              e.read_csv(e.RESULTS / "episodes.csv"))]
    log = e.ROOT / "RUN_LOG.md"
    if not log.exists():
        log.write_text("# 本机运行记录\n\n<!-- run -->\n<!-- /run -->\n\n"
                       "<!-- size -->\n<!-- /size -->\n", encoding="utf-8")
    e.replace_section(log, "run", "\n".join(lines))
    record_sizes()


if __name__ == "__main__":
    main()
