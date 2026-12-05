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
        ("summary", "从逐回合 CSV 重新汇总"), ("video", "导出提交用视频"),
        ("verify", "核对模型独立执行、原始 CSV、视频及文档链接"),
        ("all", "按顺序执行所有实验并记录结果")]:
        sub.add_parser(name, help=desc)
    p_demo = sub.add_parser("demo", help="从磁盘加载指定控制器，闭环运行一局")
    p_demo.add_argument("--policy", choices=["expert", "bc10", "bc30", "bc100"],
                        default="bc100")
    p_demo.add_argument("--seed", type=int, default=9000)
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
        from .movie import FINAL, FPS, H, W, clip, decode, mujoco, writer
        if args.video.resolve() == FINAL:
            raise ValueError("提交视频由 video 命令生成，请另选回放路径")
        env = Desk()
        with mujoco.Renderer(env.model, height=H, width=W) as renderer, writer(args.video) as send:
            result = clip(env, renderer, send, args.policy, args.seed, 9)
        print(decode(args.video, 9 * FPS))
        return result
    return Desk().rollout(controller(args.policy), args.seed)


def video():
    from .experiment import ROOT, replace_section
    from .movie import make_video
    m = make_video()
    replace_section(ROOT / "README.md", "video",
                    f'[观看提交视频](media/demo.mp4) · H.264 · {m["seconds"]:.1f} 秒 · '
                    f'{m["resolution"]} · {m["bytes"]:,} 字节。')
    return m


def verify():
    import numpy as np
    from .experiment import (Desk, POLICIES, RESULTS, ROOT, TEST, aggregate,
                             controller, read_csv)
    from .movie import FINAL, FPS, decode
    from .task import REST_MPS, TOL_M
    episodes = read_csv(RESULTS / "episodes.csv")
    summary = read_csv(RESULTS / "summary.csv")
    expected = aggregate(episodes)
    assert len(episodes) == len(TEST) * len(POLICIES) and len(summary) == len(expected)
    for actual, calc in zip(summary, expected, strict=True):
        assert actual["policy"] == calc["policy"]
        for key in calc.keys() - {"policy"}:
            np.testing.assert_allclose(float(actual[key]), calc[key], atol=1e-10)
    for seed in TEST:
        rows = [r for r in episodes if int(r["seed"]) == seed]
        for key in ("tip_start_x_m", "tip_start_y_m", "block_start_m", "goal_m"):
            assert len({r[key] for r in rows}) == 1
    for row in episodes:
        err = abs(float(row["goal_m"]) - float(row["block_end_m"]))
        np.testing.assert_allclose(err * 1000, float(row["final_abs_error_mm"]))
        if int(row["success"]):
            assert err <= TOL_M and float(row["final_speed_mps"]) <= REST_MPS
    for name in POLICIES:
        row = next(r for r in episodes if r["policy"] == name and int(r["seed"]) == TEST[0])
        replay = Desk().rollout(controller(name), TEST[0])
        for key in ("success", "elapsed_s", "final_abs_error_mm"):
            np.testing.assert_allclose(replay[key], float(row[key]), atol=1e-8)
    (ROOT / "tmp").mkdir(exist_ok=True)
    meta = decode(FINAL, 37 * FPS, ROOT / "tmp/video-check.jpg")
    for name in ["README.md", "RUN_LOG.md"]:
        for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", (ROOT / name).read_text()):
            if not link.startswith(("http", "#")):
                assert (ROOT / link).exists(), link
    return dict(episodes=len(episodes), verified_video=meta)


def record_sizes():
    from .experiment import ROOT, replace_section
    dirs = ("pushbc/*.py", "scene/*.xml", "models/*.npz", "results/*.csv", "media/demo.mp4")
    files = [ROOT / name for name in (".gitignore", "README.md", "RUN_LOG.md", "requirements.txt")]
    files.extend(file for pattern in dirs for file in ROOT.glob(pattern))
    venv_kib = int(subprocess.check_output(["du", "-sk", str(ROOT / ".venv")],
                                           text=True).split()[0])
    # 运行日志本身也计入总量；写回直至数字位数稳定。
    for _ in range(3):
        total = sum(file.stat().st_size for file in files)
        replace_section(ROOT / "RUN_LOG.md", "size",
                        f"项目交付文件共 {len(files)} 个，内容合计 {total:,} 字节。"
                        f"虚拟环境单独占用 {venv_kib:,} KiB（du -sk）。"
                        "Git 数据库、外层 bundle、示范缓存和临时文件单独计算。")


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
    e.replace_section(e.ROOT / "RUN_LOG.md", "run", "\n".join(lines))
    record_sizes()


if __name__ == "__main__":
    main()
