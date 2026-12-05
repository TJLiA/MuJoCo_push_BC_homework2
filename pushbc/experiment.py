"""整回合示范、监督训练、闭环对照与汇总。"""
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

from .task import Desk, FEATURES, HOLD_S, LIMIT, REST_MPS, ROOT, TIMEOUT_S, TOL_M, expert

TRAIN = range(1000, 1100)
VALID = range(2000, 2020)
TEST = range(9000, 9060)
DEV = range(100, 120)
SIZES = (10, 30, 100)
POLICIES = ("expert", "bc10", "bc30", "bc100")
DATA = ROOT / "data/demonstrations.npz"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def write_csv(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def collect():
    env = Desk()
    seeds = list(TRAIN) + list(VALID)
    obs, act, offsets = [], [], [0]

    def append(state, velocity):
        obs.append(state)
        act.append(velocity)

    for seed in seeds:
        run = env.rollout(expert, seed, sample=append)
        if not run["success"]:
            raise RuntimeError(f"专家采集失败 seed={seed}，请先诊断")
        offsets.append(len(obs))
    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, obs=obs, act=act, offsets=offsets, seeds=seeds,
                        features=FEATURES)
    print(f"{DATA.name}: {len(seeds)} episodes, {len(obs)} steps")


class Policy:
    """只加载数值数组。观测标准化、两层 tanh 和线性输出均来自训练。"""
    def __init__(self, name):
        with np.load(MODELS / f"{name}.npz", allow_pickle=False) as file:
            if list(file["features"]) != list(FEATURES):
                raise ValueError("模型观测字段不匹配")
            self.mean, self.scale = file["mean"], file["scale"]
            self.layers = [(file[f"w{i}"], file[f"b{i}"]) for i in range(3)]

    def __call__(self, obs):
        x = (obs - self.mean) / self.scale
        for w, b in self.layers[:-1]:
            x = np.tanh(np.einsum("...i,ij->...j", x, w) + b)
        w, b = self.layers[-1]
        return np.clip((np.einsum("...i,ij->...j", x, w) + b) * LIMIT, -LIMIT, LIMIT)


def train():
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    MODELS.mkdir(exist_ok=True)
    rows = []
    with np.load(DATA) as data, threadpool_limits(limits=1), warnings.catch_warnings():
        # Accelerate 在本机对有限矩阵也会设置浮点告警标志。每轮显式检查数值，
        # 并在导出后用非 BLAS 的前向计算复核整份验证集。
        if sys.platform == "darwin":
            warnings.filterwarnings("ignore", category=RuntimeWarning,
                                    module=r"sklearn\.utils\.extmath$",
                                    message=r"(divide by zero|overflow|invalid value) encountered in matmul$")

        obs, act, offsets = data["obs"], data["act"], data["offsets"]
        assert list(data["seeds"]) == list(TRAIN) + list(VALID)
        val_start = offsets[len(TRAIN)]
        for count in SIZES:
            end = offsets[count]
            scaler = StandardScaler().fit(obs[:end])
            x = scaler.transform(obs[:end])
            xv = scaler.transform(obs[val_start:])
            model = MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh",
                                 solver="adam", random_state=42, batch_size=128,
                                 learning_rate_init=.001, alpha=.0001)
            best = float("inf")
            for epoch in range(1, 101):
                model.partial_fit(x, act[:end] / LIMIT)
                prediction = model.predict(xv) * LIMIT
                mse = float(np.mean((prediction - act[val_start:]) ** 2))
                if not np.isfinite([model.loss_, mse]).all():
                    raise FloatingPointError(f"训练出现非有限数值：bc{count}，第 {epoch} 轮")
                if mse < best:
                    best, chosen = mse, epoch
                    params = {f"w{i}": w.copy() for i, w in enumerate(model.coefs_)}
                    params.update({f"b{i}": b.copy() for i, b in enumerate(model.intercepts_)})
                    expected = np.clip(prediction, -LIMIT, LIMIT)
                if epoch - chosen >= 12:
                    break
            np.savez_compressed(MODELS / f"bc{count}.npz", mean=scaler.mean_,
                                scale=scaler.scale_, features=FEATURES, **params)
            policy = Policy(f"bc{count}")
            np.testing.assert_allclose(policy(obs[val_start:]), expected,
                                       atol=1e-10)
            rows.append(dict(policy=f"bc{count}", train_episodes=count, train_steps=end,
                             validation_episodes=len(VALID), selected_epoch=chosen,
                             epochs_run=epoch, validation_mse_m2_s2=best))
            print(rows[-1], flush=True)
    write_csv(RESULTS / "training.csv", rows)


def controller(name):
    if name == "expert":
        return expert
    if name not in POLICIES:
        raise ValueError(name)
    return Policy(name)


def evaluate():
    env = Desk()
    rows = []
    for name in POLICIES:
        policy = controller(name)
        runs = [dict(policy=name, **env.rollout(policy, seed)) for seed in TEST]
        rows.extend(runs)
        print(name, sum(r["success"] for r in runs), "/", len(runs), flush=True)
    write_csv(RESULTS / "episodes.csv", rows)
    summarize()


def aggregate(episodes):
    rows = []
    for name in POLICIES:
        runs = [r for r in episodes if r["policy"] == name]
        if sorted(int(r["seed"]) for r in runs) != list(TEST):
            raise ValueError(f"{name} 测试种子不完整")
        successes = sum(int(r["success"]) for r in runs)
        errors = [float(r["final_abs_error_mm"]) for r in runs]
        rows.append(dict(policy=name, episodes=len(runs), successes=successes,
                         success_pct=100 * successes / len(runs),
                         mean_final_abs_error_mm=float(np.mean(errors)),
                         pos_tol_mm=TOL_M * 1000, max_speed_mps=REST_MPS,
                         hold_s=HOLD_S, timeout_s=TIMEOUT_S))
    return rows


def result_text(rows, episodes):
    lines = ["| 控制器 | 成功回合 / 总数 | 成功率 | 全回合平均终点误差 |",
             "|---|---:|---:|---:|"]
    for r in rows:
        lines.append(f'| {r["policy"]} | {r["successes"]} / {r["episodes"]} | '
                     f'{r["success_pct"]:.1f}% | {r["mean_final_abs_error_mm"]:.2f} mm |')
    def trend(values, unit):
        return " → ".join(f"{v:.2f}{unit}" for v in values)
    rates = [r["success_pct"] for r in rows[1:]]
    errors = [r["mean_final_abs_error_mm"] for r in rows[1:]]
    lines += ["", f"从 10 条增加到 30、100 条示范，成功率依次为 {trend(rates, '%')}，"
              f"全回合平均终点误差依次为 {trend(errors, ' mm')}。"]
    if rates[0] == rates[1] == rates[2]:
        lines.append("三个模型的成功率持平。")
    elif all(a <= b for a, b in zip(rates, rates[1:])):
        lines.append("本组固定种子上，成功率随示范增加而持平或上升。")
    else:
        lines.append("本组测试中，增加示范未带来单调的成功率改善。")
    if errors[1] > errors[0] and errors[2] < errors[0]:
        lines.append("30 条模型的平均误差略高于 10 条模型，100 条模型最低。增加示范对定位精度的改善并不单调。")
    failures = [r for r in episodes if not int(r["success"])]
    if failures:
        r = failures[0]
        delta = 1000 * (float(r["goal_m"]) - float(r["block_end_m"]))
        side = "左" if delta > 0 else "右"
        contact = "出现过法向接触力" if float(r["peak_normal_N"]) > 0 else "全程未检测到法向接触力"
        lines += ["", f'失败回放：`python -m pushbc demo --policy {r["policy"]} --seed {r["seed"]}`。'
                  f'该局{contact}，超时时滑块位于目标{side}侧 {abs(delta):.2f} mm，'
                  f'速度大小 {float(r["final_speed_mps"]):.4f} m/s，未完成连续停稳判定。']
    return "\n".join(lines)


def replace_section(path, key, content):
    start, end = f"<!-- {key} -->", f"<!-- /{key} -->"
    text = path.read_text()
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    path.write_text(before + start + "\n\n" + content + "\n\n" + end + after)


def summarize():
    episodes = read_csv(RESULTS / "episodes.csv")
    rows = aggregate(episodes)
    write_csv(RESULTS / "summary.csv", rows)
    replace_section(ROOT / "README.md", "results", result_text(rows, episodes))
