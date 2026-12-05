# 基于行为克隆的两轴桌面机器人推块定位

蓝色圆柱推头能在桌面内沿 X、Y 两轴移动。任务是从左侧接触橙色滑块，把它沿导轨向右推，让滑块顶面的中心线停进绿色目标带。规则专家根据相对位置演示对准、接近和减速。行为克隆模型看六个位置、速度量，学习预测推头的两个速度指令，每 20 ms 根据运动后的新状态重新决策。

<!-- video -->

[观看提交视频](media/demo.mp4) · H.264 · 37.0 秒 · 960x540 · 357,801 字节。

<!-- /video -->

<!-- results -->

| 控制器 | 成功回合 / 总数 | 成功率 | 全回合平均终点误差 |
|---|---:|---:|---:|
| expert | 60 / 60 | 100.0% | 0.80 mm |
| bc10 | 60 / 60 | 100.0% | 2.58 mm |
| bc30 | 60 / 60 | 100.0% | 2.65 mm |
| bc100 | 60 / 60 | 100.0% | 1.39 mm |

从 10 条增加到 30、100 条示范，成功率依次为 100.00% → 100.00% → 100.00%，全回合平均终点误差依次为 2.58 mm → 2.65 mm → 1.39 mm。
三个模型的成功率持平。
30 条模型的平均误差略高于 10 条模型，100 条模型最低。增加示范对定位精度的改善并不单调。

<!-- /results -->

实测明细见[逐回合结果](results/episodes.csv)、[汇总表](results/summary.csv)和[验证集损失](results/training.csv)。

## 快速开始

在 VS Code 中打开包含本 README 的目录，用集成终端执行以下命令。在有 Python 3.12 的 Mac 上，首次安装使用原生 ARM64 解释器。本次机器上的 Codex 运行时也提供了 3.12。

```bash
PY312="$(command -v python3.12 || echo "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12")"
"$PY312" -c 'import platform,sys; print(sys.version, platform.machine())'
"$PY312" -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**路径 A · 加载现有模型。** 仓库已附训练好的 [BC100 模型](models/bc100.npz)。以下命令加载保存的参数，现场运行一次，并导出该起点的短片。只看数值时省略 `--video tmp/one.mp4`。

```bash
python -m pushbc demo --policy bc100 --seed 9000 --video tmp/one.mp4
open tmp/one.mp4
```

终端输出包含滑块初始与目标坐标、结束坐标、法向接触力峰值、仿真耗时和终点绝对误差。换成 `--policy expert` 可以在同一起点观看专家对照。

**路径 B · 从头复现。** 在已激活的环境中执行以下命令。短片和开发集检查通过后，程序依次采集、训练、统一评估、导出视频并校验。开发期间可先单独运行 `smoke`，查看 `tmp/smoke.mp4` 和首中末帧拼图 `tmp/smoke.jpg`。

```bash
python -m pushbc all
cat results/summary.csv
open media/demo.mp4
```

## 机器人和接触动力学

[场景 XML](scene/table.xml) 中，推头有两个正交的 slide 关节，速度执行器在 X、Y 方向施力跟踪指令，单轴力限幅 ±5 N。蓝色圆柱半径为 14 mm。滑块质量约 0.10 kg，半长 23 mm，只有一个沿 X 的被动关节。关节阻尼为 1.25 N·s/m，干摩擦参数为 0.025 N。两条银线画出导轨，绿色带的宽度为 20 mm，均不参与碰撞。MuJoCo 只计算推头和滑块之间的接触。绿带从滑块两侧露出，仍能看到中心线是否对齐。

每局初始化时设定三个关节的位置并清零速度。滑块起点均匀取自 −105 至 −40 mm，推头起点还要向左退 60 至 140 mm，侧向偏移绝对值为 45 至 100 mm，正负方向等概率。目标从滑块起点向右偏移 85 至 200 mm。最右目标为 160 mm，仍在滑块 290 mm 的右行程内。重置后策略只能通过 `data.ctrl` 驱动推头，接触力由物理引擎求解。相机固定，观察画面与策略输入相互独立。

## 输入、动作与规则专家

坐标以桌面右方为 +X，导轨中心为 Y=0。下表顺序与模型文件中的 `features` 一致。

| 序号 | 观测字段 | 含义 | 单位 |
|---:|---|---|---|
| 1 | tip_minus_block_x_m | 推头中心 X − 滑块中心 X；左侧为负 | m |
| 2 | tip_y_m | 推头 Y − 导轨中心 Y | m |
| 3 | goal_minus_block_x_m | 目标 X − 滑块 X；欠推为正 | m |
| 4 | tip_vx_mps | 推头 X 速度 | m/s |
| 5 | tip_vy_mps | 推头 Y 速度 | m/s |
| 6 | block_vx_mps | 滑块 X 速度 | m/s |

动作 `[vx, vy]` 的每一维均限于 **[−0.16, +0.16] m/s**。仿真步长 2 ms，策略每 10 个物理步更新一次。专家令侧向速度趋向导轨中心。推头偏离中心较多时，X 轴先靠近滑块左侧 52 mm 的等候点。侧偏从 29 mm 降到 12 mm 时，专家逐步转为推移。接触所需中心距约为 37 mm，专家按“剩余间隙 + 剩余目标距离”给出纵向速度，误差变小时自然减速。核心代码见 [task.py](pushbc/task.py)。

## 行为克隆与数据划分

示范文件以浮点数组存储逐步观测、动作，并用 offsets 标出每条轨迹的起止位置。三个模型分别取同一训练池的前 10、30、100 个**完整回合**，另有 20 个独立验证回合。训练集扩展时，小训练集始终是大训练集的子集。

| 用途 | 种子（含两端） | 作用 |
|---|---|---|
| 最小演示 | 7 | 验证专家接触、位移和短片解码 |
| 开发集 | 100–119 | 批量采集前检验专家 |
| 示范训练池 | 1000–1099 | 嵌套的 10 / 30 / 100 局 |
| 验证集 | 2000–2019 | 在每次训练中选权重 |
| 最终测试集 | 9000–9059 | 四种控制器共用 60 个起点 |
| 网络初始化与批次随机种子 | 42 | 三组训练使用相同设置 |

各训练子集独立拟合输入的均值与标准差。动作除以固定上限 0.16 后作为监督标签。网络结构为 **6 → 32 → 32 → 2**，两层 tanh 隐层和线性输出层。对于一步示范，训练使两个预测动作与专家动作之间的平方差减小。scikit-learn 的 MLPRegressor 使用平方误差损失和 L2 权重正则化（alpha=0.0001）。Adam 学习率 0.001，批大小 128，最多 100 轮。每轮用验证集计算物理单位下的 MSE，即两轴平方误差对步与轴取平均，单位为 (m/s)²。保留验证 MSE 最低的权重，连续 12 轮没有刷新就结束。详见 [experiment.py](pushbc/experiment.py)。

写成公式，记一批数据有 N 个控制步，u 为专家速度，û 为预测速度，验证指标为 MSE = Σᵢ Σⱼ (ûᵢⱼ − uᵢⱼ)² / (2N)，j 遍历 X、Y 两轴。训练用除以 0.16 后的动作，验证时乘回物理单位。

保存的 NPZ 包含观测字段、训练均值、标准差、三组权重和偏置。部署只需 NumPy 做标准化与网络前向运算，乘回 0.16 后逐轴限幅。策略输入完全来自当前仿真状态。专家作为独立控制器单独跑一遍相同测试种子。

## 成功判据和结果解释

每个物理步检查滑块中心距目标是否 ≤10 mm，且滑块速度大小是否 ≤0.012 m/s。两个条件连续满足 0.50 s 即结束，任一条件中断就重新计时，超时为 5.00 s。程序用 251 个相邻的 2 ms 采样点覆盖 250 个时间间隔。成功局取首次完成保持时的位置，超时局取最后位置。**平均终点绝对误差**是所有 60 局终点绝对误差的算术平均，单位 mm。成功局数和误差回答不同问题，不能仅凭误差小判断是否停稳。

240 个测试回合均成功。可用种子 **9041** 演示成功回合之间的精度差异。同一起点的 BC10 最后距离目标 5.84 mm，BC100 为 1.61 mm，两者都在规定的 10 mm 容差内。比较两局时保留相同的 seed，仅切换控制器：

```bash
python -m pushbc demo --policy bc10 --seed 9041
python -m pushbc demo --policy bc100 --seed 9041
```

本实验只覆盖单向导轨、固定摩擦、理想状态观测和给定的起点分布。模型从专家访问过的状态学习；一旦自身动作令推头偏离示范路径，后续状态也会改变。因此验证动作 MSE 和闭环成功率要分别测量。跨摩擦参数的泛化、带噪视觉、实体机器人和多次独立训练的方差仍待研究。

## 文件与分步命令

| 相对路径 | 用途 | 来源或生成命令 |
|---|---|---|
| `scene/table.xml` | 关节、执行器、接触与固定机位 | 手写 MJCF |
| `pushbc/task.py` | 环境、专家、成功判定与闭环运行器 | 源码 |
| `pushbc/experiment.py` | 采集、训练、推理、评估和汇总 | 源码 |
| `pushbc/camera.py`、`pushbc/movie.py` | MJCF 固定相机投影、字幕、流式编码与解码 | 源码 |
| `pushbc/__main__.py` | 命令入口和验收 | 源码 |
| `requirements.txt` | 直接依赖与已验证的间接依赖版本 | 环境清单 |
| `data/demonstrations.npz` | 带轨迹边界的原始示范，按需重建 | `python -m pushbc collect` |
| `models/bc{10,30,100}.npz` | 含预处理的三个数值模型 | `python -m pushbc train` |
| `results/training.csv` | 数据量、入选轮次和验证 MSE | `python -m pushbc train` |
| `results/expert_dev.csv` | 专家开发集稳定性 | `python -m pushbc dev` |
| `results/episodes.csv` | 每种策略每个种子的起点、终点、力峰值与成败 | `python -m pushbc evaluate` |
| `results/summary.csv` | 汇总指标及统一判据 | `python -m pushbc summary` |
| `media/demo.mp4` | 同场景专家与 BC100、第二起点、最终统计 | `python -m pushbc video` |
| [RUN_LOG.md](RUN_LOG.md) | 实际执行记录和交付状态 | 本机记录，完整流程附实验数据 |

```bash
python -m pushbc smoke
open tmp/smoke.mp4
python -m pushbc dev
python -m pushbc collect
python -m pushbc train
python -m pushbc evaluate
python -m pushbc summary
python -m pushbc video
python -m pushbc verify
open tmp/video-check.jpg
```

视频逐帧读取 MuJoCo 算出的几何位姿，按 XML 中 desk 相机的位姿与视场角投影，在 CPU 上绘制长方体与圆柱体，再流式编码 H.264。这个实现可在没有 macOS 图形连接的终端中运行。展示片段按时长重采样，字幕的“仿真时刻”表示物理时间。日常训练和评估只计算物理与控制。macOS 使用系统中文字体；其他平台可把 `PUSHBC_FONT` 指向本地中文字体。关于 Python 原生绑定和速度执行器，可查阅 [MuJoCo Python 文档](https://mujoco.readthedocs.io/en/3.3.7/python.html) 和 [MJCF 参考](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html)。

## 面向课堂的演示顺序

先指着绿带解释“要把滑块中心推到哪里”，再播放同一起点的两种控制方式。展示 `task.py` 中唯一的动作写入口和求接触力的位置，再展示 `Policy.__call__` 如何用六个数算出两个速度。最后打开逐回合 CSV，按同一 seed 对比四行，再用汇总表回答“增加示范有没有帮助”。

课程截止为北京时间 **2026 年 12 月 8 日前**。交付仓库已包含视频、模型、CSV 和运行日志。私有仓库需给老师访问权限，亦可提交从最终 Git 提交导出的源码压缩包。课程 PDF 由作者后续单独制作。
