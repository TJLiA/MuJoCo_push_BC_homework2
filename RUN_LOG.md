# 本机运行记录

## 已执行 · 2026-12-05，北京时间 UTC+08:00

工作目录为 `/Users/lyon/code for homework/homework2`。初查仅有目录本身，无任何作业文件。操作系统为 macOS 27.0（26A428），Apple M5、16 GB、arm64。默认 `/usr/bin/python3` 为 3.9.6。项目选择可正常启动的原生 Python 3.12.14，来源为本机 Codex 运行时。

| 顺序 | 实际执行的命令或检查 | 观察结果 |
|---:|---|---|
| 1 | `pwd`、`ls -la`、`git status --short --branch`、`git remote -v`、`gh auth status` | 空目录，无 Git 仓库或远端。Terminal 环境找不到 gh，未确认 GitHub 身份。 |
| 2 | `uname -m`、`sw_vers`、`python3 -V`、查找本机解释器 | 默认 Python 为 3.9.6。应用附带的一套 3.12 无法启动，改用 Codex 自带的 ARM64 3.12.14。 |
| 3 | `"$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12" -m venv .venv` | 环境创建成功，pip 25.0.1。 |
| 4 | `curl -IL --max-time 8 https://pypi.org/simple/mujoco/` 和 `.venv/bin/python -m pip install --retries 1 --timeout 5 mujoco==3.3.7` | 域名解析失败。只读检查本地安装与 pip 缓存，未找到官方 MuJoCo。 |
| 5 | `git init` | 受管会话对当前目录下的 .git 只有读取权限，初始化报 Operation not permitted。 |
| 6 | `.venv/bin/python -m compileall -q pushbc` 和 `.venv/bin/python -m pushbc --help` | 语法编译和十个子命令的入口帮助通过。 |
| 7 | `.venv/bin/python -m pushbc smoke` | 在导入 NumPy 时停止，尚未进入物理仿真。 |
| 8 | 以基础 3.12 的 NumPy 执行独立断言，另用 ElementTree 解析 XML | 三个关节、两个速度执行器、时间步长、互斥种子集、1680 组专家输入的动作界限及侧向方向通过。手算样例验证汇总的成功率和全样本误差公式。样例未写入实验 CSV。 |
| 9 | `.venv/bin/python -m pip install -r requirements.txt --retries 1 --timeout 5` | 仍无法解析 PyPI。 |
| 10 | 以本机字体加载字幕并量测文字宽度，检查 Markdown 相对链接 | 中文字体可加载，两条长字幕在 960 像素画幅内，文档现有链接目标存在。 |
| 11 | 在独立临时目录执行 `git init -b main`，明确暂存项目源码；执行 `git diff --cached --check`、`git commit`、`git bundle create` | 已创建源码提交。项目未发现已配置 Git 作者，提交使用仅限本次命令的 Coursework Workspace 和 coursework@localhost。未更改全局配置。 |
| 12 | `git bundle verify`、`git clone -b main`、`git fsck --full`、对照克隆文件和原文件的字节内容 | 源码快照可以独立克隆。快照库分支 main，工作树干净，无 GitHub 远端。 |

## 恢复依赖后的实机验证

2026-12-05 14:47 CST 用户已在普通终端装好依赖。继续使用同一个 .venv，`python -m pip check` 通过。以下为实际执行经过。

1. `python -m pushbc smoke` 的物理运行表明种子 7 首次接触于 0.602 s，法向接触力峰值 0.814 N，滑块从 −64.369 mm 推至 54.344 mm，位移 118.713 mm。终点误差 0.806 mm，2.304 s 完成保持判定。
2. macOS CGL 创建离屏渲染器报 `invalid CoreGraphics connection`。改为用 MJCF 固定相机参数与 MuJoCo 几何位姿逐帧投影，以 Pillow 在 CPU 上绘制。最初的像素检查把部分绿色目标带也计入了蓝色推头；按蓝色强于绿色修正后，75 帧短片通过解码。检查首中末帧能看见接近、接触推移、进入目标带并停稳，然后才开始批量实验。
3. `python -m pushbc all` 完成开发集、示范、训练、统一测试和视频导出。120 条示范共 14,376 个控制步，100 条训练轨迹共 12,002 步，独立的 20 条验证轨迹共 2,374 步。开发集 20/20，训练池与验证池的专家合计 120/120。
4. 本机 Accelerate 在有界随机矩阵乘法中也会报告浮点警告，逐元素求积与 BLAS 的结果最大偏差实测为 0。训练时逐轮检查损失及验证误差有限，仅在 macOS 上过滤该调用点的对应告警。用独立的 NumPy 求和实现复核整份验证集的导出策略预测，然后原样重跑所有阶段。两次运行的训练参数、种子、成功次数和汇总表显示精度一致；未根据最终测试结果改动控制规则、数据划分或训练超参数。

## 实验执行记录

<!-- run -->

运行开始于 2026-12-05T14:50:47+08:00。
Python 3.12.14，arm64，macOS-27.0-arm64-arm-64bit。
依赖版本 mujoco 3.3.7、numpy 2.2.6、scikit-learn 1.7.2、Pillow 11.3.0、imageio-ffmpeg 0.6.0、scipy 1.18.1、threadpoolctl 3.8.0。

- `smoke` 完成。{'file': 'smoke.mp4', 'frames': 75, 'seconds': 3.0, 'resolution': '960x540', 'codec': 'h264', 'bytes': 53360}
- `dev` 完成。专家开发集 20/20
- `collect` 完成。
- `train` 完成。
- `evaluate` 完成。
- `video` 完成。{'file': 'demo.mp4', 'frames': 925, 'seconds': 37.0, 'resolution': '960x540', 'codec': 'h264', 'bytes': 357801}
- `verify` 完成。{'episodes': 240, 'verified_video': {'file': 'demo.mp4', 'frames': 925, 'seconds': 37.0, 'resolution': '960x540', 'codec': 'h264', 'bytes': 357801}}

| 控制器 | 成功回合 / 总数 | 成功率 | 全回合平均终点误差 |
|---|---:|---:|---:|
| expert | 60 / 60 | 100.0% | 0.80 mm |
| bc10 | 60 / 60 | 100.0% | 2.58 mm |
| bc30 | 60 / 60 | 100.0% | 2.65 mm |
| bc100 | 60 / 60 | 100.0% | 1.39 mm |

从 10 条增加到 30、100 条示范，成功率依次为 100.00% → 100.00% → 100.00%，全回合平均终点误差依次为 2.58 mm → 2.65 mm → 1.39 mm。
三个模型的成功率持平。
30 条模型的平均误差略高于 10 条模型，100 条模型最低。增加示范对定位精度的改善并不单调。

<!-- /run -->

## 交付清单和空间

场景、控制器、实验、视频和命令入口的路径与作用见 [README.md](README.md)。开发种子 7、100–119，训练种子 1000–1099，验证种子 2000–2019，测试种子 9000–9059，网络种子 42。直接依赖与已验证的间接依赖版本见 [requirements.txt](requirements.txt)。短片、示范、缓存、虚拟环境与逐帧图像列在 Git 忽略规则中。提交用视频路径单独放行。

<!-- size -->

项目交付文件共 19 个，内容合计 502,393 字节。虚拟环境单独占用 317,564 KiB（du -sk）。Git 数据库、外层 bundle、示范缓存和临时文件单独计算。

<!-- /size -->

## 本地 Git 和发布

交付文件都已纳入 main 分支。当前受管工作区不能创建根目录的 .git，提交在独立签出中完成。随交付提供的 `mujoco-push-bc.bundle` 含完整历史，可在普通终端从当前目录执行以下命令获得可直接使用的 Git 仓库。

```bash
git clone -o snapshot -b main ./mujoco-push-bc.bundle ../mujoco-push-bc
cd ../mujoco-push-bc
git status --short --branch
```

**远端发布命令供参考。** 本次工作区起始无远端，环境中未找到 gh，无法确认 GitHub 账号，尚未创建 GitHub 仓库或推送。若需发布，请在安装 GitHub CLI 的终端登录，确认是本人账号且仓库名可用后，在上述新签出中执行：

```bash
gh auth login
gh repo create mujoco-push-bc --private --source=. --remote=origin --push
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

私有仓库需给老师访问权限，也可提交从最终 Git 提交导出的 `mujoco-push-bc.zip`。课程 PDF 后续单独制作。
