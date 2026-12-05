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

## 实验执行记录

<!-- run -->

此处等待 `python -m pushbc all` 成功结束后写入真实的时间、依赖版本、开发集表现、统一测试结果和视频规格。当前会话尚未验证 MuJoCo 真实接触、模型训练与加载、测试成功率或 MP4。

<!-- /run -->

## 交付清单和空间

场景、控制器、实验、视频和命令入口的路径与作用见 [README.md](README.md)。开发种子 7、100–119，训练种子 1000–1099，验证种子 2000–2019，测试种子 9000–9059，网络种子 42。直接依赖锁定版本见 [requirements.txt](requirements.txt)。短片、示范、缓存、虚拟环境与逐帧图像列在 Git 忽略规则中。提交用视频路径单独放行。

<!-- size -->

项目交付文件共 10 个，内容合计 42,182 字节。虚拟环境单独占用 12,728 KiB（du -sk）。Git 数据库、外层 bundle、示范缓存和临时文件单独计算。

<!-- /size -->

## 恢复操作 · 以下命令供联网终端使用

本次环境已创建。以下命令可在工作区根目录依次补装依赖、运行全部实验、复验和播放。全流程会写回 README 的结果表、视频链接和上述实验记录。

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pushbc all
python -m pushbc demo --policy bc100 --seed 9000
python -m pushbc verify
open media/demo.mp4
```

源码快照保存在 `mujoco-push-bc.bundle` 时，可从相邻目录克隆它以获得普通 Git 工作区。在联网环境中完成实验后，应提交模型、CSV、视频和更新过的说明。若需发布，先确认 gh 登入的是自己的账号，再创建私有远端。命令见交接说明；私有仓库需另外给老师授予访问权限。
