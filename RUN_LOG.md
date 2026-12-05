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

## 实验执行记录

<!-- run -->

此处等待 `python -m pushbc all` 成功结束后写入真实的时间、依赖版本、开发集表现、统一测试结果和视频规格。当前会话尚未验证 MuJoCo 真实接触、模型训练与加载、测试成功率或 MP4。

<!-- /run -->

## 交付清单和空间

场景、控制器、实验、视频和命令入口的路径与作用见 [README.md](README.md)。开发种子 7、100–119，训练种子 1000–1099，验证种子 2000–2019，测试种子 9000–9059，网络种子 42。直接依赖锁定版本见 [requirements.txt](requirements.txt)。短片、示范、缓存、虚拟环境与逐帧图像列在 Git 忽略规则中。提交用视频路径单独放行。

<!-- size -->

项目交付文件共 10 个，内容合计 44,134 字节。虚拟环境单独占用 12,728 KiB（du -sk）。Git 数据库、外层 bundle、示范缓存和临时文件单独计算。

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

## 本地 Git 和发布

本目录中的 `mujoco-push-bc.bundle` 是完整 Git 源码快照。可用 `git bundle list-heads mujoco-push-bc.bundle` 查看提交哈希。在普通终端恢复本目录的 Git 元数据时，先确认仍无 .git，然后执行以下命令。mixed reset 保留磁盘上的文件，可在完成实验后再暂存新产物。

```bash
git init -b main
git fetch ./mujoco-push-bc.bundle main
git reset --mixed FETCH_HEAD
git status --short --branch
```

也可以在相邻的空目录克隆：`git clone -o snapshot -b main ./mujoco-push-bc.bundle ../mujoco-push-bc`。这种方式会得到新的工作目录，按 README 的快速开始重建 .venv。

**供实验通过后使用。** 先用 `git add` 明确纳入实际产物，检查文件清单，再提交。在安装 gh 并登录自己的 GitHub 账号、确认私有仓库名可用后，才运行创建命令。先前本机无 Git 作者配置，正式署名可在本项目中用 `git config user.name` 和 `git config user.email` 设置。

```bash
git add README.md RUN_LOG.md models/ results/ media/demo.mp4
git diff --cached --stat
git commit -m "保存行为克隆模型、闭环实验结果和演示视频"
gh auth status
gh repo create mujoco-push-bc --private --source=. --remote=origin --push
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

本次尚未向 GitHub 创建仓库或推送。私有仓库需给老师访问权限；也可在最终提交后用 `git archive -o ../mujoco-push-bc.zip HEAD` 导出源码、模型、CSV 和视频。课程 PDF 后续单独制作。
