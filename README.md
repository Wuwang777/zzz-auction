<div align="center">

<img src="assets/preview/logo-auction.png" alt="ZZZ Auction 项目图标" width="120" />

# ZZZ Auction

**基于计算机视觉与组合概率模型的桌面拍卖估值与决策参考工具**

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-Vision%20|%20Solver%20|%20Executor-brightgreen)

[界面预览](#-界面预览) · [免责声明](#%EF%B8%8F-免责声明) · [功能介绍](#%EF%B8%8F-功能介绍) · [快速开始](#-快速开始) · [进阶配置](#%EF%B8%8F-进阶配置) · [项目结构](#-项目结构) · [测试验证](#-测试与验证)

</div>

---

## 📸 界面预览

### 核心功能面板（对局决策 / 战绩拆解 / 推理与策略设置）

<div align="center">
  <img src="assets/preview/overview.png" alt="核心功能面板预览" width="100%" />
</div>

### 单局复盘与棋盘还原（结算指标 / 竞拍前已知棋盘 / 结算真实棋盘与线索）

<div align="center">
  <img src="assets/preview/replay.png" alt="单局复盘与棋盘还原预览" width="100%" />
</div>

---

## ⚠️ 免责声明

1. **学习与交流用途**：本项目完全免费开源，仅供个人学习计算机视觉（OCR / 图像特征匹配）、组合概率建模及桌面端三层解耦架构使用。
2. **纯视觉分析原理**：本项目仅通过系统截图接口采集窗口画面并进行本地离线图像识别与数学计算，**不读取或修改游戏内存、不注入任何进程、不篡改客户端文件或拦截网络通信**。
3. **风险自负**：使用者需自行遵守相关软件与平台的用户协议。因使用本项目产生的一切风险与后果均由使用者自行承担，开发者不承担任何直接或连带责任。
4. **严禁商业牟利**：本项目未授权任何个人、商家、自媒体或第三方平台进行打包售卖、付费引流或用于商业代练服务。任何通过非官方渠道购买或使用所引发的纠纷均与本项目无关。
5. **无售后服务**：本项目按“现状（AS IS）”提供，开发者不提供任何形式的商业化售后或担保服务。

---

## 🛠️ 功能介绍

- **👁️ 本地离线视觉识别**
  - 基于 ONNX Runtime 的轻量级 OCR 与图像特征模板匹配，实时解析棋盘格局、藏品品类、品质轮廓、线索文本与当前出价阶段。
  - 内置区域级精确缓存（棋盘哈希 + OCR LRU 缓存），静态帧复用显著降低 CPU/GPU 占用。
- **🧮 双引擎估值与概率求解**
  - **规则估值引擎**：面向常规场景的快速区间估值与风险控制。
  - **精确组合引擎（`exact_calc`）**：基于预计算先验分布与线索约束，对当前棋盘价值分布、终拍参考上限及各线索边际收益进行量化评估。
  - 自动识别当前对局代理人并按对应技能特征调整信息约束。
- **🖥️ 轻量桌面面板与画面标注**
  - 使用 `pywebview`（Microsoft Edge WebView2）构建现代浅色/深色双主题侧边栏，实时呈现棋盘还原、估值区间、收益拆解与历史回放。
  - 支持原生无边框、鼠标穿透的画面标注层，直观标出当前参考选项；亦提供可选的前台辅助交互能力（默认关闭，支持全局 `F4` 随时启停，仅窗口前台生效）。
- **⚡ 多推理后端支持**
  - 默认使用 CPU（4 线程）开箱即用；可在设置面板按硬件环境切换 **DirectML** 或 **TensorRT-RTX** 加速，初始化失败时自动平滑回退至 CPU。
- **📼 对局记录与离线回放**
  - 自动在本地 `logs/` 目录按日期记录对局 JSON（如 `logs/20261207/210351_log.json`，不保存对局截图），支持无游戏环境下的桌面窗口回放与参数复盘。

---

## 🚀 快速开始

### 环境要求

- **操作系统**：Windows 10 / 11（x64）
- **运行环境**：Python 3.12、[uv 安装指南](https://docs.astral.sh/uv/getting-started/installation/)
- **界面依赖**：Microsoft Edge WebView2 Runtime（Windows 10/11 通常已预装）

### 安装与启动

在项目根目录打开 PowerShell。首次执行 `uv run` 会自动创建虚拟环境，并安装 `pyproject.toml` 中声明的依赖。

```powershell
# 可选：运行启动自测，验证资源、模型与估值链路
uv run main.py --self-test "$env:TEMP\zzz-auction-selftest.json"

# 启动桌面应用
uv run main.py
```

### 常用命令行参数

| 命令                                    | 说明 |
| --------------------------------------- | ---- |
| `uv run main.py`                        | 启动桌面端主界面与实时画面识别 |
| `uv run main.py --self-test <json_path>` | 执行离线自检并输出版本、资源计数与样例决策到指定文件 |
| `uv run main.py --replay`               | 在桌面窗口回放最近一局记录（跳过抓屏与 OCR） |
| `uv run main.py --probe`                | 在终端打印初始化状态与本地历史记录摘要 |

---

## ⚙️ 进阶配置

### 推理设备与辅助设置

- **OCR 推理设备**：在「设置 → OCR 推理设备」中可切换 `CPU`、`DirectML` 或 `TensorRT-RTX`，切换后自动重载模型。
  - TensorRT-RTX 在独立进程里按需预热。每种固定输入尺寸使用独立推理会话，检测和识别合计最多保留 16 个，超出时淘汰最久未使用的会话。切换设备或退出时会释放整个会话池。
  - 首次遇到新尺寸时，后台编译可能需要数秒。预热期间由 CPU 补算，识别会暂时变慢，预热完成后自动使用 GPU。超出模板范围的输入仍由 CPU 单次补算。CPU 和 DirectML 的输入尺寸策略不变。
  - TensorRT-RTX 模式下主进程和 OCR 进程的私有提交合计达到 6 GiB，或 GPU 模式下扫描遇到 `MemoryError`，助手会尝试释放当前引擎并临时切到 CPU，保留原设备设置。内存保护触发后需要手动切换设备或重启才能恢复 GPU 加速。警告和错误记录在 `logs/app.log`。
- **窗口与辅助**：支持配置窗口置顶、画面标注层、藏品保留筛选（Z 级 / S 级）及前台辅助开关（默认关闭，`F4` 快捷键可随时切换）。
- **本地偏好存储**：界面配置保存在 `logs/ui_prefs.json`，对局日志按 `./logs/{date}/{time}_log.json` 保存在 `logs/`。

### 图鉴价格与模板自定义

- **调整藏品估值**：编辑 `assets/catalog/items.csv` 中对应行的 `value` 并重启即可生效（均价反推沿用 50 粒度）。
- **自定义卡面模板**：将单张卡面截图放入 `assets/templates/cards/`，以三位藏品编号命名（如 `000.png`），需覆盖 `(15, 47, 75, 107)` 艺术区。
- **自定义品类图标**：将 `28×28` 图标放入 `assets/templates/icons/`，以 `items.csv` 中的品类名称命名。
- 启动时合法 PNG 自动覆盖同键特征向量，缺失或无效图片自动回退至内置向量；`assets/templates/reference/` 提供图鉴参考总览图。

---

## 📐 项目结构

项目采用 **视觉（Vision）/ 求解（Solver）/ 执行（Executor）** 三层解耦设计，跨层通信严格经由 `contracts.py` 定义的数据契约完成，并由自动化架构测试约束：

```text
├── main.py                      # 程序入口（--self-test / --probe / --replay）
├── requirements.txt             # Python 依赖清单
├── pyproject.toml               # 项目元信息与环境约束
├── auction_advisor/
│   ├── app.py                   # 应用引导与命令行调度
│   ├── desktop.py               # pywebview 桌面主窗口与前后端桥接
│   ├── pipeline.py              # 单帧编排器（唯一连接三层的组装点）
│   ├── contracts.py             # 跨层不可变数据契约（Observation / Decision / Action）
│   ├── vision/                  # 视觉层：OCR 引擎、屏幕解析、帧合并与精确缓存
│   ├── solver/                  # 求解层：无状态估值求解与动作推导
│   ├── executor/                # 执行层：坐标映射、原生悬浮提示窗与前台交互
│   └── calc_exact/              # 精确组合估值与线索边际收益模型
├── ui/                          # 桌面端前端界面（HTML / CSS / JS）
├── assets/
│   ├── catalog/                 # 藏品图鉴元数据（items.csv）
│   ├── models/                  # ONNX 文字检测与识别模型
│   ├── strategies/              # 策略配置与预计算分布数据
│   └── templates/               # 图像特征向量、自定义 PNG 目录与参考图
└── tests/                       # 单元测试与架构依赖约束测试
```

---

## 🧪 测试与验证

运行全量单元测试（包含三层架构依赖隔离检查）：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

---

## 🤝 参与贡献

欢迎通过 Issue 反馈识别误差，或提交 Pull Request 改进算法与界面。

### 贡献实盘数据

欢迎分享实盘记录，供大家回测和比较估值策略。

1. Fork 本仓库。
2. 在你的 Fork 中创建 `./backtest_data/{github_username}/`，把 `{github_username}` 替换成你的 GitHub 用户名，再将你愿意公开分享的实盘数据放进去。可以直接保留按日期分组的目录结构。
3. 提交这些文件，并向本仓库发起 Pull Request。

### 贡献代码

提交代码前请确保：

1. 全量单元测试与 `tests/test_architecture.py` 架构约束全部通过；
2. 不提交仓库根目录下的 `logs/`、临时脚本或敏感信息；
3. 严格遵守本项目的纯视觉分析原则与开源学习定位。
