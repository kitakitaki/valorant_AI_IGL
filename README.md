# VALORANT AI IGL · 无畏契约 AI 战术指挥（隐世修所 1080p）

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)

一个面向《无畏契约》（VALORANT）的 **宏观战术指挥（In-Game Leader, IGL）研究原型**。
针对选手兼任指挥时“一边对枪、一边记习惯算经济”导致的认知过载问题，本项目将 **高频小地图连续时空数学建模** 与 **大语言模型因果推理 + 反云玩家规则质检** 结合，在每回合准备阶段（买枪阶段）按下 `Tab` 后约 **1.4 秒**（纯文字）或 **~2.5 秒**（含流式语音）输出一条 **55~95 字、带明确因果总思路与条件分支的五排实战指令**。

> **免责与合规声明（Disclaimer）**
> 本项目仅采用操作系统标准外部只读截屏接口（`mss`），**绝不读取游戏内存、绝不注入 DLL、绝不模拟键鼠输入**。代码仅面向学术研究、赛事复盘与自定义房间训练赛实验用途，请严格遵守 Riot Games 用户协议与反作弊政策，切勿在违反游戏条款的场景下使用。

---

## 核心设计亮点

```mermaid
flowchart LR
    A["1080p 高频小地图采样 (2 FPS)"] --> B["连续时空数学引擎<br/>2D KDE / 有效行为熵 / 双人绑定 / 回防触发速度"]
    C["准备阶段 Tab 硬数据<br/>经济 / 交火距离法则 / 阵容"] --> D["特征感知职业 IGL 三元组检索<br/>(VCT 隐世修所宏观决策库)"]
    B --> D
    D --> E["两步式战术大脑 (DeepSeek V4.1 / Gemini)<br/>Step 1: 锁死因果总思路 thesis<br/>Step 2: 生成 55~95 字极简分工口令"]
    E --> F["毫秒级反云玩家质检 (TacticalCritic)<br/>拦截技能误用 / 哨位送死 / 地形穿帮"]
    F --> G["纯文字 / 置顶浮窗 / 可选双路语音播报"]
```

1. **去点位化的连续时空数学建模**（[`core/math_engine.py`](core/math_engine.py)）
   - 上游所有计算均在归一化连续空间 $[0, 1]^2$ 进行，不强依赖人工硬编码点位标签。
   - 自动计算每个对手的 **二维高斯核密度场（2D KDE）**、**扣除核下界的有效空间行为熵 $H_{\text{eff}} \in [0, 1]$**（识别死守/高频前压/多变轮换）、**动态交互图双人绑定矩阵**、**敌方回防触发速度（秒）**与 **经济→最佳交火距离硬法则**。
   - 6 回合 2,700 条轨迹点分析仅耗时 **`~35 ms`**。
2. **强制“先定因果总思路，再落极简分工”两步架构**（[`core/tactical_brain.py`](core/tactical_brain.py)）
   - 根治大模型“拼凑技能词、缺乏灵魂”的通病：强迫模型先锁定唯一核心因果（如 *“我方短枪需拉近距离且对面回防极快 → Fake A 骗走人后抱团 Rush B”*），再围绕该主轴按英雄名点名分工并给出 Plan B 条件分支。
   - 原生支持 **DeepSeek V4.1**（默认 `deepseek-flash` 关闭长思考并直连国内端点）与 **Google Gemini** 双后端。
3. **毫秒级“反云玩家”确定性质检器**（[`core/tactical_critic.py`](core/tactical_critic.py)）
   - 自动拦截技能机制误用（如“猎枭开大封路”）、职责错误（如“派零/奇乐单人清车库”）、隐世修所地形连通错误（如“车库配中路夹 C”或“在 A 厅抓前压”）以及攻防术语串台，触发时自动极速纠偏。
4. **职业 IGL 三元组语料库与 SFT 微调管道**（[`knowledge/haven_igl_triplets.json`](knowledge/haven_igl_triplets.json)、[`core/build_igl_corpus.py`](core/build_igl_corpus.py)）
   - 内置 16 条高纯度隐世修所攻防决策三元组（融合 VCT 冠军赛复盘与 Sliggy/FNS 隐世修所宏观体系），并支持将任意 `.srt`/`.txt` 职业教练复盘字幕自动清洗蒸馏、质检入库并导出标准 ChatML SFT 微调集（[`data/sft_haven_igl.jsonl`](data/sft_haven_igl.jsonl)）。

---

## 6 场景隐世修所基准实测结果

在 6 个覆盖攻防、快/慢回防、ECO 短枪、奇乐大招死守、防强起冲锋与破多路假打的标准场景上实测（详见 [`data/benchmark_v2_final.json`](data/benchmark_v2_final.json)）：

| 模型（关闭长思考） | 6 场景质检一次通过率 | 平均推理延迟 | 最慢推理延迟 | 特点 |
| :--- | :---: | :---: | :---: | :--- |
| **`deepseek-flash`** *(DeepSeek-V4.1-Flash)* | **100% (6/6，0 重试)** | **1.37 s** | **1.67 s** | 默认推荐，极速响应，总思路清晰稳定 |
| **`deepseek-v4-pro`** | **100% (6/6，0 重试)** | **3.75 s** | **3.91 s** | 英雄配合细节更细腻，适合放宽延迟时使用 |

---

## 目录结构

```text
valorant_AI_IGL/
├── config/haven_1080p.json           # 1080p 隐世修所 ROI 与末端中文报点翻译锚点
├── knowledge/
│   ├── agents.json                   # 15 名常用英雄机制卡与技能误用红线
│   ├── haven_rules.json              # 隐世修所地形拓扑与交火常识硬约束
│   ├── haven_igl_triplets.json       # 16 条隐世修所职业 IGL 因果三元组库
│   └── haven_playbook.json           # VCT 冠军赛隐世修所复盘种子剧本
├── core/
│   ├── math_engine.py                # 连续时空数学引擎（KDE/熵/双人绑定/回防速度/经济距离）
│   ├── tactical_brain.py             # 两步总思路云端决策大脑（DeepSeek V4.1 / Gemini）
│   ├── tactical_critic.py            # 毫秒级反云玩家规则质检器
│   ├── screen_capture.py             # MSS 纯外部只读 1080p 截屏
│   ├── live_vision.py                # 2 FPS 小地图红/青实体提取与轨迹关联器
│   ├── tts_speaker.py                # 可选分句并行 Edge-TTS 与虚拟声卡双路播报
│   ├── vct_extractor.py              # 1080p VCT 录像小地图轨迹提取 & 视频剧本提炼
│   └── build_igl_corpus.py           # 职业复盘字幕蒸馏与 SFT JSONL 导出工具
├── tools/calibrate_live_1080p.py     # 10 秒实机 1080p 小地图 ROI 交互式校准工具
├── data/
│   ├── benchmark_v2_final.json       # 6 场景双模型实测基准报告
│   └── sft_haven_igl.jsonl           # 导出的首批 16 条 SFT 微调样本
├── demo_haven_sim.py                 # 6 回合离线端到端仿真脚本
├── benchmark_haven_igl.py            # 6 场景职业 IGL 压力测试脚本
└── live_haven_igl.py                 # 隐世修所 1080p 实机主程序（默认纯文字，可选浮窗/语音）
```

---

## 快速开始

### 1. 安装依赖（Python 3.10+，Windows）
```powershell
git clone https://github.com/kitakitaki/valorant_AI_IGL.git
cd valorant_AI_IGL
pip install -r requirements.txt
```

### 2. 配置云端 API Key（默认 DeepSeek V4.1）
```powershell
$env:DEEPSEEK_API_KEY = "sk-你的DeepSeek密钥"
```
*(若使用 Google Gemini API，也可设置 `$env:GEMINI_API_KEY` 并配合 `--provider gemini`。)*

### 3. 跑通 6 回合离线仿真 & 基准测试
```powershell
python demo_haven_sim.py
python benchmark_haven_igl.py --models deepseek-flash
```

### 4. 自定义房间 / 实机 1080p 试跑（默认纯文字模式，约 1.4s 出字）
1. 游戏内小地图设置：**旋转 = 固定（Fixed）**、**保持玩家居中 = 关闭（Off）**。
2. 首次校准个人小地图框（10 秒，5 秒倒计时内切回游戏后鼠标框选小地图回车保存）：
   ```powershell
   python tools/calibrate_live_1080p.py
   ```
3. 启动主程序（双屏直接看终端；单屏无边框窗口化可加 `--overlay` 弹出顶部半透明浮窗；如需语音播报加 `--voice`）：
   ```powershell
   python live_haven_igl.py --side 进攻 --ally "霓虹,铁臂,幽影,猎枭,零" --enemy "捷风,铁臂,幽影,猎枭,奇乐"
   ```

#### 局内快捷键
| 按键 | 功能 |
| :---: | :--- |
| **`Tab`** | 准备阶段按下 → 分析历史回合 → 输出文字指令（单回合冷却锁，防重复触发） |
| **`F5` / `F4`** | 回合结束记【胜】/【负】→ 归档轨迹并解锁下回合 `Tab` |
| **`F6`** | 切换本回合经济（长枪 / ECO短枪 / 半起奖励 / 长枪打ECO） |
| **`F7`** | 换边（第 13 回合也会自动换边） |
| **`F8`** | 强制立刻重新生成一次 |
| **`F9`** | 隐藏浮窗 / 打断语音 |
| **`F12`** | 安全退出并存档本局日志 |

### 5. （可选）接入虚拟声卡播进游戏小队语音
安装免费的 [VB-Audio Virtual Cable](https://vb-audio.com/Cable/)，在 Windows 声音控制面板将真实麦克风“侦听此设备”至 `CABLE Input`，游戏音频输入选 `CABLE Output` 且小队语音设为自由麦，启动时加上 `--voice` 即可实现“游戏房间麦 + 本地耳机”双路同步播报。

### 6. （可选）从 VCT 录像或职业教练复盘字幕扩充语料
```powershell
# 从 1080p VCT 隐世修所录像提取 2 FPS 小地图轨迹
python core/vct_extractor.py --video your_vct_haven_1080p.mp4 --extract-tracks --fps 2

# 从职业复盘字幕 (.srt/.txt) 蒸馏三元组并导出 SFT 微调集
python -m core.build_igl_corpus --input data/raw_reviews/review.srt --export-sft
```

---

## License
[MIT License](LICENSE)
