# FGO 角色变声（RVC 流水线）

![RVC](https://img.shields.io/badge/RVC-voice%20conversion-8b5cf6) ![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white) ![License MIT](https://img.shields.io/badge/license-MIT-green)

用 **RVC（Retrieval-based Voice Conversion）** 让 FGO 角色说**标准中文**：

```text
中文文本 ──Edge-TTS──> 标准中文语音 ──RVC 变声──> 角色音色的标准中文
```

原理：Edge-TTS 负责发音、声调、语速（原生中文），RVC 只替换音色、保留中文的发音和语调——所以不会有 fish-speech 那种「日本大佐」式的口音和生硬感。

> 同系列另一个项目：[fgo-voice-fishspeech](https://github.com/EleinaK/fgo-voice-fishspeech) —— 用 fish-speech 1.5.1 零样本克隆，适合**日语**。

## 实测效果（2026-10-28）

| 角色 | 训练素材 | 音色相似度* | 中文识别（ASR） |
| --- | --- | --- | --- |
| morgan 摩根 | 11.5 分钟 / 150 epochs | 0.86~0.91 | 常见句 0% 错字（「御主」会被听成「玉竹」，音近） |
| caster 阿尔托莉雅·卡斯特 | 17.4 分钟 / 150 epochs | 0.79~0.86 | 常见句 0% 错字 |
| jeanne_alter 贞德〔Alter〕 | 6.2 分钟 / 150 epochs | 0.79~0.85 | 常见句 0% 错字（「御主」同上） |
| saber 阿尔托莉雅·潘德拉贡 | — | — | 已训练模型，试听见原机（未随仓库） |

\* 用同角色参考音频对比相似度；数字来自原机评估脚本，仅作量级参考。

## 这个仓库有什么

```text
generate.py         命令行生成：中文文本 → 角色音色 wav（Edge-TTS + RVC）
voice_gen.py        统一生成器：读 voices.json，rvc / fishref 两种声线都能调，--list 查看
voice_gui.pyw       Tkinter 图形界面（声线下拉框、文本、语速/音高/变调、试听）
prepare_dataset.py  从 FGO 语音包筛干净台词做训练集（转 44.1kHz 单声道、去静音、统一响度）
run_train.py        RVC 训练流水线（切段、特征、训练、导出 .pth/.index）
voices.json         声线注册表（4 个 FGO RVC 声线 + 其它角色；还有一个 fishref 声线）
requirements.txt    依赖清单（按原环境锁定）
声线清单.md          全部声线（含 fishref）与素材来源/状态
微调声线清单.md      fish-speech 微调声线记录（配合 voice_gen 的 fishref）
```

**不随仓库分发**：RVC 主程序与权重（`rvc/`）、`.venv`、训练素材 `dataset/`、检索索引 `.index`、`outputs/`、诊断日志。要跑起来需自备 RVC 环境与权重。

## 环境与目录约定

- Windows 11 x64、Python 3.12、CUDA 12.8（RVC）、Edge-TTS（需要网络）
- 默认按「两个项目同级」的布局找文件：

```text
<ROOT>/                          ← 本仓库根（原 E:\FGO_VC）
├── generate.py / voice_gen.py / ...
├── rvc/                         ← RVC 主程序（自备）：
│   ├── assets/weights/<角色>.pth  训练好的模型（自备）
│   └── logs/<角色>/               训练中间文件 + *.index（自备）
├── outputs/                     ← 生成结果
└── work/                        ← 临时 wav
<ROOT>/../FishAudio/             ← fish-speech 目录（可选，仅 voice_gen 的 fishref 声线）
<ROOT>/../FGO语音/               ← FGO 语音包（可选，训练/评估用；prepare_dataset.py 默认读这里）
```

脚本里的根目录都用 `Path(__file__).resolve().parent` 计算；`voice_gen.py` 找 fish-speech 用 `ROOT.parent / "FishAudio"`，找不到 fish 时 rvc 声线仍可正常用。

## 快速开始

```powershell
# 0) 依赖（建议独立 venv）
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
# 另需按 RVC 官方方式准备 rvc/ 目录与权重（放到 rvc/assets/weights/<char>.pth、rvc/logs/<char>/*.index）

# 1) 生成一句
.\.venv\Scripts\python.exe generate.py --char morgan --text "欢迎回来，今天辛苦了。"

# 2) 统一生成器（推荐，支持 --list）
.\.venv\Scripts\python.exe voice_gen.py --list
.\.venv\Scripts\python.exe voice_gen.py --voice fgo_morgan --text "欢迎回来，御主。" --rate -10% --pitch -3Hz

# 3) 图形界面
.\.venv\Scripts\python.exe voice_gui.pyw

# 4) 训练新角色（可选）
.\.venv\Scripts\python.exe prepare_dataset.py
.\.venv\Scripts\python.exe run_train.py morgan --epochs 200 --batch 4
```

`generate.py` 常用参数：`--voice`（Edge-TTS 音色，默认 `zh-CN-XiaoxiaoNeural`）、`--rate`、`--pitch`、`--pitch-shift`（RVC 半音偏移）、`--index-rate`（默认 0.75，越高越像训练素材但更死板）、`--protect`、`--rms-mix-rate`、`--out`。

## 声线一览

`voices.json` 注册了 10 个声线：FGO 4 个（morgan / caster / jeanne_alter / saber，RVC）+ 其它作品角色（mortis、takamatsu_penguin、wakaba_a、wakaba_b、uma_mambo）+ 一个日语 fishref 声线（anon_ja）。明细与素材来源见 [声线清单.md](声线清单.md)。

## 已知限制

- 「御主」这类词经过 RVC 后偶尔被听成「玉竹」——**音近不是错**；介意的话换「你 / 您」
- RVC 只换音色、不改语气：想要更冷/更平，调 Edge-TTS 的 `--rate -15% --pitch -3Hz`
- 音色相似度很依赖训练素材：**干净、无 BGM、无混响、有不同语调**的台词越多越稳（实测 6–17 分钟可用，150 epochs）
- 权重、训练集、推理结果都没有随仓库分发；`voices.json` 里的权重路径是相对 `rvc/assets/weights/` 的占位约定
- 换机器/换盘后，只需保证上面的目录布局即可；脚本里没有硬编码的本机路径

## 许可与声明

- 本仓库脚本与文档：MIT（见 [LICENSE](LICENSE)）
- RVC（Retrieval-based Voice Conversion）为 MIT 许可；Edge-TTS 为微软服务，请遵守其使用条款
- 《Fate/Grand Order》及角色语音素材版权归原权利方所有；本项目仅供学习研究，**禁止商用、禁止伪造他人声音或用于诈骗**；不要用它冒充真人

更细的说明与验收记录见 [声线清单.md](声线清单.md)、[微调声线清单.md](微调声线清单.md)；原机 README 中的效果与参数结论已并入本文件。
