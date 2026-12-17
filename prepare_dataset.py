# -*- coding: utf-8 -*-
"""RVC 训练数据准备：从 FGO 语音包筛选干净台词 → 统一 wav（44.1kHz 单声道 16bit）

用法（用 fish-speech 的 venv 跑即可，只需要 soundfile）：
  FishAudio\\fish-speech\\.venv\\Scripts\\python.exe ROOT\\prepare_dataset.py
输出：ROOT\\rvc\\dataset\\<角色>\\*.wav
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

SRC = ROOT.parent / "FGO语音"
OUT = ROOT / "rvc" / "dataset"
SR = 44100
PEAK = 0.95
HEAD_PAD = 0.08
TAIL_PAD = 0.15

# 角色 -> (源文件夹, 允许的分类/条目标签关键词)
CHARACTERS = {
    "morgan": ("摩根", ["个人空间", "召唤和强化", "开始", "胜利"]),
    "caster": ("阿尔托莉雅·卡斯特", ["个人空间", "召唤和强化", "开始", "胜利"]),
    "jeanne_alter": ("贞德Alter", ["个人空间", "召唤和强化", "开始", "胜利"]),
    "saber": ("阿尔托莉雅·潘德拉贡", ["个人空间", "召唤和强化", "开始", "胜利"]),
}


def frames_db(mono, sr, win=0.02):
    hop = max(1, int(sr * win))
    n = len(mono) // hop
    if n == 0:
        return np.array([-120.0])
    block = mono[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(block**2, axis=1))
    return 20 * np.log10(rms + 1e-12)


def trim_silence(mono, sr):
    db = frames_db(mono, sr)
    top = float(np.percentile(db, 95))
    thresh = max(top - 45.0, -50.0)
    voiced = np.where(db > thresh)[0]
    hop = int(sr * 0.02)
    if len(voiced) == 0:
        return mono
    start = max(0, int(voiced[0] * hop - HEAD_PAD * sr))
    end = min(len(mono), int((voiced[-1] + 1) * hop + TAIL_PAD * sr))
    return mono[start:end]


def main():
    rows = []
    with (SRC / "总清单.tsv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    by_servant = defaultdict(list)
    for r in rows:
        by_servant[r["从者"]].append(r)

    summary = {}
    for char, (servant, cats) in CHARACTERS.items():
        out_dir = OUT / char
        out_dir.mkdir(parents=True, exist_ok=True)
        total = 0.0
        n = 0
        for r in by_servant[servant]:
            tag = r["分类"] + r["条目"]
            if not any(c in tag for c in cats):
                continue
            p = SRC / servant / r["文件"]
            if not p.is_file():
                continue
            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
            if sr != SR:
                continue
            mono = data.mean(axis=1)
            dur = len(mono) / sr
            if dur < 1.0:
                continue
            mono = trim_silence(mono, sr)
            peak = float(np.max(np.abs(mono)))
            if peak <= 1e-5:
                continue
            if peak > PEAK:
                mono = mono * (PEAK / peak)
            out = out_dir / (p.stem.replace("〔", "_").replace("〕", "_") + ".wav")
            sf.write(str(out), mono, SR, subtype="PCM_16")
            total += len(mono) / SR
            n += 1
        summary[char] = (n, total)
        print(f"{char:14s} {servant:16s} {n:3d} 条  {total/60:5.1f} 分钟 → {out_dir}")

    print("\n总计：")
    for k, (n, t) in summary.items():
        print(f"  {k:14s} {n:3d} 条  {t/60:5.1f} 分钟")


if __name__ == "__main__":
    main()
