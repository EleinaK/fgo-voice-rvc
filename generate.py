# -*- coding: utf-8 -*-
"""FGO 角色语音生成：中文文本 → Edge-TTS（标准中文）→ RVC 变声成角色音色

用法：
  ROOT\\.venv\\Scripts\\python.exe ROOT\\generate.py --char morgan --text "欢迎回来，今天辛苦了。"
  可选：
    --voice     Edge-TTS 音色（默认 zh-CN-XiaoxiaoNeural；想看更多：edge-tts --list-voices）
    --rate      语速，如 -10%（高冷/平静可以慢一点）
    --pitch     源音高偏移，如 -3Hz
    --pitch-shift  RVC 音高偏移（半音），用来贴合角色音高
    --out       输出路径（默认 ROOT\\outputs\\<char>_<时间>.wav）
"""
import argparse
import asyncio
import datetime as _dt
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RVC = ROOT / "rvc"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
WORK = ROOT / "work"
OUT_DIR = ROOT / "outputs"

# 角色 -> 权重名（assets/weights 下）
CHARS = ["morgan", "caster", "jeanne_alter", "saber"]


def latest_weight(char: str) -> Path:
    d = RVC / "assets" / "weights"
    cands = sorted(d.glob(f"{char}*.pth"), key=lambda p: p.stat().st_mtime)
    if not cands:
        raise SystemExit(f"[x] 没找到 {char} 的训练权重，请先训练：{d / (char + '.pth')}")
    return cands[-1]


def latest_index(char: str) -> Path | None:
    d = RVC / "logs" / char
    cands = sorted(d.glob("*.index"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


async def _edge_tts(text: str, voice: str, rate: str, pitch: str, out_mp3: Path):
    import edge_tts

    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
    await communicate.save(str(out_mp3))


def mp3_to_wav(src: Path, dst: Path):
    """用 PyAV 把 Edge-TTS 的 mp3 转成 44.1kHz 单声道 wav。"""
    import av
    import numpy as np
    import soundfile as sf

    frames = []
    with av.open(str(src)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=44100)
        for frame in container.decode(stream):
            for rf in resampler.resample(frame):
                frames.append(rf.to_ndarray())
    if not frames:
        raise SystemExit("[x] Edge-TTS 输出为空")
    audio = np.concatenate(frames, axis=1).reshape(-1).astype(np.float32) / 32768.0
    sf.write(str(dst), audio, 44100, subtype="PCM_16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", required=True, choices=CHARS)
    ap.add_argument("--text", required=True)
    ap.add_argument("--voice", default="zh-CN-XiaoxiaoNeural")
    ap.add_argument("--rate", default="+0%")
    ap.add_argument("--pitch", default="+0Hz")
    ap.add_argument("--pitch-shift", type=int, default=0, help="RVC 半音偏移")
    ap.add_argument("--index-rate", type=float, default=0.0,
                    help="检索索引强度；0=不用索引（实测 0 更平滑、更自然）")
    ap.add_argument("--protect", type=float, default=0.5, help="保护清辅音，0~0.5，实测 0.5 更自然")
    ap.add_argument("--rms-mix-rate", type=float, default=0.5, help="音量包络跟随源的比例，0.5 更顺")
    ap.add_argument("--resample-sr", type=int, default=44100, help="输出采样率")
    ap.add_argument("--open", action="store_true", help="生成后自动用系统播放器打开（默认不打开）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    mp3 = WORK / f"{args.char}_{stamp}_tts.mp3"
    wav = WORK / f"{args.char}_{stamp}_tts.wav"
    out = Path(args.out) if args.out else OUT_DIR / f"{args.char}_{stamp}.wav"

    print(f"[1/3] Edge-TTS 合成中文（{args.voice}, rate={args.rate}, pitch={args.pitch}）...")
    asyncio.run(_edge_tts(args.text, args.voice, args.rate, args.pitch, mp3))
    mp3_to_wav(mp3, wav)
    print(f"      {wav}  ({wav.stat().st_size/1024:.0f} KB)")

    weight = latest_weight(args.char)
    index = latest_index(args.char)
    print(f"[2/3] RVC 变声 → {weight.name}" + (f"  index={index.name}" if index else "  (无 index)"))

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(RVC)
    env["PATH"] = str(RVC) + os.pathsep + env.get("PATH", "")
    cmd = [str(PY), "infer/cli.py", "--model", str(weight), "--input", str(wav),
           "--output", str(out), "--f0-method", "rmvpe",
           "--index-rate", str(args.index_rate), "--format", "wav",
           "--protect", str(args.protect), "--rms-mix-rate", str(args.rms_mix_rate),
           "--resample-sr", str(args.resample_sr)]
    if index and args.index_rate > 0:
        cmd += ["--index", str(index)]
    if args.pitch_shift:
        cmd += ["--pitch", str(args.pitch_shift)]
    r = subprocess.run(cmd, cwd=str(RVC), env=env, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"[x] RVC 变声失败 (exit {r.returncode})")

    print(f"[3/3] 完成 → {out}")
    if args.open:
        try:
            os.startfile(str(out))  # noqa: S606
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
