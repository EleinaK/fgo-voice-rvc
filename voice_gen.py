# -*- coding: utf-8 -*-
"""统一语音生成工具：中文声线走 Edge-TTS + RVC；日语声线走本地 fish-speech 参考模板。

用法：
  python voice_gen.py --list
  python voice_gen.py --voice wakaba_b --text "欢迎回来，今天辛苦了。"
  python voice_gen.py --voice anon_ja --text "おはよう。今日も一緒に頑張りましょう。"

可选：
  --rate / --pitch / --pitch-shift（中文 RVC 声线的语气调节）
  --out 输出路径
"""
import argparse
import datetime as _dt
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RVC = ROOT / "rvc"
RVC_PY = ROOT / ".venv" / "Scripts" / "python.exe"
FISH_PY = ROOT.parent / "FishAudio" / "fish-speech" / ".venv" / "Scripts" / "python.exe"
FISH_SCRIPT = ROOT.parent / "FishAudio" / "scripts" / "test_tts.py"
WORK = ROOT / "work"
OUT_DIR = ROOT / "outputs"
REGISTRY = ROOT / "voices.json"

PROTECT = "0.5"
RMS_MIX = "0.5"
RESAMPLE_SR = "44100"


def load_registry():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def latest_index(voice_key):
    d = RVC / "logs" / voice_key
    if not d.is_dir():
        return None
    cands = sorted(d.glob("added_*.index"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def tts_to_wav_via_edge(text, voice, rate, pitch, out_wav):
    """Edge-TTS 合成中文，转成 44.1k 单声道 wav（复用 FGO 工具里的实现）。"""
    import sys
    sys.path.insert(0, str(ROOT))
    import generate as fgo_gen  # noqa: E402

    import asyncio
    mp3 = out_wav.with_suffix(".mp3")
    asyncio.run(fgo_gen._edge_tts(text, voice, rate, pitch, mp3))
    fgo_gen.mp3_to_wav(mp3, out_wav)
    mp3.unlink(missing_ok=True)


def gen_rvc(cfg, text, args, out):
    WORK.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tts_wav = WORK / f"{args.voice}_{stamp}_tts.wav"
    print(f"[1/3] Edge-TTS 合成中文（{args.voice_name}）...")
    tts_to_wav_via_edge(text, args.tts_voice, args.rate, args.pitch, tts_wav)
    print(f"      {tts_wav.name}")

    weight = (ROOT / cfg["weight"]).resolve()
    if not weight.is_file():
        raise SystemExit(f"[x] 模型不存在: {weight}")
    index = latest_index(args.voice)
    print(f"[2/3] RVC 变声 → {weight.name}" + (f"  index={index.name}" if index else ""))
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(RVC)
    env["PATH"] = str(RVC) + os.pathsep + env.get("PATH", "")
    cmd = [str(RVC_PY), "infer/cli.py", "--model", str(weight),
           "--input", str(tts_wav), "--output", str(out),
           "--f0-method", "rmvpe", "--format", "wav",
           "--index-rate", "0.0", "--protect", PROTECT,
           "--rms-mix-rate", RMS_MIX, "--resample-sr", RESAMPLE_SR]
    if args.pitch_shift:
        cmd += ["--pitch", str(args.pitch_shift)]
    r = subprocess.run(cmd, cwd=str(RVC), env=env, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit(f"[x] RVC 失败 (exit {r.returncode})")
    print(f"[3/3] 完成 → {out}")


def gen_fishref(cfg, text, out):
    print(f"[1/2] 本地 fish-speech 合成（参考模板 {cfg['reference_id']}）...")
    cmd = [str(FISH_PY), str(FISH_SCRIPT), "--text", text,
           "--reference-id", cfg["reference_id"], "--output", str(out)]
    r = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not out.exists():
        raise SystemExit("[x] fish-speech 生成失败")
    print(f"[2/2] 完成 → {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default=None, help="声线 key（--list 查看）")
    ap.add_argument("--text", default=None, help="要生成的内容")
    ap.add_argument("--rate", default="+0%")
    ap.add_argument("--pitch", default="+0Hz")
    ap.add_argument("--pitch-shift", type=int, default=0)
    ap.add_argument("--tts-voice", default="zh-CN-XiaoxiaoNeural")
    ap.add_argument("--out", default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    reg = load_registry()
    if args.list or not args.voice:
        print(f"{'key':22s} {'类型':8s} 说明")
        for k, v in reg.items():
            print(f"{k:22s} {v['type']:8s} {v['display']}")
        return 0
    if args.voice not in reg:
        raise SystemExit(f"[x] 未知声线: {args.voice}（--list 查看）")
    if not args.text:
        raise SystemExit("[x] 需要 --text")
    cfg = reg[args.voice]
    args.voice_name = cfg["display"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else OUT_DIR / f"{args.voice}_{stamp}.wav"

    if cfg["type"] == "rvc":
        gen_rvc(cfg, args.text, args, out)
    elif cfg["type"] == "fishref":
        gen_fishref(cfg, args.text, out)
    else:
        raise SystemExit(f"[x] 未知类型: {cfg['type']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
