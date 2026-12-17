# -*- coding: utf-8 -*-
"""RVC 训练流水线：预处理 → 提取F0 → 提取HuBERT → 训练 → 训练检索索引

用法：
  ROOT\\.venv\\Scripts\\python.exe ROOT\\run_train.py morgan --epochs 200 --batch 4
  （可选 --only preprocess / f0 / hubert / train / index）

输出：
  ROOT\\rvc\\logs\\<角色>\\           训练中间文件 / 模型
  ROOT\\rvc\\assets\\weights\\<角色>*.pth  最终模型（训练时 -sw 1 自动导出）
  ROOT\\rvc\\logs\\<角色>\\*.index     检索索引
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RVC = ROOT / "rvc"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
DATASET = RVC / "dataset"

CHARACTERS = ["morgan", "caster", "jeanne_alter", "saber"]


def run(cmd, log_file, step, env):
    print(f"\n===== [{step}] {' '.join(str(c) for c in cmd)} =====", flush=True)
    t0 = time.time()
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n\n===== [{step}] {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        f.write(" ".join(str(c) for c in cmd) + "\n")
        f.flush()
        p = subprocess.Popen(
            [str(c) for c in cmd], cwd=str(RVC), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        for line in p.stdout:
            f.write(line)
            f.flush()
            line = line.rstrip("\n")
            if line and ("%|" not in line) and ("it/s" not in line):
                print(line, flush=True)
        code = p.wait()
    dt = time.time() - t0
    print(f"----- [{step}] exit={code} 用时 {dt/60:.1f} 分钟 -----", flush=True)
    if code != 0:
        raise SystemExit(f"步骤 {step} 失败 (exit {code})，日志: {log_file}")
    return dt


def write_config_and_filelist(char):
    """训练前：写 logs/<char>/config.json 和 filelist.txt（等价于 WebUI 的"特征提取"步骤）。"""
    import json
    from random import shuffle

    exp = RVC / "logs" / char
    cfg_dst = exp / "config.json"
    if not cfg_dst.exists():
        cfg = json.loads((RVC / "configs" / "v2" / "40k.json").read_text(encoding="utf-8"))
        cfg.pop("speaker_info", None)
        cfg_dst.write_text(json.dumps(cfg, ensure_ascii=False, indent=4, sort_keys=True) + "\n",
                           encoding="utf-8")
        print(f"  [config] {cfg_dst}")

    gt = exp / "0_gt_wavs"
    feat = exp / "3_feature768"
    f0d = exp / "2a_f0"
    f0nsf = exp / "2b-f0nsf"
    names = (set(p.stem for p in gt.glob("*.wav"))
             & set(p.stem for p in feat.glob("*.npy"))
             & set(p.name[: -len(".wav.npy")] for p in f0d.glob("*.wav.npy"))
             & set(p.name[: -len(".wav.npy")] for p in f0nsf.glob("*.wav.npy")))
    if not names:
        raise SystemExit("没有可训练的有效音频（检查切分/特征是否完成）")
    now = str(RVC)
    opt = []
    for name in sorted(names):
        opt.append("%s/%s.wav|%s/%s.npy|%s/%s.wav.npy|%s/%s.wav.npy|0" % (
            gt.as_posix().replace("\\", "\\\\"), name,
            feat.as_posix().replace("\\", "\\\\"), name,
            f0d.as_posix().replace("\\", "\\\\"), name,
            f0nsf.as_posix().replace("\\", "\\\\"), name,
        ))
    mute = "%s/logs/mute" % now
    for _ in range(2):
        opt.append("%s/0_gt_wavs/mute40k.wav|%s/3_feature768/mute.npy|%s/2a_f0/mute.wav.npy|%s/2b-f0nsf/mute.wav.npy|0"
                   % (mute, mute, mute, mute))
    shuffle(opt)
    fl = exp / "filelist.txt"
    fl.write_text("\n".join(opt), encoding="utf-8")
    print(f"  [filelist] {fl}  {len(opt)} 行（含 2 条静音样本）")
    return len(opt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("char", help="实验名（数据集目录名 rvc/dataset/<char>）")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--only", default=None)
    ap.add_argument("--prep-cpu", action="store_true", help="F0/HuBERT 提取用 CPU（训练时避免抢显存）")
    ap.add_argument("--nproc", type=int, default=4)
    args = ap.parse_args()

    char = args.char
    dataset = DATASET / char
    exp = RVC / "logs" / char
    exp.mkdir(parents=True, exist_ok=True)
    log = exp / "pipeline.log"
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(RVC)
    env["RVC_AUDIO_FORCE_CPU"] = "1"
    env.pop("HTTP_PROXY", None)
    env.pop("HTTPS_PROXY", None)

    if not dataset.is_dir() or not any(dataset.glob("*.wav")):
        raise SystemExit(f"数据集不存在: {dataset}")

    def want(step):
        return args.only is None or args.only == step

    if want("preprocess"):
        run([PY, "-m", "train.preprocess", str(dataset), "40000", str(args.nproc),
             str(exp), "False", "3.7"], log, "preprocess", env)
    if want("f0"):
        if args.prep_cpu:
            cmd = [PY, "-m", "train.dataset.extract_f0", "cpu", str(exp), str(args.nproc), "rmvpe"]
        else:
            cmd = [PY, "-m", "train.dataset.extract_f0", "cuda", "1", "0", "0", str(exp), "True"]
        run(cmd, log, "extract_f0", env)
    if want("hubert"):
        if args.prep_cpu:
            cmd = [PY, "-m", "train.dataset.extract_hubert_feature", "cpu", "1", "0",
                   str(exp), "v2", "False"]
        else:
            cmd = [PY, "-m", "train.dataset.extract_hubert_feature", "cuda", "1", "0", "0",
                   str(exp), "v2", "True"]
        run(cmd, log, "extract_hubert", env)
    if want("train"):
        write_config_and_filelist(char)
        env["RVC_CUDA_GRAPH"] = "0"
        run([PY, "-m", "train.train", "-e", char, "-sr", "40k", "-f0", "1",
             "-bs", str(args.batch), "-g", "0", "-te", str(args.epochs),
             "-se", str(args.save_every),
             "-pg", "assets/pretrained_v2/f0G40k.pth",
             "-pd", "assets/pretrained_v2/f0D40k.pth",
             "-l", "1", "-c", "0", "-sw", "1", "-v", "v2"],
            log, "train", env)
    if want("index"):
        run([PY, "-m", "train.train_index", char, "v2", str(RVC), str(os.cpu_count() or 4), "auto"],
            log, "train_index", env)
    print("\n[done]", char)


if __name__ == "__main__":
    main()
