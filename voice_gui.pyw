# -*- coding: utf-8 -*-
"""声线语音生成器（简单图形界面，本地离线）。

选声线 + 选语气 + 输入文本 → 点生成 → 自动播放。
依赖：ROOT\\finetune\\voice_ft_cli.py；用 fish-speech 的 venv python 启动（有 tkinter）。
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import tkinter as tk
from tkinter import messagebox, ttk

try:
    import winsound
except ImportError:  # 非 Windows 下仅禁用播放
    winsound = None

ROOT = Path(__file__).resolve().parent
FISH_ROOT = ROOT.parent / "FishAudio" / "fish-speech"
FISH_PY = FISH_ROOT / ".venv" / "Scripts" / "python.exe"
CLI = ROOT / "finetune" / "voice_ft_cli.py"
REGISTRY = ROOT / "finetune" / "voices_ft.json"
OUT_ROOT = ROOT / "outputs" / "finetune_demo"

TONES = [
    ("", "默认"),
    ("normal", "平常"),
    ("question", "疑问/惊讶"),
    ("excited", "激动/感叹"),
    ("gentle", "温柔"),
    ("cool", "冷淡/高冷"),
]
DEFAULT_TEXT = "欢迎回来。今天的工作辛苦了，稍微休息一下吧。"
SELFTEST = os.environ.get("VOICE_GUI_SELFTEST") == "1"


def load_voices():
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    items = []
    for key, cfg in reg.items():
        label = f"{cfg.get('display', key)}  ({key})"
        items.append((key, label))
    return items


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("声线语音生成器 · 本地离线")
        self.geometry("780x560")
        self.minsize(680, 480)
        try:
            self.tk.call("tk", "scaling", 1.2)
        except Exception:
            pass
        self.last_wav = None
        self.busy = False
        self._build()

    # ---------- UI ----------
    def _build(self):
        pad = {"padx": 10, "pady": 6}
        header = tk.Label(self, text="声线语音生成器（fish-speech LoRA · 本地离线）",
                          font=("Microsoft YaHei", 14, "bold"))
        header.pack(anchor="w", **pad)

        form = tk.Frame(self)
        form.pack(fill="x", **pad)
        tk.Label(form, text="声线：", font=("Microsoft YaHei", 11)).grid(row=0, column=0, sticky="w")
        self.voice_cb = ttk.Combobox(form, state="readonly", width=34,
                                     font=("Microsoft YaHei", 10))
        self.voice_cb.grid(row=0, column=1, sticky="w", padx=(0, 18))
        tk.Label(form, text="语气：", font=("Microsoft YaHei", 11)).grid(row=0, column=2, sticky="w")
        self.tone_cb = ttk.Combobox(form, state="readonly", width=16,
                                    values=[t[1] for t in TONES], font=("Microsoft YaHei", 10))
        self.tone_cb.current(1)  # 默认选「平常」
        self.tone_cb.grid(row=0, column=3, sticky="w")

        tk.Label(self, text="要生成的内容（中文）：", font=("Microsoft YaHei", 11)).pack(anchor="w", padx=10)
        self.text = tk.Text(self, height=8, font=("Microsoft YaHei", 11), wrap="word")
        self.text.pack(fill="both", expand=False, padx=10, pady=(2, 8))
        self.text.insert("1.0", DEFAULT_TEXT)

        btns = tk.Frame(self)
        btns.pack(fill="x", padx=10)
        self.gen_btn = tk.Button(btns, text="生成语音", command=self.on_generate,
                                 font=("Microsoft YaHei", 11, "bold"), width=14,
                                 bg="#3b82f6", fg="white", activebackground="#2563eb")
        self.gen_btn.pack(side="left")
        self.play_btn = tk.Button(btns, text="▶ 播放", command=self.on_play, width=10,
                                  font=("Microsoft YaHei", 10), state="disabled")
        self.play_btn.pack(side="left", padx=8)
        tk.Button(btns, text="打开输出目录", command=self.on_open_dir, width=12,
                  font=("Microsoft YaHei", 10)).pack(side="left")

        self.status = tk.Label(self, text="就绪", anchor="w", fg="#555",
                               font=("Microsoft YaHei", 10))
        self.status.pack(fill="x", padx=10, pady=(10, 2))
        self.out_var = tk.StringVar(value="输出：-")
        tk.Label(self, textvariable=self.out_var, anchor="w", fg="#777",
                 font=("Microsoft YaHei", 9), wraplength=740, justify="left").pack(fill="x", padx=10)

        self.log = tk.Text(self, height=6, font=("Consolas", 9), state="disabled", bg="#f5f5f5")
        self.log.pack(fill="both", expand=True, padx=10, pady=(6, 8))

        voices = load_voices()
        self.voices = voices
        self.voice_cb["values"] = [v[1] for v in voices]
        if voices:
            self.voice_cb.current(0)

    # ---------- actions ----------
    def set_status(self, text, fg="#555"):
        self.status.config(text=text, fg=fg)

    def append_log(self, s):
        self.log.config(state="normal")
        self.log.insert("end", s + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def cur_voice_key(self):
        idx = self.voice_cb.current()
        if idx < 0:
            return None
        return self.voices[idx][0]

    def cur_tone(self):
        idx = self.tone_cb.current()
        if idx < 0:
            return ""
        return TONES[idx][0]

    def on_generate(self):
        if self.busy:
            return
        key = self.cur_voice_key()
        if not key:
            messagebox.showwarning("提示", "请先选择声线")
            return
        text = self.text.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("提示", "请输入要生成的内容")
            return
        self.busy = True
        self.gen_btn.config(state="disabled", text="生成中…")
        self.set_status("生成中，请稍候（首次加载约 20-40 秒）…", "#b45309")
        self.append_log(f"--- {time.strftime('%H:%M:%S')} 声线={key} 语气={self.tone_cb.get()} ---")
        threading.Thread(target=self._worker, args=(key, text, self.cur_tone()), daemon=True).start()

    def _worker(self, key, text, tone):
        t0 = time.time()
        cmd = [str(FISH_PY), str(CLI), "--voice", key, "--text", text]
        if tone:
            cmd += ["--tone", tone]
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            r = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True, encoding="utf-8",
                               errors="replace", capture_output=True, timeout=900)
        except Exception as e:
            self.after(0, lambda: self._done(False, f"启动失败: {e}", None))
            return
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        for l in lines[-12:]:
            self.after(0, lambda l=l: self.append_log(l))
        if r.returncode != 0 or not r.stdout:
            err = (r.stderr or "").strip()
            msg = f"生成失败（退出码 {r.returncode}）"
            if err:
                msg += "：" + err.splitlines()[-1]
            self.after(0, lambda: self._done(False, msg, None))
            return
        # 从 CLI 日志取输出路径
        out = None
        for l in lines:
            if l.startswith("[ok] 完成:"):
                out = l.split("完成:", 1)[1].strip()
        self.after(0, lambda: self._done(True, f"完成，用时 {time.time()-t0:.0f}s", out))

    def _done(self, ok, msg, out):
        self.busy = False
        self.gen_btn.config(state="normal", text="生成语音")
        if ok and out and Path(out).is_file():
            self.last_wav = out
            self.play_btn.config(state="normal")
            self.out_var.set(f"输出：{out}")
            self.set_status("✔ " + msg, "#15803d")
            self.play(out)
        else:
            self.set_status("✘ " + msg, "#b91c1c")
            self.out_var.set("输出：-")

    def play(self, path):
        if winsound is None:
            return
        try:
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
        except Exception as e:
            self.append_log(f"[warn] 播放失败: {e}")

    def on_play(self):
        if self.last_wav:
            self.play(self.last_wav)

    def on_open_dir(self):
        key = self.cur_voice_key()
        d = OUT_ROOT / key if key else OUT_ROOT
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(d))
        except Exception as e:
            messagebox.showerror("打不开目录", str(e))


def main():
    app = App()
    if SELFTEST:
        app.after(1500, app.destroy)
    app.mainloop()
    if SELFTEST:
        print("GUI selftest ok")


if __name__ == "__main__":
    main()
