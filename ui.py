# -*- coding: utf-8 -*-
"""三臂分拣线图形界面。

功能:
    - 左上三格: cam0 / cam1 / cam2 三台工位相机实时画面
    - 每台机械臂一组按钮: 单独执行一次抓取-放置
    - 总控: 三臂全自动 / 暂停传送带 / 重置场景
    - 底部状态栏: 三样物品的归位状态、漏抓计数

用法:
    python ui.py              打开窗口
    python ui.py --headless   不开窗口, 让三臂各跑一次任务并保存相机图 (用于验收)
"""
from __future__ import annotations

import argparse
import os
import threading
import time

import numpy as np

from simulation.tri_line_factory import TriLinePickPlace
from controllers.arm_tasks import CanArm, CerealArm, MilkArm

CAMERAS = ("cam0", "cam1", "cam2")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def build_env(belt_speed=0.03, camera_size=200):
    return TriLinePickPlace(
        belt_speed=belt_speed,
        control_freq=20,
        use_camera_obs=True,
        camera_names=list(CAMERAS) + ["top"],
        camera_heights=camera_size,
        camera_widths=camera_size,
        ignore_done=True,
    )


class TriLineApp:
    """Tkinter 界面 + 后台任务线程。"""

    TICK_MS = 140

    def __init__(self, env, arms, camera_size=200):
        import tkinter as tk
        from PIL import Image, ImageTk

        self.tk = tk
        self.Image = Image
        self.ImageTk = ImageTk
        self.env = env
        self.arms = arms
        self.camera_size = camera_size
        self.lock = threading.Lock()
        self.running = True
        self.paused = False
        self.busy = False
        self._photos = {}

        root = tk.Tk()
        root.title("三臂分拣线 - 传送带 / 三臂 / 三盒")
        root.geometry(f"{int(3.6 * camera_size + 240)}x{int(camera_size + 340)}")
        self.root = root

        canvas = tk.Frame(root)
        canvas.pack(padx=8, pady=8)

        # 三路相机 (先用占位图占位, 保证窗口尺寸稳定)
        blank = Image.new("RGB", (camera_size, camera_size), (32, 32, 32))
        self.video_labels = {}
        for i, cam in enumerate(CAMERAS):
            frame = tk.LabelFrame(canvas, text=f"{self.arms[i].name}  ·  {cam}")
            frame.grid(row=0, column=i, padx=6, pady=6)
            photo = ImageTk.PhotoImage(blank)
            self._photos[cam] = photo
            label = tk.Label(frame, image=photo, bd=0, bg="#202020")
            label.pack()
            self.video_labels[cam] = label

        # 控制面板
        panel = tk.LabelFrame(root, text="控制")
        panel.pack(fill="x", padx=8, pady=4)
        for i, arm in enumerate(self.arms):
            tk.Button(panel, text=f"{arm.name}: 抓取并放置",
                      command=lambda a=arm: self.run_arm(a)).grid(
                row=0, column=i, padx=6, pady=4, sticky="we")
        tk.Button(panel, text="三臂全自动", command=self.run_all).grid(
            row=1, column=0, padx=6, pady=4, sticky="we")
        tk.Button(panel, text="暂停/继续传送带", command=self.toggle_pause).grid(
            row=1, column=1, padx=6, pady=4, sticky="we")
        tk.Button(panel, text="重置场景", command=self.reset).grid(
            row=1, column=2, padx=6, pady=4, sticky="we")

        self.status = tk.StringVar(value="就绪")
        tk.Label(root, textvariable=self.status, anchor="w").pack(fill="x", padx=10, pady=(0, 8))

        root.protocol("WM_DELETE_WINDOW", self.close)
        self._step_belt()
        self._refresh_images()
        root.after(self.TICK_MS, self.tick)

    # -------------------------------------------------------------- 主循环
    def tick(self):
        if not self.running:
            return
        if not self.paused and not self.busy:
            self._step_belt()
            self._refresh_images()
        self._update_status()
        self.root.after(self.TICK_MS, self.tick)

    def _step_belt(self):
        with self.lock:
            self.obs, _, _, self.info = self.env.step(np.zeros(self.env.action_dim))

    def _refresh_images(self):
        with self.lock:
            obs = self.env._get_observations(force_update=True)
        for cam in CAMERAS:
            img = obs.get(f"{cam}_image")
            if img is None:
                continue
            im = self.Image.fromarray(np.asarray(img)[::-1])
            photo = self.ImageTk.PhotoImage(im)
            self._photos[cam] = photo
            self.video_labels[cam].configure(image=photo)

    def _update_status(self):
        placed = self.env.placed
        text = ("物品归位: " + "  ".join(
            f"{name}={'✓' if p else '·'}" for name, p in zip(("cereal", "milk", "can"), placed))
            + f"   漏抓 {self.env.miss_count}   已补料 {self.env.fed_count}")
        if self.busy:
            text += "   [机械臂执行中]"
        self.status.set(text)

    # -------------------------------------------------------------- 动作
    def _run_async(self, fn, label):
        if self.busy:
            self.status.set("机械臂正在执行, 请稍候")
            return
        self.busy = True
        self.status.set(f"{label} ...")

        def worker():
            try:
                with self.lock:
                    result = fn()
                self.status.set(f"{label} 完成: {result}")
            except Exception as exc:          # noqa: BLE001 - 界面上要显示原因
                self.status.set(f"{label} 失败: {exc}")
            finally:
                self.busy = False

        threading.Thread(target=worker, daemon=True).start()

    def run_arm(self, arm):
        self._run_async(arm.run_task, arm.name)

    def run_all(self):
        def all_tasks():
            out = [arm.run_task() for arm in self.arms]
            return ", ".join(f"{r['arm']}={'ok' if r['ok'] else 'fail'}" for r in out)

        self._run_async(all_tasks, "三臂全自动")

    def toggle_pause(self):
        self.paused = not self.paused

    def reset(self):
        if self.busy:
            return

        def do_reset():
            with self.lock:
                self.env.reset()
                for arm in self.arms:
                    arm._refresh()
            return "已重置"

        self._run_async(do_reset, "重置")

    def close(self):
        self.running = False
        try:
            with self.lock:
                self.env.close()
        finally:
            self.root.destroy()


def headless(arms, episodes=1):
    """无窗口验收: 三臂各跑一次任务, 保存相机图。"""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    import imageio.v2 as imageio

    for ep in range(episodes):
        for arm in arms:
            result = arm.run_task()
            print(f"[ep{ep}] {arm.name:>12} -> {result}")
        for cam in CAMERAS:
            img = arms[0].camera_frame(cam)
            imageio.imwrite(os.path.join(RESULTS_DIR, f"ui_{cam}.png"), img)
    placed = [bool(p) for p in arms[0].env.placed]
    print(f"归位状态: cereal={placed[0]} milk={placed[1]} can={placed[2]}")


def main():
    parser = argparse.ArgumentParser(description="三臂分拣线界面")
    parser.add_argument("--headless", action="store_true", help="无窗口跑一次验收")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--camera-size", type=int, default=200)
    parser.add_argument("--auto", action="store_true", help="启动后自动执行一次三臂任务")
    args = parser.parse_args()

    env = build_env(camera_size=args.camera_size)
    env.reset()
    arms = [CerealArm(env, 0), MilkArm(env, 1), CanArm(env, 2)]

    if args.headless:
        start = time.time()
        headless(arms, args.episodes)
        print(f"耗时 {time.time() - start:.1f}s")
        env.close()
        return

    app = TriLineApp(env, arms, camera_size=args.camera_size)
    if args.auto:
        app.root.after(2500, app.run_all)
    app.root.mainloop()


if __name__ == "__main__":
    main()
