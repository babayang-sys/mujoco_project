# -*- coding: utf-8 -*-
"""把行为克隆的输出包一层抓取安全层。

网络是"逐帧模仿专家"，它只学到"此时该闭合"，但没有学到专家的容错：
一旦闭合后没夹住，网络会继续按"抓取下降段"的映射往下压，把物品推走，
然后越追越远。这一层用状态机把闭合后的行为约束成
「先抬 → 没夹住就张开重来」，把网络从死循环里拉出来。

只改动作的 z 分量与夹爪维度，不动 x/y 与姿态，也不改网络权重。
"""

from __future__ import annotations

import numpy as np


class GraspShield:
    """单臂抓取安全层。

    参数
    ----
    lift_z : 闭合后强制的最小抬升量（归一化动作，1.0 = 5 cm/步）
    retry_after : 闭合后多少步仍未夹住就张开重试
    """

    def __init__(self, lift_z: float = 0.25, retry_after: int = 12,
                 dz_tol: float = 0.025):
        self.lift_z = float(lift_z)
        self.retry_after = int(retry_after)
        self.dz_tol = float(dz_tol)
        self.closed_steps = 0
        self.retries = 0

    def reset(self) -> None:
        self.closed_steps = 0
        self.retries = 0

    def __call__(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        act = np.array(action, dtype=float, copy=True)
        holding = float(state[20]) > 0.5

        if holding:
            # 真夹住了：运输途中不许松手，松了就掉在半路
            self.closed_steps = 0
            act[6] = 1.0
            return act

        # state[11] = 物品 z − 末端 z，为负说明末端还在物品中心上方
        dz = float(state[11])
        if self.closed_steps == 0:
            if act[6] > 0.5:
                if dz < -self.dz_tol:
                    # 位置还没到就闭合，指端只夹到物品上沿，抬起来必滑
                    act[6] = -1.0
                else:
                    self.closed_steps = 1
            return act

        # 已闭合但还没夹起来：只许往上，不许继续下压
        self.closed_steps += 1
        act[2] = max(act[2], self.lift_z)
        if self.closed_steps > self.retry_after:
            act[6] = -1.0
            self.closed_steps = 0
            self.retries += 1
        return act
