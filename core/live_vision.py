"""
1080p 实机小地图高频追踪器 + 准备阶段画面校验模块

核心设计：
1. 在玩家固定朝向（Fixed）+ 不居中（Keep Player Centered: Off）的 1080p 隐世修所小地图上，
   以 2 FPS 实时提取敌方（红圈）与我方（青/蓝绿圈）连续归一化坐标 [0,1]^2。
2. 轻量多目标最近邻跟踪器（MinimapTrackAssociator）：
   无需先采集全英雄头像数据集也能立刻把连续坐标绑定成稳定实体轨道（敌方1~5号位 / 或用户提供的敌方阵容顺序），
   完美输入 SpatiotemporalMathEngine 计算个体行为熵、前压指数、双人绑定与回防触发速度！
3. 准备阶段横幅轻量校验：辅助判断按下 Tab 时是否处于购买阶段，防止回合中查战绩误触发。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.math_engine import AgentObs


@dataclass
class TrackSlot:
    slot_name: str
    last_x: float
    last_y: float
    last_t: float


class LiveMinimapDetector:
    """基于实测 1080p HSV 阈值的轻量小地图实体提取器（单帧耗时 ~1~2 ms）。"""

    def __init__(self) -> None:
        self.red_lo1 = np.array([0, 75, 55], dtype=np.uint8)
        self.red_hi1 = np.array([8, 255, 255], dtype=np.uint8)
        self.red_lo2 = np.array([162, 75, 55], dtype=np.uint8)
        self.red_hi2 = np.array([180, 255, 255], dtype=np.uint8)
        self.teal_lo = np.array([72, 62, 85], dtype=np.uint8)
        self.teal_hi = np.array([105, 255, 255], dtype=np.uint8)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _detect_blobs(self, mask: np.ndarray, rw: int, rh: int) -> List[Tuple[float, float]]:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            aspect = bw / max(1.0, float(bh))
            if 10 <= bw <= 44 and 10 <= bh <= 44 and 0.50 <= aspect <= 1.9 and area >= 45:
                cx = (x + bw / 2.0) / float(rw)
                cy = (y + bh / 2.0) / float(rh)
                if cy > 0.95:
                    continue
                candidates.append((area, float(cx), float(cy)))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [(cx, cy) for _, cx, cy in candidates[:5]]

    def extract_frame(self, minimap_bgr: np.ndarray) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        """返回 (enemy_red_norm_pts, ally_teal_norm_pts)。"""
        rh, rw = minimap_bgr.shape[:2]
        hsv = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2HSV)
        red_mask = cv2.inRange(hsv, self.red_lo1, self.red_hi1) | cv2.inRange(hsv, self.red_lo2, self.red_hi2)
        teal_mask = cv2.inRange(hsv, self.teal_lo, self.teal_hi)
        return self._detect_blobs(red_mask, rw, rh), self._detect_blobs(teal_mask, rw, rh)


class MinimapTrackAssociator:
    """
    轻量最近邻多目标轨迹关联器：
    将无标签的连续帧红/青圆点关联为稳定的 5 个实体轨道，直接产出 AgentObs。
    """

    def __init__(
        self,
        ally_names: List[str],
        enemy_names: List[str],
        max_match_dist: float = 0.16,
    ):
        self.ally_names = ally_names[:5] + [f"我方{i+1}" for i in range(len(ally_names), 5)]
        self.enemy_names = enemy_names[:5] + [f"敌方{i+1}" for i in range(len(enemy_names), 5)]
        self.max_match_dist = max_match_dist
        self.reset_round()

    def reset_round(self) -> None:
        self._ally_tracks: List[TrackSlot] = []
        self._enemy_tracks: List[TrackSlot] = []

    def _associate(
        self,
        pts: List[Tuple[float, float]],
        tracks: List[TrackSlot],
        name_pool: List[str],
        team: str,
        t: float,
    ) -> List[AgentObs]:
        used_tracks = set()
        results: List[AgentObs] = []

        for px, py in pts:
            best_idx = -1
            best_d = self.max_match_dist
            for idx, tr in enumerate(tracks):
                if idx in used_tracks:
                    continue
                d = math.hypot(px - tr.last_x, py - tr.last_y)
                if d < best_d:
                    best_d = d
                    best_idx = idx

            if best_idx >= 0:
                tr = tracks[best_idx]
                tr.last_x, tr.last_y, tr.last_t = px, py, t
                used_tracks.add(best_idx)
                name = tr.slot_name
            elif len(tracks) < 5:
                name = name_pool[len(tracks)]
                tracks.append(TrackSlot(slot_name=name, last_x=px, last_y=py, last_t=t))
                used_tracks.add(len(tracks) - 1)
            else:
                # 全部 5 槽已建满，回退匹配距离最近的空闲槽
                fallback_idx = min(
                    (i for i in range(len(tracks)) if i not in used_tracks),
                    key=lambda i: math.hypot(px - tracks[i].last_x, py - tracks[i].last_y),
                    default=0,
                )
                tr = tracks[fallback_idx]
                tr.last_x, tr.last_y, tr.last_t = px, py, t
                used_tracks.add(fallback_idx)
                name = tr.slot_name

            results.append(AgentObs(t=t, agent=name, team=team, x=px, y=py, alive=True))
        return results

    def update(
        self,
        t: float,
        enemy_pts: List[Tuple[float, float]],
        ally_pts: List[Tuple[float, float]],
    ) -> List[AgentObs]:
        obs = []
        obs.extend(self._associate(enemy_pts, self._enemy_tracks, self.enemy_names, "enemy", t))
        obs.extend(self._associate(ally_pts, self._ally_tracks, self.ally_names, "ally", t))
        return obs


def is_likely_buy_phase(banner_bgr: np.ndarray) -> bool:
    """
    轻量级购买阶段横幅检测：
    无畏契约准备阶段屏幕中上方通常呈现高亮度青白/绿色‘购买阶段’提示或柔和底条。
    作为防误触软校验（若检测灵敏度受分辨率/画质影响，可用 --no-banner-check 关闭校验，纯靠冷却锁防误触）。
    """
    hsv = cv2.cvtColor(banner_bgr, cv2.COLOR_BGR2HSV)
    # 检测高亮度白/青文字像素占比（购买阶段顶部提示字样集中）
    bright_mask = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 90, 255]))
    teal_mask = cv2.inRange(hsv, np.array([70, 80, 140]), np.array([105, 255, 255]))
    ratio = float((bright_mask > 0).sum() + (teal_mask > 0).sum()) / float(banner_bgr.shape[0] * banner_bgr.shape[1])
    return 0.015 <= ratio <= 0.45
