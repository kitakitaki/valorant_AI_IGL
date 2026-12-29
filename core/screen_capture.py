"""
1080p 纯外部只读屏幕采集模块 (MSS)

安全红线：
- 仅调用操作系统标准屏幕捕获接口（与常规录屏/OBS 同级别只读机制）
- 绝不读取游戏进程内存、绝不注入 DLL、绝不模拟键盘或鼠标输入
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import mss
import numpy as np


class ExternalScreenCapturer:
    """线程安全的 1080p 只读区域截屏器。"""

    def __init__(self, config_path: Path, monitor_index: int = 1):
        self.config_path = config_path
        self.cfg = json.loads(config_path.read_text(encoding="utf-8"))
        self.rois: Dict[str, Dict[str, int]] = self.cfg["rois_1080p"]
        self.monitor_index = monitor_index

    def _grab_region(self, left: int, top: int, width: int, height: int) -> np.ndarray:
        with mss.mss() as sct:
            mon = sct.monitors[self.monitor_index]
            region = {
                "left": mon["left"] + left,
                "top": mon["top"] + top,
                "width": width,
                "height": height,
            }
            raw = sct.grab(region)
            # BGRA -> BGR
            return np.asarray(raw, dtype=np.uint8)[:, :, :3].copy()

    def grab_full_screen(self) -> np.ndarray:
        with mss.mss() as sct:
            mon = sct.monitors[self.monitor_index]
            raw = sct.grab(mon)
            return np.asarray(raw, dtype=np.uint8)[:, :, :3].copy()

    def grab_roi(self, roi_key: str) -> np.ndarray:
        r = self.rois[roi_key]
        return self._grab_region(r["x"], r["y"], r["w"], r["h"])

    def grab_minimap(self) -> np.ndarray:
        return self.grab_roi("player_minimap")

    def grab_tab_scoreboard(self) -> np.ndarray:
        return self.grab_roi("tab_scoreboard")

    def grab_buy_banner(self) -> np.ndarray:
        return self.grab_roi("buy_phase_banner")

    @staticmethod
    def save_png_unicode(img: np.ndarray, path: Path) -> None:
        """Windows Unicode 路径安全保存（避免 cv2.imwrite 中文路径静默失败）。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(".png", img)
        if ok:
            path.write_bytes(buf.tobytes())
