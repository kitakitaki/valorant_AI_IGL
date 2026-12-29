"""
实机 1080p 隐世修所小地图区域 10 秒快速校准工具

用法：
  1. 先切进《无畏契约》隐世修所自定义房间（确保游戏设置：小地图固定朝向 Fixed + 不居中 Keep Player Centered: Off）。
  2. 运行本脚本：
     python tools/calibrate_live_1080p.py
  3. 5 秒倒计时内切回游戏画面；倒计时结束自动截取一帧 1080p 画面并弹窗。
  4. 用鼠标框选【隐世修所小地图完整区域】，按 Enter/Space 确认，自动写回 config/haven_1080p.json。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.screen_capture import ExternalScreenCapturer

CONFIG_PATH = BASE_DIR / "config" / "haven_1080p.json"


def main() -> None:
    capturer = ExternalScreenCapturer(CONFIG_PATH)
    print("请在 5 秒内切回《无畏契约》1080p 隐世修所实机画面...")
    for sec in range(5, 0, -1):
        print(f"  倒计时 {sec} 秒...")
        time.sleep(1.0)

    frame = capturer.grab_full_screen()
    snap_path = BASE_DIR / "data" / "debug_frames" / "live_1080p_calibrate.png"
    capturer.save_png_unicode(frame, snap_path)
    print(f"已截取实机画面 ({frame.shape[1]}x{frame.shape[0]}) -> {snap_path}")
    print("请在弹出窗口用鼠标框选【隐世修所小地图完整区域】，按 Enter/Space 确认，按 c 取消。")

    # 缩小 0.85 倍方便 1080p 屏幕完整显示选框，再换算回原始坐标
    scale = 0.85
    disp = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
    x, y, w, h = cv2.selectROI("Calibrate Live 1080p Haven Minimap", disp, showCrosshair=True)
    cv2.destroyAllWindows()

    if w <= 10 or h <= 10:
        print("已取消校准。")
        return

    rx, ry, rw, rh = int(x / scale), int(y / scale), int(w / scale), int(h / scale)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["rois_1080p"]["player_minimap"].update({"x": rx, "y": ry, "w": rw, "h": rh})
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"校准完成！已更新 player_minimap -> x={rx}, y={ry}, w={rw}, h={rh}")


if __name__ == "__main__":
    main()
