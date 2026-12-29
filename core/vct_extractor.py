"""
VCT 1080p 隐世修所职业录像双通道学习工具 (M1)

通道 1 (视觉轨迹提取):
  对 1080p VCT 录像高频裁剪左上角小地图（默认 2 FPS），提取攻防双方动态实体归一化坐标 [0,1]^2，
  输出轨迹 JSON 供 math_engine.py 标定隐世修所职业数学基准。
  支持 --calibrate 用鼠标交互式框选小地图 ROI 并保存回 config/haven_1080p.json。

通道 2 (职业剧本提炼):
  直接调用 Gemini 多模态视频理解能力，从 VCT 隐世修所录像片段中提炼
  “对手习惯 -> 心理博弈逻辑 -> 50~90字简短语音口令”并追加到 knowledge/haven_playbook.json。

用法示例:
  1) 校准 1080p 小地图 ROI:
     python core/vct_extractor.py --video path/to/vct_haven_1080p.mp4 --calibrate
  2) 高频提取小地图轨迹:
     python core/vct_extractor.py --video path/to/vct_haven_1080p.mp4 --extract-tracks --fps 2
  3) 多模态提炼职业战术剧本 (需 GEMINI_API_KEY):
     python core/vct_extractor.py --video path/to/vct_haven_clip.mp4 --extract-playbook
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "haven_1080p.json"
PLAYBOOK_PATH = BASE_DIR / "knowledge" / "haven_playbook.json"


def calibrate_roi(video_path: Path, roi_key: str = "vct_observer_minimap") -> None:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    # 跳到第 60 秒（避开开场动画）
    cap.set(cv2.CAP_PROP_POS_MSEC, 60_000)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("视频读取帧失败")

    print("请在弹出窗口用鼠标框选【隐世修所小地图完整区域】，按 Enter/Space 确认，按 c 取消。")
    x, y, w, h = cv2.selectROI("Calibrate Haven Minimap ROI", frame, showCrosshair=True)
    cv2.destroyAllWindows()

    if w <= 10 or h <= 10:
        print("已取消校准。")
        return

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["rois_1080p"][roi_key].update({"x": int(x), "y": int(y), "w": int(w), "h": int(h)})
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已更新 {roi_key} -> x={x}, y={y}, w={w}, h={h} 到 {CONFIG_PATH}")


def extract_minimap_tracks(
    video_path: Path,
    out_json: Path,
    sample_fps: float = 2.0,
    roi_key: str = "vct_observer_minimap",
    start_seconds: float = 0.0,
    max_seconds: Optional[float] = None,
) -> None:
    """
    高频提取 VCT 观战录像小地图上的红/青两队动态圆点归一化坐标 [0,1]^2。
    注：VCT 观战界面通常为 攻方红/防方青(绿) 图标环；本函数输出匿名坐标轨迹骨架，
    后续可接轻量英雄头像模板匹配器绑定具体英雄名。
    """
    import cv2
    import numpy as np

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    roi = cfg["rois_1080p"][roi_key]
    rx, ry, rw, rh = roi["x"], roi["y"], roi["w"], roi["h"]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(video_fps / sample_fps)))
    if start_seconds > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000.0)
    frame_idx = int(round(start_seconds * video_fps))

    frames_out: List[Dict[str, object]] = []

    # HSV 阈值：攻方红圈与防方青绿圈（基于 1080p VCT 2026上海冠军赛实景校准）
    red_lo1, red_hi1 = np.array([0, 75, 55]), np.array([8, 255, 255])
    red_lo2, red_hi2 = np.array([162, 75, 55]), np.array([180, 255, 255])
    teal_lo, teal_hi = np.array([72, 62, 85]), np.array([92, 255, 255])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect_blobs(mask: np.ndarray) -> List[Tuple[float, float]]:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            aspect = bw / max(1.0, float(bh))
            # 过滤蝰蛇长条毒幕与超大烟雾，同时排除底边外侧透出的 3D 绿影
            if 10 <= bw <= 42 and 10 <= bh <= 42 and 0.50 <= aspect <= 1.9 and area >= 48:
                cx = (x + bw / 2.0) / float(rw)
                cy = (y + bh / 2.0) / float(rh)
                if cy > 0.94:
                    continue
                candidates.append((area, round(cx, 3), round(cy, 3)))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [(cx, cy) for _, cx, cy in candidates[:5]]

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            t_sec = frame_idx / video_fps
            if max_seconds is not None and t_sec > max_seconds:
                break
            crop = frame[ry : ry + rh, rx : rx + rw]
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

            red_mask = cv2.inRange(hsv, red_lo1, red_hi1) | cv2.inRange(hsv, red_lo2, red_hi2)
            teal_mask = cv2.inRange(hsv, teal_lo, teal_hi)

            frames_out.append({
                "t": round(t_sec, 2),
                "red_norm_pts": detect_blobs(red_mask),
                "teal_norm_pts": detect_blobs(teal_mask),
            })
        frame_idx += 1

    cap.release()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"video": video_path.name, "sample_fps": sample_fps, "frames": frames_out}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"轨迹提取完成：共采样 {len(frames_out)} 帧 -> {out_json}")


def extract_vct_playbook(video_path: Path, model_name: str = "gemini-4-neon") -> None:
    """
    通道 2：利用 Gemini 原生视频理解，从隐世修所 VCT 录像中自动提炼职业心理博弈剧本并追加到剧本库。
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("请先设置环境变量 GEMINI_API_KEY")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    print(f"正在上传职业录像片段到 Gemini Files API: {video_path.name} ...")
    video_file = client.files.upload(file=str(video_path))

    prompt = (
        "这是一段《无畏契约》隐世修所（Haven）的 VCT 职业赛录像。\n"
        "请你以顶级战术教练视角，提炼其中最具价值的 3~5 个【心理博弈、假打骗技能、反清抓前压、或夹B/转点】战术案例。\n"
        "严格返回 JSON 数组，每个元素包含以下键：\n"
        "id, map(固定'隐世修所'), side('进攻'或'防守'), trigger_pattern(对手的习惯或破绽), "
        "psychology(背后的心理博弈逻辑), tactic_idea(核心应对思路), "
        "example_call(一句50~90字、按英雄名点名分工、带条件分支的简短五排语音指令)。\n"
        "仅输出合法 JSON，不要 Markdown 代码块。"
    )

    resp = client.models.generate_content(
        model=model_name,
        contents=[video_file, prompt],
        config=types.GenerateContentConfig(temperature=0.3),
    )
    raw = (resp.text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`").replace("json\n", "", 1).strip()

    new_cases = json.loads(raw)
    existing = json.loads(PLAYBOOK_PATH.read_text(encoding="utf-8"))
    existing.extend(new_cases)
    PLAYBOOK_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"成功提炼并追加 {len(new_cases)} 条隐世修所职业剧本到 {PLAYBOOK_PATH}！")


def main() -> None:
    parser = argparse.ArgumentParser(description="VCT 1080p 隐世修所录像双通道提取器")
    parser.add_argument("--video", type=Path, required=True, help="1080p VCT 录像路径 (.mp4)")
    parser.add_argument("--calibrate", action="store_true", help="交互式框选校准小地图 ROI")
    parser.add_argument("--extract-tracks", action="store_true", help="高频采样提取小地图轨迹 JSON")
    parser.add_argument("--extract-playbook", action="store_true", help="用 Gemini 提炼职业战术剧本")
    parser.add_argument("--fps", type=float, default=2.0, help="小地图采样帧率 (默认 2.0)")
    parser.add_argument("--start-seconds", type=float, default=0.0, help="从视频第几秒开始提取")
    parser.add_argument("--max-seconds", type=float, default=None, help="提取到第几秒停止（测试用）")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "data" / "vct_tracks.json", help="轨迹输出路径")
    args = parser.parse_args()

    if args.calibrate:
        calibrate_roi(args.video)
    if args.extract_tracks:
        extract_minimap_tracks(
            args.video,
            args.out,
            sample_fps=args.fps,
            start_seconds=args.start_seconds,
            max_seconds=args.max_seconds,
        )
    if args.extract_playbook:
        extract_vct_playbook(args.video)


if __name__ == "__main__":
    main()
