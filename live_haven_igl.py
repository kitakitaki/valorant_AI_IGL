"""
《无畏契约》隐世修所 (Haven) 1080p 五排实机 AI 战术指挥主程序 (M2)

特性：
- 默认引擎：DeepSeek V4.1 Flash (`deepseek-flash` -> DeepSeek-V4.1-Flash-1214，关闭长思考，总延迟 ~2.1s)
- 纯外部只读 1080p 截屏 (MSS) + 后台 2 FPS 高频小地图时空追踪 + 两步总思路因果推理 + 反云玩家质检
- 双路同步语音播报：主通道直通 VB-Cable 进《无畏契约》游戏房间麦（自由麦，零模拟按键），副通道同步进自己耳机监听

快捷键一览（全局只读监听，绝不向游戏注入任何输入）：
  Tab   : 准备阶段按下，触发本回合 AI 战术分析并播进游戏房间麦（单回合仅触发一次，防反复按 Tab 刷屏）
  F5    : 记【上一回合我方胜】并开启下一回合（同时解锁 Tab）
  F4    : 记【上一回合我方负】并开启下一回合（同时解锁 Tab）
  F6    : 切换本回合我方经济状态（长枪 <-> 没钱ECO短枪 <-> 半起/奖励局 <-> 长枪打对手ECO）
  F7    : 上下半场换边（进攻 <-> 防守）
  F8    : 手动强制立刻播报一次战术（忽略冷却锁与购买阶段检测，最稳保底键）
  F9    : 一键秒掐断当前正在播报的 AI 语音（不抢队友说话）
  F12   : 安全退出并保存本局全部轨迹与指挥日志

启动示例：
  python live_haven_igl.py --side 进攻 --ally "霓虹,铁臂,幽影,猎枭,零" --enemy "捷风,铁臂,幽影,猎枭,奇乐"
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from pynput import keyboard

from core.live_vision import (
    LiveMinimapDetector,
    MinimapTrackAssociator,
    is_likely_buy_phase,
)
from core.math_engine import (
    AgentObs,
    CalloutTranslator,
    RoundMeta,
    RoundTrajectory,
    SpatiotemporalMathEngine,
)
from core.screen_capture import ExternalScreenCapturer
from core.tactical_brain import CurrentRoundState, TacticalBrain
from core.tts_speaker import DualChannelSpeaker, find_virtual_cable_device, list_audio_devices

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "haven_1080p.json"
AGENTS_PATH = BASE_DIR / "knowledge" / "agents.json"
PLAYBOOK_PATH = BASE_DIR / "knowledge" / "haven_playbook.json"

ECON_PRESETS = [
    ("全员长枪满甲满技能", "敌方全员长枪局"),
    ("全员没钱ECO短枪半甲（正义/短喷/冲锋枪）", "敌方全员满配长枪"),
    ("我方半起/奖励局（冲锋枪+半甲）", "敌方全员长枪局"),
    ("我方全员满配长枪", "敌方没钱ECO/强起短枪"),
]


class TextOverlay:
    """可选轻量无焦点置顶文字浮窗（纯标准 tkinter，仅在无边框窗口化单屏时展示指令，绝不注入游戏）。"""

    def __init__(self, duration_sec: float = 15.0):
        self.duration_sec = duration_sec
        self._queue: List[tuple] = []
        self._lock = threading.Lock()
        self._hide_flag = False
        self._stop_flag = False
        self._thread = threading.Thread(target=self._ui_loop, daemon=True)
        self._thread.start()

    def show(self, header: str, thesis: str, call_text: str) -> None:
        with self._lock:
            self._queue.append((header, thesis, call_text))
            self._hide_flag = False

    def hide(self) -> None:
        with self._lock:
            self._hide_flag = True

    def close(self) -> None:
        self._stop_flag = True

    def _ui_loop(self) -> None:
        try:
            import tkinter as tk
        except Exception:
            return
        root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.88)
        root.configure(bg="#111827")
        root.geometry("680x135+620+26")

        lbl_head = tk.Label(root, text="", fg="#38BDF8", bg="#111827", font=("Microsoft YaHei UI", 10, "bold"), anchor="w", justify="left")
        lbl_head.pack(fill="x", padx=14, pady=(8, 2))
        lbl_thesis = tk.Label(root, text="", fg="#FBBF24", bg="#111827", font=("Microsoft YaHei UI", 10), anchor="w", justify="left", wraplength=650)
        lbl_thesis.pack(fill="x", padx=14, pady=(0, 4))
        lbl_call = tk.Label(root, text="", fg="#F9FAFB", bg="#111827", font=("Microsoft YaHei UI", 12, "bold"), anchor="w", justify="left", wraplength=650)
        lbl_call.pack(fill="x", padx=14, pady=(0, 10))
        root.withdraw()

        hide_at = 0.0

        def poll():
            nonlocal hide_at
            if self._stop_flag:
                root.destroy()
                return
            with self._lock:
                if self._hide_flag:
                    root.withdraw()
                    self._hide_flag = False
                if self._queue:
                    h, t, c = self._queue.pop(-1)
                    self._queue.clear()
                    lbl_head.config(text=h)
                    lbl_thesis.config(text=f"总思路：{t}")
                    lbl_call.config(text=c)
                    root.deiconify()
                    hide_at = time.perf_counter() + self.duration_sec
            if hide_at > 0 and time.perf_counter() >= hide_at:
                root.withdraw()
                hide_at = 0.0
            root.after(120, poll)

        root.after(120, poll)
        root.mainloop()


class LiveHavenIGL:
    def __init__(
        self,
        ally_side: str,
        ally_agents: List[str],
        enemy_agents: List[str],
        model_name: str = "deepseek-flash",
        enable_voice: bool = False,
        enable_overlay: bool = False,
        mic_device: Optional[int] = None,
        monitor_device: Optional[int] = None,
        sample_fps: float = 2.0,
        use_banner_check: bool = False,
        dry_run: bool = False,
    ):
        self.ally_side = ally_side
        self.ally_agents = ally_agents
        self.enemy_agents = enemy_agents
        self.enable_voice = enable_voice
        self.sample_fps = sample_fps
        self.use_banner_check = use_banner_check
        self.dry_run = dry_run

        self.round_num = 1
        self.ally_score = 0
        self.enemy_score = 0
        self.econ_idx = 0
        self.tab_triggered_this_round = False

        self.history_rounds: List[RoundTrajectory] = []
        self.current_round_obs: List[AgentObs] = []
        self.round_start_ts = time.perf_counter()
        self.match_logs: List[Dict[str, object]] = []
        self.session_dir = BASE_DIR / "data" / "matches" / datetime.now().strftime("haven_%Y%m%d_%H%M%S")

        self._lock = threading.Lock()
        self._running = True
        self._busy = False

        self.capturer = ExternalScreenCapturer(CONFIG_PATH)
        self.detector = LiveMinimapDetector()
        self.associator = MinimapTrackAssociator(ally_agents, enemy_agents)
        self.translator = CalloutTranslator(CONFIG_PATH)
        self.math_engine = SpatiotemporalMathEngine(self.translator)
        self.brain = TacticalBrain(
            agents_path=AGENTS_PATH,
            playbook_path=PLAYBOOK_PATH,
            provider="deepseek",
            model_name=model_name,
            enable_thinking=False,
        )
        self.speaker = (
            DualChannelSpeaker(mic_device=mic_device, monitor_device=monitor_device, rate="+14%")
            if enable_voice
            else None
        )
        self.overlay = TextOverlay(duration_sec=16.0) if enable_overlay else None

    def _sampling_loop(self) -> None:
        """后台 2 FPS 纯外部只读小地图高频采样线程。"""
        interval = 1.0 / max(0.5, self.sample_fps)
        while self._running:
            t_loop = time.perf_counter()
            try:
                if not self.dry_run:
                    minimap = self.capturer.grab_minimap()
                    enemy_pts, ally_pts = self.detector.extract_frame(minimap)
                    with self._lock:
                        rel_t = time.perf_counter() - self.round_start_ts
                        obs = self.associator.update(rel_t, enemy_pts, ally_pts)
                        if obs:
                            self.current_round_obs.extend(obs)
            except Exception as exc:
                print(f"[采样线程警告] {exc}")
            sleep_s = interval - (time.perf_counter() - t_loop)
            if sleep_s > 0:
                time.sleep(sleep_s)

    def finish_round(self, ally_won: bool) -> None:
        with self._lock:
            ally_econ, enemy_econ = ECON_PRESETS[self.econ_idx]
            meta = RoundMeta(
                round_num=self.round_num,
                ally_side=self.ally_side,
                ally_won=ally_won,
                ally_econ_type=ally_econ,
                enemy_econ_type=enemy_econ,
            )
            self.history_rounds.append(
                RoundTrajectory(meta=meta, observations=list(self.current_round_obs))
            )
            if ally_won:
                self.ally_score += 1
            else:
                self.enemy_score += 1

            obs_cnt = len(self.current_round_obs)
            self.round_num += 1
            self.current_round_obs.clear()
            self.associator.reset_round()
            self.round_start_ts = time.perf_counter()
            self.tab_triggered_this_round = False
            # 回合结束后自动复位到默认长枪档（手枪局/ECO可按F6快切）
            self.econ_idx = 0

            # 半场 12 回合自动提醒换边
            if self.round_num == 13:
                self.ally_side = "防守" if self.ally_side == "进攻" else "进攻"
                print(f"\n[半场自动换边] 已切换至【{self.ally_side}方】！")

            tag = "我方胜" if ally_won else "我方负"
            print(
                f"\n[回合结算] R{self.round_num-1} ({tag}，采集轨迹 {obs_cnt} 点) -> "
                f"进入 R{self.round_num} | 比分 {self.ally_score}:{self.enemy_score} | 我方:{self.ally_side} | Tab 已解锁"
            )

    def cycle_economy(self) -> None:
        with self._lock:
            self.econ_idx = (self.econ_idx + 1) % len(ECON_PRESETS)
            ally_econ, enemy_econ = ECON_PRESETS[self.econ_idx]
            print(f"\n[经济状态切换] 我方: {ally_econ} | 敌方: {enemy_econ}")

    def toggle_side(self) -> None:
        with self._lock:
            self.ally_side = "防守" if self.ally_side == "进攻" else "进攻"
            print(f"\n[手动换边] 当前我方阵营: 【{self.ally_side}】")

    def trigger_tactical_call(self, manual_force: bool = False) -> None:
        with self._lock:
            if self._busy:
                return
            if (not manual_force) and self.tab_triggered_this_round:
                return
            self._busy = True

        threading.Thread(
            target=self._run_inference_and_speak,
            args=(manual_force,),
            daemon=True,
        ).start()

    def _run_inference_and_speak(self, manual_force: bool) -> None:
        try:
            t_total_0 = time.perf_counter()

            # 1. 若开启购买阶段横幅校验，防止回合中看战绩误触发
            if (not manual_force) and self.use_banner_check and (not self.dry_run):
                banner = self.capturer.grab_buy_banner()
                if not is_likely_buy_phase(banner):
                    print("[Tab 防误触] 未检测到购买阶段横幅，跳过播报（如需强制播报请按 F8）。")
                    return

            # 2. 保存一张 Tab 记分板快照供赛后复盘调试
            if not self.dry_run:
                time.sleep(0.08)  # 等待 Tab 面板完全弹出
                tab_img = self.capturer.grab_tab_scoreboard()
                self.capturer.save_png_unicode(
                    tab_img, self.session_dir / f"tab_r{self.round_num:02d}.png"
                )

            with self._lock:
                self.tab_triggered_this_round = True
                rounds_copy = list(self.history_rounds)
                r_num = self.round_num
                side = self.ally_side
                score = (self.ally_score, self.enemy_score)
                ally_econ, enemy_econ = ECON_PRESETS[self.econ_idx]

            # 3. 数学引擎分析前面所有回合
            t_math_0 = time.perf_counter()
            if rounds_copy:
                math_report = self.math_engine.analyze_match_history(
                    rounds=rounds_copy,
                    current_ally_side=side,
                    current_score=score,
                )
            else:
                math_report = {
                    "rounds_analyzed": 0,
                    "current_ally_side": side,
                    "current_score": f"{score[0]}:{score[1]}",
                    "note": "开局第1回合尚无历史数据，请结合隐世修所手枪局/开局职业思路与双方阵容给出高胜率开局部署。",
                }
            math_ms = (time.perf_counter() - t_math_0) * 1000.0

            current = CurrentRoundState(
                round_num=r_num,
                ally_side=side,
                ally_agents=self.ally_agents,
                enemy_agents=self.enemy_agents,
                ally_econ_summary="手枪局" if r_num in (1, 13) else ally_econ,
                enemy_econ_summary="手枪局" if r_num in (1, 13) else enemy_econ,
                ally_ults_ready=[],
                enemy_ults_ready=[],
            )

            # 4. DeepSeek V4.1 Flash 两步总思路因果决策 + 规则质检
            dec = self.brain.decide(current, math_report)

            # 5. 输出结果：默认纯文字（终端 + 可选悬浮条），开启 --voice 才播语音
            tts_sec = 0.0
            if self.speaker is not None:
                tts_sec = self.speaker.speak_async(dec.voice_call)
            total_sec = time.perf_counter() - t_total_0

            header = f"R{r_num} | 比分 {score[0]}:{score[1]} | 我方{side} | 耗时 {total_sec:.2f}s"
            if self.overlay is not None:
                self.overlay.show(header, dec.thesis, dec.voice_call)

            print("\n" + "=" * 66)
            print(f"[{header}] (数学 {math_ms:.1f}ms + LLM {dec.elapsed_sec:.2f}s" + (f" + TTS {tts_sec:.2f}s)" if self.speaker else ")"))
            print(f"【总思路】: {dec.thesis}")
            print(f"【文字指令】({len(dec.voice_call)}字):\n>>> {dec.voice_call}")
            print(f"【质检】: {'PASS' if dec.critic_passed else dec.critic_violations} | 模式: {dec.mode}")
            print("=" * 66)

            self.match_logs.append({
                "round": r_num,
                "score": f"{score[0]}:{score[1]}",
                "side": side,
                "total_latency_sec": round(total_sec, 2),
                "llm_sec": round(dec.elapsed_sec, 2),
                "tts_sec": round(tts_sec, 2),
                "thesis": dec.thesis,
                "voice_call": dec.voice_call,
                "critic_passed": dec.critic_passed,
            })
        except Exception as exc:
            print(f"[触发推理异常] {type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                self._busy = False

    def save_session(self) -> None:
        if not self.match_logs:
            return
        self.session_dir.mkdir(parents=True, exist_ok=True)
        out_file = self.session_dir / "match_summary.json"
        out_file.write_text(
            json.dumps(
                {
                    "map": "隐世修所(Haven)",
                    "ally_agents": self.ally_agents,
                    "enemy_agents": self.enemy_agents,
                    "final_score": f"{self.ally_score}:{self.enemy_score}",
                    "calls": self.match_logs,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n本局指挥记录已存档 -> {out_file}")

    def run(self) -> None:
        sampler = threading.Thread(target=self._sampling_loop, daemon=True)
        sampler.start()

        print("\n" + "#" * 66)
        print("  无畏契约 · 隐世修所 (Haven) 1080p 五排实机 AI 战术指挥已就绪")
        print("#" * 66)
        print(f"  模型引擎 : {self.brain.model_name} (DeepSeek-V4.1-Flash-1214 非思考极速档)")
        print(f"  我方阵营 : {self.ally_side} | 阵容: {', '.join(self.ally_agents)}")
        print(f"  敌方阵容 : {', '.join(self.enemy_agents)}")
        print(f"  输出模式 : {'语音播报 + 文字' if self.enable_voice else '纯文字极速模式（不播语音，约 1.4s 出字）'}")
        print(f"  置顶浮窗 : {'开启（顶部半透明显示 16 秒，按 F9 隐藏）' if self.overlay else '关闭（在当前终端查看文字）'}")
        print(f"  防误触横幅校验: {'开启' if self.use_banner_check else '关闭（使用单回合冷却锁，按 F5/F4 换回合解锁）'}")
        print("\n  【全局快捷键】")
        print("    Tab : 准备阶段触发 AI 分析并输出文字指令（每回合仅触发一次）")
        print("    F5  : 记本回合【胜】进入下一回合并解锁 Tab")
        print("    F4  : 记本回合【负】进入下一回合并解锁 Tab")
        print("    F6  : 切换本回合经济（长枪 / ECO短枪 / 半起奖励 / 长枪打ECO）")
        print("    F7  : 手动换边（进攻 <-> 防守）")
        print("    F8  : 手动强制立刻生成一次文字指令（忽略冷却锁）")
        print("    F9  : 隐藏浮窗 / 打断语音")
        print("    F12 : 安全退出并保存本局日志\n")

        def on_press(key):
            try:
                if key == keyboard.Key.tab:
                    self.trigger_tactical_call(manual_force=False)
                elif key == keyboard.Key.f5:
                    self.finish_round(ally_won=True)
                elif key == keyboard.Key.f4:
                    self.finish_round(ally_won=False)
                elif key == keyboard.Key.f6:
                    self.cycle_economy()
                elif key == keyboard.Key.f7:
                    self.toggle_side()
                elif key == keyboard.Key.f8:
                    self.trigger_tactical_call(manual_force=True)
                elif key == keyboard.Key.f9:
                    if self.speaker:
                        self.speaker.stop()
                    if self.overlay:
                        self.overlay.hide()
                    print("\n[F9] 已隐藏浮窗/停止播报。")
                elif key == keyboard.Key.f12:
                    print("\n[F12] 正在退出...")
                    self._running = False
                    if self.speaker:
                        self.speaker.stop()
                    if self.overlay:
                        self.overlay.close()
                    return False
            except Exception as exc:
                print(f"[热键回调异常] {exc}")
            return True

        try:
            with keyboard.Listener(on_press=on_press) as listener:
                listener.join()
        except KeyboardInterrupt:
            self._running = False
        finally:
            self._running = False
            if self.speaker:
                self.speaker.stop()
            if self.overlay:
                self.overlay.close()
            self.save_session()


def _parse_agents(raw: str, default: List[str]) -> List[str]:
    if not raw.strip():
        return default
    parts = [p.strip() for p in raw.replace("，", ",").split(",") if p.strip()]
    return parts if len(parts) >= 1 else default


def main() -> None:
    parser = argparse.ArgumentParser(description="隐世修所 1080p 五排实机 AI 战术指挥 (M2)")
    parser.add_argument("--side", type=str, default="进攻", choices=["进攻", "防守"], help="开局我方阵营")
    parser.add_argument("--ally", type=str, default="", help="我方5名英雄，逗号分隔，如 霓虹,铁臂,幽影,猎枭,零")
    parser.add_argument("--enemy", type=str, default="", help="敌方5名英雄，逗号分隔，如 捷风,铁臂,幽影,猎枭,奇乐")
    parser.add_argument("--model", type=str, default="deepseek-flash", help="默认 deepseek-flash (DeepSeek-V4.1-Flash-1214)")
    parser.add_argument("--voice", action="store_true", help="开启 TTS 语音播报（默认关闭，仅输出文字）")
    parser.add_argument("--overlay", action="store_true", help="开启桌面顶部半透明文字浮窗（单屏无边框窗口化推荐）")
    parser.add_argument("--mic-device", type=int, default=None, help="虚拟声卡 CABLE Input 编号（仅 --voice 时有效）")
    parser.add_argument("--monitor-device", type=int, default=None, help="本地耳机监听设备编号（仅 --voice 时有效）")
    parser.add_argument("--banner-check", action="store_true", help="开启购买阶段顶部横幅防误触校验")
    parser.add_argument("--list-devices", action="store_true", help="仅列出本机音频设备后退出")
    parser.add_argument("--dry-run", action="store_true", help="不截取屏幕，仅用于桌面测试快捷键+API文字输出")
    args = parser.parse_args()

    if args.list_devices:
        list_audio_devices()
        return

    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("[警告] 未检测到环境变量 DEEPSEEK_API_KEY，将回退至离线基线！")

    mic_dev = None
    if args.voice:
        mic_dev = args.mic_device if args.mic_device is not None else find_virtual_cable_device()
        if mic_dev is None:
            print("[提示] 未检测到 VB-Audio CABLE Input 虚拟声卡，将仅在本地耳机播报。")

    ally_agents = _parse_agents(args.ally, ["霓虹", "铁臂", "幽影", "猎枭", "零"])
    enemy_agents = _parse_agents(args.enemy, ["捷风", "铁臂", "幽影", "猎枭", "奇乐"])

    app = LiveHavenIGL(
        ally_side=args.side,
        ally_agents=ally_agents,
        enemy_agents=enemy_agents,
        model_name=args.model,
        enable_voice=args.voice,
        enable_overlay=args.overlay,
        mic_device=mic_dev,
        monitor_device=args.monitor_device,
        use_banner_check=args.banner_check,
        dry_run=args.dry_run,
    )
    app.run()


if __name__ == "__main__":
    main()
