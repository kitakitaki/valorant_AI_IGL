"""
隐世修所 (Haven) 端到端多回合仿真验证脚本 (M1)

无需真实游戏运行即可立刻验证整套链路：
1. 生成 6 个回合的高频小地图连续坐标轨迹（2 FPS，模拟对手真实习惯与双人绑定）。
2. 运行 SpatiotemporalMathEngine 计算对手个体行为熵、概率场主峰、前压指数、双人绑定矩阵与心理动量。
3. 注入第 7 回合 Tab 记分板硬数据（经济、大招、双方阵容）并调用 TacticalBrain 生成 50~90 字简短语音指令。
4. 打印完整延迟剖析（数学引擎耗时 + LLM 推理耗时），检验是否稳在 5 秒总预算内。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import List

import numpy as np

from core.math_engine import (
    AgentObs,
    CalloutTranslator,
    RoundMeta,
    RoundTrajectory,
    SpatiotemporalMathEngine,
)
from core.tactical_brain import CurrentRoundState, TacticalBrain

BASE_DIR = Path(__file__).resolve().parent


def simulate_haven_first_6_rounds(seed: int = 42) -> List[RoundTrajectory]:
    """
    模拟隐世修所上半场前 6 回合（我方进攻、敌方防守，目前比分我方 4:2 领先，对手刚连败 2 把）：
    隐藏在连续轨迹中的真实对手习惯（数学引擎必须自己挖出来，不能靠手写标签）：
    - 敌方【捷风】：行为熵极低！连续 5 把开局 0~18s 高频前压 A大 (0.85, 0.60) 偷首杀，且最近两把都没死，胆子很大。
    - 敌方【奇乐】：死守 C点/车库 (0.18, 0.31)，极其固定。
    - 敌方【幽影】+【铁臂】：高双人绑定系数！每回合经常一起在 B点/A连 (0.53, 0.34) 附近互架协防。
    - 敌方【猎枭】：站位多变（有时 A点有时 C大射箭），行为熵较高。
    - 低置信度语音干扰：队友 R6 随口乱说“感觉对面全在C点”，与小地图真实习惯冲突。
    """
    rng = np.random.default_rng(seed)
    rounds: List[RoundTrajectory] = []

    outcomes = [
        (1, True, "手枪局", "手枪局", []),
        (2, True, "奖励局", "ECO", []),
        (3, False, "奖励局", "长枪局", ["奇乐"]),
        (4, False, "长枪局", "长枪局", ["铁臂"]),
        (5, True, "长枪局", "长枪局", []),
        (6, True, "长枪局", "强起", ["猎枭"]),
    ]

    for r_num, ally_won, ally_econ, enemy_econ, ults_used in outcomes:
        obs: List[AgentObs] = []
        # 2 FPS 采样前 45 秒
        for step in range(0, 90):
            t = step * 0.5

            # 1) 敌方捷风：几乎每把开局前压 A大 (0.85, 0.58~0.66)
            if t <= 22.0:
                jx = 0.85 + rng.normal(0, 0.018)
                jy = 0.42 + min(0.22, t * 0.013) + rng.normal(0, 0.018)
            else:
                jx = 0.82 + rng.normal(0, 0.04)
                jy = 0.32 + rng.normal(0, 0.04)
            obs.append(AgentObs(t=t, agent="捷风", team="enemy", x=float(np.clip(jx, 0.02, 0.98)), y=float(np.clip(jy, 0.02, 0.98))))

            # 2) 敌方奇乐：极稳死守 C点 (0.17, 0.30)
            kx = 0.17 + rng.normal(0, 0.022)
            ky = 0.30 + rng.normal(0, 0.022)
            obs.append(AgentObs(t=t, agent="奇乐", team="enemy", x=float(np.clip(kx, 0.02, 0.98)), y=float(np.clip(ky, 0.02, 0.98))))

            # 3) 敌方幽影 + 铁臂：强双人绑定，共同游走于 B点/中路窗口/A连 (0.50~0.60, 0.32~0.42)
            base_x = 0.52 + 0.06 * np.sin(t / 10.0 + r_num)
            base_y = 0.36 + 0.04 * np.cos(t / 12.0)
            obs.append(AgentObs(t=t, agent="幽影", team="enemy", x=float(np.clip(base_x + rng.normal(0, 0.015), 0.02, 0.98)), y=float(np.clip(base_y + rng.normal(0, 0.015), 0.02, 0.98))))
            obs.append(AgentObs(t=t, agent="铁臂", team="enemy", x=float(np.clip(base_x + 0.04 + rng.normal(0, 0.018), 0.02, 0.98)), y=float(np.clip(base_y + 0.02 + rng.normal(0, 0.018), 0.02, 0.98))))

            # 4) 敌方猎枭：多变轮换（每回合随机去 A点/车库/C大）
            sova_spots = [(0.82, 0.30), (0.33, 0.44), (0.13, 0.52), (0.64, 0.26)]
            sx0, sy0 = sova_spots[r_num % len(sova_spots)]
            sx = sx0 + rng.normal(0, 0.06)
            sy = sy0 + rng.normal(0, 0.06)
            obs.append(AgentObs(t=t, agent="猎枭", team="enemy", x=float(np.clip(sx, 0.02, 0.98)), y=float(np.clip(sy, 0.02, 0.98))))

        voice_notes = ["队友说感觉对面全在C点"] if r_num == 6 else []
        deaths = {"捷风": 0, "奇乐": 1, "幽影": 1, "铁臂": 1, "猎枭": 1} if ally_won else {"捷风": 0}

        rounds.append(
            RoundTrajectory(
                meta=RoundMeta(
                    round_num=r_num,
                    ally_side="进攻",
                    ally_won=ally_won,
                    ally_econ_type=ally_econ,
                    enemy_econ_type=enemy_econ,
                    enemy_ults_used=ults_used,
                    enemy_deaths_by_agent=deaths,
                    voice_notes_low_conf=voice_notes,
                ),
                observations=obs,
            )
        )
    return rounds


def main() -> None:
    parser = argparse.ArgumentParser(description="隐世修所 6 回合仿真与云端指令测试")
    parser.add_argument("--provider", type=str, default="auto", choices=["auto", "deepseek", "gemini"], help="云端接口提供方")
    parser.add_argument("--model", type=str, default=os.environ.get("LLM_MODEL", "deepseek-flash"), help="模型 ID (DeepSeek V4.1: deepseek-flash / deepseek-v4-pro)")
    parser.add_argument("--base-url", type=str, default=None, help="自定义 OpenAI 兼容 Base URL (默认 https://api.deepseek.com)")
    parser.add_argument("--list-models", action="store_true", help="列出当前 API Key 可用的模型")
    parser.add_argument("--thinking", action="store_true", help="开启 DeepSeek 深度思考模式（会增加延迟）")
    parser.add_argument("--speak", action="store_true", help="生成指令后立刻用 Edge-TTS 播报试听")
    args = parser.parse_args()

    if args.list_models:
        if args.provider == "deepseek" or (args.provider == "auto" and os.environ.get("DEEPSEEK_API_KEY")):
            import urllib.request
            base = (args.base_url or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")
            req = urllib.request.Request(
                f"{base}/models",
                headers={"Authorization": f"Bearer {os.environ.get('DEEPSEEK_API_KEY', '')}"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for item in data.get("data", []):
                print(item.get("id"))
        else:
            from google import genai
            client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
            for m in client.models.list():
                if "generateContent" in (getattr(m, "supported_actions", None) or []):
                    print(m.name)
        return

    translator = CalloutTranslator(BASE_DIR / "config" / "haven_1080p.json")
    engine = SpatiotemporalMathEngine(translator)
    brain = TacticalBrain(
        agents_path=BASE_DIR / "knowledge" / "agents.json",
        playbook_path=BASE_DIR / "knowledge" / "haven_playbook.json",
        provider=args.provider,
        model_name=args.model,
        thinking_level="low",
        base_url=args.base_url,
        enable_thinking=args.thinking,
    )

    print("=== [1] 生成隐世修所前 6 回合高频小地图轨迹 (2 FPS) ===")
    rounds = simulate_haven_first_6_rounds()
    total_obs = sum(len(r.observations) for r in rounds)
    print(f"已加载 {len(rounds)} 回合，共 {total_obs} 条连续时空观测点。\n")

    print("=== [2] 运行高频小地图数学引擎（去点位化 KDE + 行为熵 + 双人绑定）===")
    t0 = time.perf_counter()
    math_report = engine.analyze_match_history(
        rounds=rounds,
        current_ally_side="进攻",
        current_score=(4, 2),
    )
    math_elapsed = time.perf_counter() - t0
    print(json.dumps(math_report, ensure_ascii=False, indent=2))
    print(f"\n[延迟] 数学引擎耗时: {math_elapsed * 1000:.1f} ms\n")

    # 模拟第 7 回合准备阶段按下 Tab 截到的当前硬数据
    current = CurrentRoundState(
        round_num=7,
        ally_side="进攻",
        ally_agents=["霓虹", "铁臂", "幽影", "猎枭", "零"],
        enemy_agents=["捷风", "铁臂", "幽影", "猎枭", "奇乐"],
        ally_econ_summary="全员长枪满甲满技能",
        enemy_econ_summary="全员长枪局（捷风经济够起大狙）",
        ally_ults_ready=["铁臂", "猎枭"],
        enemy_ults_ready=["捷风", "奇乐"],
    )

    print("=== [3] 触发云端战术大脑 v2（先定因果总思路 -> 55~95 字简短语音指令 -> 自动质检）===")
    decision = brain.decide(current, math_report)
    print(f"推理模式: {decision.mode}")
    print(f"推理耗时: {decision.elapsed_sec:.2f} s")
    print(f"召回职业三元组: {decision.retrieved_ids}")
    print(f"【核心总思路】: {decision.thesis}")
    print(f"【最终语音指令】({len(decision.voice_call)} 字):\n>>> {decision.voice_call}")
    print(f"【反云玩家质检】: {'PASS' if decision.critic_passed else 'FAIL -> ' + str(decision.critic_violations)}\n")

    tts_elapsed = 0.7
    if args.speak:
        from core.tts_speaker import speak_text
        tts_elapsed = speak_text(decision.voice_call)
        print(f"[TTS 实测合成耗时] {tts_elapsed:.2f} s")

    est_total = math_elapsed + decision.elapsed_sec + tts_elapsed
    print(f"=== [4] 延迟预算评估 ===")
    print(f"数学分析({math_elapsed*1000:.1f}ms) + 推理({decision.elapsed_sec:.2f}s) + TTS({tts_elapsed:.2f}s) ≈ {est_total:.2f}s (目标 ≤ 5.0s)")


if __name__ == "__main__":
    main()
