"""
隐世修所 (Haven) 6 大经典场景职业 IGL 压力测试与模型对比基准

测试 6 个覆盖攻防、快/慢回防、ECO短枪、骗大招、反强起、反假打的真实隐世修所场景，
量化评测：
1. 数学引擎是否精准测出回防触发速度、行为熵、双人绑定与经济距离规则；
2. 战术大脑是否能先给出有因果灵魂的总思路 (thesis)；
3. 语音口令是否 100% 通过反云玩家质检 (TacticalCritic)；
4. 对比 deepseek-flash vs deepseek-v4-pro 的延迟与实战质量，并导出完整报告。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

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


def _make_attack_history(
    fast_enemy_rotate: bool = True,
    enemy_streak_loss: int = 2,
    seed: int = 100,
) -> List[RoundTrajectory]:
    """构造 5 回合攻防高频小地图连续轨迹，精确控制敌方回防速度（~3.5s 极快 vs 不动/15s 慢）。"""
    rng = np.random.default_rng(seed)
    rounds: List[RoundTrajectory] = []
    for r_num in range(1, 6):
        obs: List[AgentObs] = []
        ally_won = r_num >= (6 - enemy_streak_loss)
        for step in range(90):
            t = step * 0.5
            # 我方在 t=10s 率先在 A大 (0.80, 0.58) 施压露头
            if t >= 10.0:
                obs.append(AgentObs(t=t, agent="霓虹", team="ally", x=0.80 + rng.normal(0, 0.015), y=0.58 + rng.normal(0, 0.015)))
                obs.append(AgentObs(t=t, agent="铁臂", team="ally", x=0.78 + rng.normal(0, 0.015), y=0.62 + rng.normal(0, 0.015)))
            else:
                obs.append(AgentObs(t=t, agent="霓虹", team="ally", x=0.55, y=0.82))

            # 敌方捷风：高频前压 A大 (0.81, 0.58)
            jx = 0.81 + rng.normal(0, 0.018)
            jy = (0.45 + min(0.18, t * 0.012)) if t <= 20 else 0.36
            obs.append(AgentObs(t=t, agent="捷风", team="enemy", x=float(np.clip(jx, 0.02, 0.98)), y=float(np.clip(jy, 0.02, 0.98))))

            # 敌方奇乐：死守 C点 (0.14, 0.36)
            obs.append(AgentObs(t=t, agent="奇乐", team="enemy", x=0.14 + rng.normal(0, 0.018), y=0.36 + rng.normal(0, 0.018)))

            # 敌方幽影 + 铁臂：原本在 B点/车库 (0.42~0.47, 0.37)
            if fast_enemy_rotate and t >= 13.5:
                # 3.5 秒内立刻拉向 A连/A点 (0.72, 0.35) —— 极快过度协防！
                ox, oy = 0.72 + rng.normal(0, 0.02), 0.35 + rng.normal(0, 0.02)
                bx, by = 0.68 + rng.normal(0, 0.02), 0.36 + rng.normal(0, 0.02)
            elif (not fast_enemy_rotate) and t >= 26.0:
                # 16 秒后才慢吞吞移到 A连
                ox, oy = 0.63 + rng.normal(0, 0.02), 0.35 + rng.normal(0, 0.02)
                bx, by = 0.48 + rng.normal(0, 0.02), 0.38 + rng.normal(0, 0.02)
            else:
                ox, oy = 0.46 + rng.normal(0, 0.018), 0.37 + rng.normal(0, 0.018)
                bx, by = 0.41 + rng.normal(0, 0.018), 0.42 + rng.normal(0, 0.018)
            obs.append(AgentObs(t=t, agent="幽影", team="enemy", x=float(np.clip(ox, 0.02, 0.98)), y=float(np.clip(oy, 0.02, 0.98))))
            obs.append(AgentObs(t=t, agent="铁臂", team="enemy", x=float(np.clip(bx, 0.02, 0.98)), y=float(np.clip(by, 0.02, 0.98))))

            # 敌方猎枭：多变轮换
            s_spots = [(0.33, 0.48), (0.82, 0.37), (0.14, 0.58)]
            sx, sy = s_spots[r_num % len(s_spots)]
            obs.append(AgentObs(t=t, agent="猎枭", team="enemy", x=sx + rng.normal(0, 0.04), y=sy + rng.normal(0, 0.04)))

        rounds.append(
            RoundTrajectory(
                meta=RoundMeta(
                    round_num=r_num,
                    ally_side="进攻",
                    ally_won=ally_won,
                    ally_econ_type="长枪局",
                    enemy_econ_type="长枪局",
                ),
                observations=obs,
            )
        )
    return rounds


def _make_defense_history(enemy_multi_fake: bool = True, enemy_loss_streak: int = 3, seed: int = 200) -> List[RoundTrajectory]:
    """构造 5 回合防守历史轨迹。"""
    rng = np.random.default_rng(seed)
    rounds: List[RoundTrajectory] = []
    for r_num in range(1, 6):
        obs: List[AgentObs] = []
        ally_won = r_num >= (6 - enemy_loss_streak)
        for step in range(90):
            t = step * 0.5
            if enemy_multi_fake:
                # 敌方进攻习惯：前期 C大给声，中期横跨全图转 A/B
                cx = 0.12 if t < 18 else 0.78
                cy = 0.62 if t < 18 else 0.55
                obs.append(AgentObs(t=t, agent="霓虹", team="enemy", x=cx + rng.normal(0, 0.02), y=cy + rng.normal(0, 0.02)))
                obs.append(AgentObs(t=t, agent="幽影", team="enemy", x=0.33 + rng.normal(0, 0.02), y=0.52 + rng.normal(0, 0.02)))
                obs.append(AgentObs(t=t, agent="猎枭", team="enemy", x=0.14 + rng.normal(0, 0.02), y=0.64 + rng.normal(0, 0.02)))
                obs.append(AgentObs(t=t, agent="尚勃勒", team="enemy", x=0.80 + rng.normal(0, 0.02), y=0.64 + rng.normal(0, 0.02)))
            else:
                # 敌方抱团压车库/B
                obs.append(AgentObs(t=t, agent="霓虹", team="enemy", x=0.36 + rng.normal(0, 0.02), y=0.50 + rng.normal(0, 0.02)))
                obs.append(AgentObs(t=t, agent="铁臂", team="enemy", x=0.38 + rng.normal(0, 0.02), y=0.52 + rng.normal(0, 0.02)))
                obs.append(AgentObs(t=t, agent="幽影", team="enemy", x=0.45 + rng.normal(0, 0.02), y=0.54 + rng.normal(0, 0.02)))
        rounds.append(
            RoundTrajectory(
                meta=RoundMeta(
                    round_num=r_num,
                    ally_side="防守",
                    ally_won=ally_won,
                    ally_econ_type="长枪局",
                    enemy_econ_type="长枪局",
                ),
                observations=obs,
            )
        )
    return rounds


def build_benchmark_cases() -> List[Tuple[str, List[RoundTrajectory], Tuple[int, int], CurrentRoundState]]:
    return [
        (
            "S1_进攻_敌方回防极快_长枪局",
            _make_attack_history(fast_enemy_rotate=True, enemy_streak_loss=1, seed=101),
            (3, 2),
            CurrentRoundState(
                round_num=6,
                ally_side="进攻",
                ally_agents=["霓虹", "铁臂", "幽影", "猎枭", "零"],
                enemy_agents=["捷风", "铁臂", "幽影", "猎枭", "奇乐"],
                ally_econ_summary="全员长枪满甲满技能",
                enemy_econ_summary="全员长枪局",
                ally_ults_ready=["猎枭"],
                enemy_ults_ready=[],
            ),
        ),
        (
            "S2_进攻_我方没钱短枪ECO_敌方回防快",
            _make_attack_history(fast_enemy_rotate=True, enemy_streak_loss=0, seed=102),
            (2, 3),
            CurrentRoundState(
                round_num=6,
                ally_side="进攻",
                ally_agents=["霓虹", "铁臂", "幽影", "猎枭", "零"],
                enemy_agents=["捷风", "铁臂", "幽影", "猎枭", "奇乐"],
                ally_econ_summary="全员没钱ECO短枪半甲（正义+短喷+冲锋枪）",
                enemy_econ_summary="敌方全员满配长枪",
                ally_ults_ready=[],
                enemy_ults_ready=["幽影"],
            ),
        ),
        (
            "S3_进攻_敌方奇乐大招死守C_防云玩家幻觉压力测",
            _make_attack_history(fast_enemy_rotate=True, enemy_streak_loss=2, seed=103),
            (4, 2),
            CurrentRoundState(
                round_num=7,
                ally_side="进攻",
                ally_agents=["霓虹", "铁臂", "幽影", "猎枭", "零"],
                enemy_agents=["捷风", "铁臂", "幽影", "猎枭", "奇乐"],
                ally_econ_summary="全员长枪满技能",
                enemy_econ_summary="全员长枪局（捷风大狙经济够）",
                ally_ults_ready=["铁臂", "猎枭"],
                enemy_ults_ready=["捷风", "奇乐"],
            ),
        ),
        (
            "S4_进攻_敌方死守慢回防_双人绑车库B",
            _make_attack_history(fast_enemy_rotate=False, enemy_streak_loss=0, seed=104),
            (2, 3),
            CurrentRoundState(
                round_num=6,
                ally_side="进攻",
                ally_agents=["霓虹", "铁臂", "幽影", "猎枭", "零"],
                enemy_agents=["捷风", "铁臂", "幽影", "猎枭", "奇乐"],
                ally_econ_summary="全员长枪满甲",
                enemy_econ_summary="全员长枪局",
                ally_ults_ready=["幽影"],
                enemy_ults_ready=[],
            ),
        ),
        (
            "S5_防守_对手连败3把强起短枪_防近点冲锋",
            _make_defense_history(enemy_multi_fake=False, enemy_loss_streak=3, seed=201),
            (4, 1),
            CurrentRoundState(
                round_num=6,
                ally_side="防守",
                ally_agents=["霓虹", "尚勃勒", "幽影", "猎枭", "蝰蛇"],
                enemy_agents=["霓虹", "铁臂", "幽影", "猎枭", "奇乐"],
                ally_econ_summary="全员长枪满甲",
                enemy_econ_summary="对手连败没钱强起短枪+蜂刺",
                ally_ults_ready=["猎枭"],
                enemy_ults_ready=[],
            ),
        ),
        (
            "S6_防守_破对手LOUD风格多路假打拉扯",
            _make_defense_history(enemy_multi_fake=True, enemy_loss_streak=0, seed=202),
            (3, 3),
            CurrentRoundState(
                round_num=7,
                ally_side="防守",
                ally_agents=["霓虹", "尚勃勒", "幽影", "猎枭", "蝰蛇"],
                enemy_agents=["霓虹", "尚勃勒", "幽影", "猎枭", "阿斯特拉"],
                ally_econ_summary="全员长枪满甲",
                enemy_econ_summary="全员长枪局",
                ally_ults_ready=["蝰蛇"],
                enemy_ults_ready=["阿斯特拉"],
            ),
        ),
    ]


def run_benchmark(model_name: str, enable_thinking: bool = False) -> Dict[str, object]:
    translator = CalloutTranslator(BASE_DIR / "config" / "haven_1080p.json")
    engine = SpatiotemporalMathEngine(translator)
    brain = TacticalBrain(
        agents_path=BASE_DIR / "knowledge" / "agents.json",
        playbook_path=BASE_DIR / "knowledge" / "haven_playbook.json",
        provider="deepseek",
        model_name=model_name,
        enable_thinking=enable_thinking,
    )

    results = []
    print(f"\n==================== 评测模型: {model_name} (thinking={enable_thinking}) ====================")
    for case_name, rounds, score, current in build_benchmark_cases():
        t0 = time.perf_counter()
        report = engine.analyze_match_history(rounds, current.ally_side, score)
        math_ms = (time.perf_counter() - t0) * 1000.0
        dec = brain.decide(current, report)

        status = "PASS" if dec.critic_passed else f"FAIL({dec.critic_violations})"
        print(f"\n[{case_name}]")
        print(f"  数学耗时: {math_ms:.1f}ms | 推理耗时: {dec.elapsed_sec:.2f}s | 模式: {dec.mode} | 质检: {status}")
        print(f"  回防判定: {report.get('enemy_rotation_profile')}")
        print(f"  召回三元组: {dec.retrieved_ids}")
        print(f"  【总思路】: {dec.thesis}")
        print(f"  【语音令】({len(dec.voice_call)}字): {dec.voice_call}")

        results.append({
            "case": case_name,
            "math_ms": round(math_ms, 1),
            "llm_sec": round(dec.elapsed_sec, 2),
            "mode": dec.mode,
            "retrieved_ids": dec.retrieved_ids,
            "thesis": dec.thesis,
            "voice_call": dec.voice_call,
            "char_len": len(dec.voice_call),
            "critic_passed": dec.critic_passed,
            "critic_violations": dec.critic_violations,
            "retried": dec.retried,
        })

    pass_rate = sum(1 for r in results if r["critic_passed"]) / len(results)
    avg_sec = float(np.mean([r["llm_sec"] for r in results]))
    max_sec = float(np.max([r["llm_sec"] for r in results]))
    summary = {
        "model": model_name,
        "thinking": enable_thinking,
        "pass_rate": round(pass_rate, 3),
        "avg_llm_sec": round(avg_sec, 2),
        "max_llm_sec": round(max_sec, 2),
        "cases": results,
    }
    print(f"\n>>> 总结 [{model_name}]: 质检通过率 {pass_rate*100:.1f}% | 平均推理 {avg_sec:.2f}s | 最慢 {max_sec:.2f}s")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="隐世修所 6 场景职业 IGL 基准对比测试")
    parser.add_argument("--models", nargs="+", default=["deepseek-flash", "deepseek-v4-pro"], help="要对比的模型列表")
    parser.add_argument("--out", type=Path, default=BASE_DIR / "data" / "benchmark_v2_report.json", help="报告输出 JSON 路径")
    args = parser.parse_args()

    all_reports = [run_benchmark(m, enable_thinking=False) for m in args.models]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整对比报告已保存至: {args.out}")


if __name__ == "__main__":
    main()
