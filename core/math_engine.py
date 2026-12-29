"""
隐世修所 (Haven) 高频小地图时空数学建模引擎（路线 1）

核心设计原则：
1. 上游数学计算完全脱离人工“点位标签”，所有轨迹与统计均在归一化连续空间 [0, 1]^2 上进行。
2. 为每个对手建立条件时空核密度场 (2D KDE)、空间行为熵 (Entropy)、前压深度、转点速率与双人绑定矩阵。
3. 仅在最末端输出给 LLM 之前，将数学概率场热点坐标 (x*, y*) 翻译为隐世修所标准中文报点名。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class AgentObs:
    """单帧中单个角色的连续小地图观测。"""
    t: float          # 回合内时间戳（秒），0 表示屏障落下
    agent: str        # 英雄中文名，如 "捷风"
    team: str         # "ally" 或 "enemy"
    x: float          # 归一化坐标 [0, 1]，左->右（C->B->A）
    y: float          # 归一化坐标 [0, 1]，上->下（防守家->进攻家）
    alive: bool = True


@dataclass
class RoundMeta:
    """单个回合的宏观硬数据（通常由准备阶段 Tab + 回合结算获得）。"""
    round_num: int
    ally_side: str                  # "进攻" 或 "防守"
    ally_won: bool
    ally_econ_type: str             # "手枪局" / "ECO" / "强起" / "奖励局" / "长枪局"
    enemy_econ_type: str
    enemy_ults_used: List[str] = field(default_factory=list)
    enemy_deaths_by_agent: Dict[str, int] = field(default_factory=dict)
    voice_notes_low_conf: List[str] = field(default_factory=list)


@dataclass
class RoundTrajectory:
    meta: RoundMeta
    observations: List[AgentObs]


class CalloutTranslator:
    """最末端语义翻译层：仅负责将连续坐标 (x, y) 映射到隐世修所中文报点名。"""

    def __init__(self, config_path: Path):
        data = json.loads(config_path.read_text(encoding="utf-8"))
        raw_anchors: Dict[str, List[float]] = data["callout_anchors_norm"]
        self.anchors: Dict[str, np.ndarray] = {
            name: np.array(coord, dtype=np.float64)
            for name, coord in raw_anchors.items()
            if not name.startswith("_")
        }

    def translate(self, x: float, y: float) -> str:
        pt = np.array([x, y], dtype=np.float64)
        best_name = "中路"
        best_dist = float("inf")
        for name, anchor in self.anchors.items():
            d = float(np.linalg.norm(pt - anchor))
            if d < best_dist:
                best_dist = d
                best_name = name
        return best_name


class SpatiotemporalMathEngine:
    """
    基于连续时空坐标的多智能体习惯与交互图分析器。
    不依赖点位硬编码，纯 numpy 毫秒级运行。
    """

    def __init__(
        self,
        translator: CalloutTranslator,
        grid_size: int = 20,
        kde_sigma: float = 0.048,
        pair_sigma: float = 0.14,
    ):
        self.translator = translator
        self.grid_size = grid_size
        self.kde_sigma = kde_sigma
        self.pair_sigma = pair_sigma

        # 预构建 [0, 1]^2 离散评估网格（用于连续核密度估计与行为熵积分）
        lin = np.linspace(0.025, 0.975, grid_size)
        gx, gy = np.meshgrid(lin, lin)  # shape: (G, G)
        self.grid_x = gx
        self.grid_y = gy

        # 计算单点高斯核的基准下界熵，用于消除核带宽引入的固定偏置
        single_pt_kde = self._compute_kde(np.array([[0.5, 0.5]], dtype=np.float64))
        self._entropy_floor = self._raw_normalized_entropy(single_pt_kde)

    def _compute_kde(self, pts: np.ndarray) -> np.ndarray:
        """在 [0, 1]^2 网格上计算二维高斯核密度场，返回归一化概率分布 (G, G)。"""
        if len(pts) == 0:
            return np.zeros((self.grid_size, self.grid_size), dtype=np.float64)

        dx = self.grid_x[:, :, None] - pts[None, None, :, 0]
        dy = self.grid_y[:, :, None] - pts[None, None, :, 1]
        dist_sq = dx * dx + dy * dy
        field = np.exp(-dist_sq / (2.0 * self.kde_sigma ** 2)).sum(axis=2)
        total = field.sum()
        if total <= 1e-12:
            return np.zeros_like(field)
        return field / total

    @staticmethod
    def _raw_normalized_entropy(prob: np.ndarray) -> float:
        p = prob[prob > 1e-12]
        if len(p) == 0:
            return 1.0
        h = -float(np.sum(p * np.log(p)))
        h_max = math.log(prob.size)
        return min(1.0, max(0.0, h / h_max))

    def _normalized_entropy(self, prob: np.ndarray) -> float:
        """扣除单点核下界后的有效空间行为熵 H_eff in [0, 1]：0=完全固定死板，1=全图均匀随机。"""
        raw = self._raw_normalized_entropy(prob)
        denom = max(1e-6, 1.0 - self._entropy_floor)
        return min(1.0, max(0.0, (raw - self._entropy_floor) / denom))

    def _peak_coord(self, prob: np.ndarray) -> Tuple[float, float, float]:
        """提取概率场主峰坐标 (x*, y*) 及峰值局部 3x3 质量占比（可预测置信度）。"""
        if prob.sum() <= 1e-12:
            return (0.5, 0.5, 0.0)
        idx = int(np.argmax(prob))
        iy, ix = divmod(idx, self.grid_size)
        y0, y1 = max(0, iy - 1), min(self.grid_size, iy + 2)
        x0, x1 = max(0, ix - 1), min(self.grid_size, ix + 2)
        local_mass = float(prob[y0:y1, x0:x1].sum())
        return (float(self.grid_x[iy, ix]), float(self.grid_y[iy, ix]), local_mass)

    def _compute_agent_kinematics(
        self,
        rounds: List[RoundTrajectory],
        agent: str,
        enemy_is_defender: bool,
    ) -> Tuple[float, float]:
        """
        计算单个对手的平均移动速率（转点速度）和开局前压深度。
        坐标系约定：防守方出生在 y~0.12，进攻方出生在 y~0.88。
        """
        speeds: List[float] = []
        early_aggressions: List[float] = []

        for r in rounds:
            obs = sorted(
                [o for o in r.observations if o.team == "enemy" and o.agent == agent and o.alive],
                key=lambda o: o.t,
            )
            for a, b in zip(obs, obs[1:]):
                dt = b.t - a.t
                if 0.1 <= dt <= 4.0:
                    dist = math.hypot(b.x - a.x, b.y - a.y)
                    speeds.append(dist / dt)

            early_obs = [o for o in obs if o.t <= 22.0]
            if early_obs:
                if enemy_is_defender:
                    # 防守方 y 越大说明越往进攻方半场前压
                    max_push = max(o.y for o in early_obs)
                    early_aggressions.append(max(0.0, min(1.0, (max_push - 0.25) / 0.55)))
                else:
                    # 进攻方 y 越小说明越往防守包点深入
                    max_push = min(o.y for o in early_obs)
                    early_aggressions.append(max(0.0, min(1.0, (0.75 - max_push) / 0.55)))

        avg_speed = float(np.mean(speeds)) if speeds else 0.0
        avg_aggr = float(np.mean(early_aggressions)) if early_aggressions else 0.0
        return avg_speed, avg_aggr

    def _compute_pairing_matrix(
        self,
        rounds: List[RoundTrajectory],
        enemy_agents: List[str],
    ) -> List[Dict[str, object]]:
        """
        计算动态时空交互图的边权：对手双人协同/绑定系数。
        在每个时间片内，若两人同时被观测到，累加高斯空间亲和度 exp(-d^2 / 2σ^2)。
        """
        n = len(enemy_agents)
        idx_map = {a: i for i, a in enumerate(enemy_agents)}
        affinity_sum = np.zeros((n, n), dtype=np.float64)
        co_obs_count = np.zeros((n, n), dtype=np.float64)

        for r in rounds:
            # 按 1 秒时间桶对齐同步观测
            buckets: Dict[int, Dict[str, Tuple[float, float]]] = {}
            for o in r.observations:
                if o.team == "enemy" and o.alive and o.agent in idx_map:
                    tb = int(round(o.t))
                    buckets.setdefault(tb, {})[o.agent] = (o.x, o.y)

            for agents_at_t in buckets.values():
                names = list(agents_at_t.keys())
                for i in range(len(names)):
                    for j in range(i + 1, len(names)):
                        a1, a2 = names[i], names[j]
                        p1, p2 = agents_at_t[a1], agents_at_t[a2]
                        d_sq = (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2
                        w = math.exp(-d_sq / (2.0 * self.pair_sigma ** 2))
                        u, v = idx_map[a1], idx_map[a2]
                        affinity_sum[u, v] += w
                        affinity_sum[v, u] += w
                        co_obs_count[u, v] += 1.0
                        co_obs_count[v, u] += 1.0

        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                if co_obs_count[i, j] >= 3:
                    score = float(affinity_sum[i, j] / co_obs_count[i, j])
                    if score >= 0.45:
                        pairs.append({
                            "pair": [enemy_agents[i], enemy_agents[j]],
                            "binding_score": round(score, 2),
                            "co_observations": int(co_obs_count[i, j]),
                        })
        pairs.sort(key=lambda x: x["binding_score"], reverse=True)
        return pairs

    def _compute_enemy_rotation_profile(
        self,
        rounds: List[RoundTrajectory],
        enemy_is_defender: bool,
    ) -> Dict[str, object]:
        """
        测算敌方回防/转点触发速度（Rotation Reaction Speed）。
        在攻方回合中：检测我方在某一侧（A侧 x>0.65 或 C侧 x<0.35）率先施压的时间 t0，
        随后测量原本位于另一侧（|x - side_x| > 0.35）的防守方成员多久后开始明显横移向受压侧（Δx >= 0.14）。
        """
        if not enemy_is_defender:
            # 我方防守时，统计敌方进攻是否频繁跨区转点/假打（单回合敌方质心横跨幅度）
            x_spans: List[float] = []
            for r in rounds:
                enemy_xs = [o.x for o in r.observations if o.team == "enemy" and o.alive and 5.0 <= o.t <= 55.0]
                if len(enemy_xs) >= 10:
                    x_spans.append(float(max(enemy_xs) - min(enemy_xs)))
            avg_span = float(np.mean(x_spans)) if x_spans else 0.0
            style = (
                "高频多路拉扯/假打转点(必须主动前压拿空点信息，别吃假打)"
                if avg_span >= 0.62
                else ("常规控图推进" if avg_span >= 0.42 else "偏单边抱团直冲")
            )
            return {
                "metric_type": "enemy_attack_spread",
                "avg_horizontal_span": round(avg_span, 2),
                "judgment": style,
            }

        reaction_times: List[float] = []
        over_rotate_rounds = 0
        evaluated_rounds = 0

        for r in rounds:
            # 找我方最早在 A侧(x>0.65) 或 C侧(x<0.35) 且推进到前场(y<0.68) 的施压时刻 t0
            ally_pressures = sorted(
                [
                    o for o in r.observations
                    if o.team == "ally" and o.alive and o.y < 0.68 and (o.x > 0.65 or o.x < 0.35)
                ],
                key=lambda o: o.t,
            )
            if not ally_pressures:
                continue

            evaluated_rounds += 1
            t0 = ally_pressures[0].t
            pressure_on_a = ally_pressures[0].x > 0.65
            target_dir = 1.0 if pressure_on_a else -1.0

            # 检查 t0 时刻位于反侧的敌方防守者，记录其何时横向移动超过 0.14 朝向受压侧
            enemy_by_agent: Dict[str, List[AgentObs]] = {}
            for o in r.observations:
                if o.team == "enemy" and o.alive:
                    enemy_by_agent.setdefault(o.agent, []).append(o)

            round_min_dt: Optional[float] = None
            rotators_in_round = 0
            for obs_list in enemy_by_agent.values():
                obs_list.sort(key=lambda o: o.t)
                at_t0 = [o for o in obs_list if abs(o.t - t0) <= 2.5]
                if not at_t0:
                    continue
                x0 = at_t0[0].x
                # 仅考察原本在反侧（离受压侧较远）的协防者
                is_opposite = (x0 < 0.55) if pressure_on_a else (x0 > 0.45)
                if not is_opposite:
                    continue
                for later in obs_list:
                    if later.t <= t0:
                        continue
                    shift = (later.x - x0) * target_dir
                    if shift >= 0.14:
                        dt = later.t - t0
                        rotators_in_round += 1
                        if round_min_dt is None or dt < round_min_dt:
                            round_min_dt = dt
                        break

            if round_min_dt is not None:
                reaction_times.append(round_min_dt)
            if rotators_in_round >= 2:
                over_rotate_rounds += 1

        if not reaction_times:
            return {
                "metric_type": "enemy_defense_rotation",
                "avg_reaction_sec": None,
                "over_rotate_ratio": 0.0,
                "speed_label": "样本不足(先用默认试探对面回防速度)",
            }

        avg_dt = float(np.mean(reaction_times))
        over_ratio = over_rotate_rounds / max(1, evaluated_rounds)
        if avg_dt <= 6.5 or over_ratio >= 0.55:
            label = "回防极快/极易过度协防(极度吃Fake假打！非常适合Fake一边抽空另一边打夹击或Rush)"
        elif avg_dt <= 12.0:
            label = "常规回防速度(需足量道具制造假打压力才转得动)"
        else:
            label = "死守不轻动/回防偏慢(单人小假打骗不动，适合局部多打少重道具强爆或控车库夹击)"

        return {
            "metric_type": "enemy_defense_rotation",
            "avg_reaction_sec": round(avg_dt, 1),
            "over_rotate_ratio": round(over_ratio, 2),
            "speed_label": label,
        }

    @staticmethod
    def infer_engagement_distance_rule(
        ally_side: str,
        ally_econ_summary: str,
        enemy_econ_summary: str,
    ) -> Dict[str, str]:
        """根据双方经济与枪械差距，推导本回合硬性的交火距离与选点原则。"""
        low_econ_kw = ("ECO", "eco", "没钱", "短枪", "半起", "手枪", "喷子", "冲锋", "奖励", "强起", "混起")
        sniper_kw = ("大狙", "冥驹", "OP", "op")

        ally_low = any(k in ally_econ_summary for k in low_econ_kw)
        enemy_low = any(k in enemy_econ_summary for k in low_econ_kw)
        enemy_sniper = any(k in enemy_econ_summary for k in sniper_kw)

        if ally_low and not enemy_low:
            if ally_side == "进攻":
                return {
                    "econ_posture": "我方经济劣势(短枪/半起打长枪)",
                    "distance_rule": "必须强制拉近交火距离！严禁在A大/C大长廊与长枪对架。优先选择【Fake A/C 骗走防守后抱团近点Rush B】或【双人/多人近点打车库/A短换长枪】。",
                }
            return {
                "econ_posture": "我方防守经济劣势(短枪/半起打长枪)",
                "distance_rule": "严禁三点均分被各个击破！必须放弃至少一个点，重兵叠防近距离交叉火力点（B点+车库或A短近点）贴脸换长枪。",
            }

        if enemy_low and not ally_low:
            if ally_side == "进攻":
                return {
                    "econ_posture": "我方长枪优势打对手经济局",
                    "distance_rule": "必须拉远交火距离，严防对手在车库/A短/B近点藏短喷或跑打偷长枪！优先用道具清近点，主打A大/C大远距离枪线碾压。",
                }
            return {
                "econ_posture": "我方防守长枪打对手经济局",
                "distance_rule": "预判对手必想拉近距离抱团Rush B/车库或赌单点！禁止贴脸送长枪，保持远距离架枪线，重防B+车库近点入口并留道具拖延。",
            }

        if enemy_sniper and ally_side == "进攻":
            return {
                "econ_posture": "长枪局且敌方具备大狙威胁",
                "distance_rule": "严禁干拉A大/C大直架线送首杀！必须用先锋探测/无人机/闪逼退大狙，或直接避开大狙防区利用假打/车库夹击破点。",
            }

        return {
            "econ_posture": "双方均势长枪局",
            "distance_rule": "常规控图与心理博弈优先：结合对手回防速度、低熵站位和双方大招决定打默认控车库夹击、假打转点还是反抓前压。",
        }

    def analyze_match_history(
        self,
        rounds: List[RoundTrajectory],
        current_ally_side: str,
        current_score: Tuple[int, int],
    ) -> Dict[str, object]:
        """
        汇总前面所有同攻防半场的回合轨迹，输出给战术大脑的高密度数学特征与心理状态表。
        """
        same_half_rounds = [r for r in rounds if r.meta.ally_side == current_ally_side]
        if not same_half_rounds:
            same_half_rounds = rounds

        enemy_is_defender = (current_ally_side == "进攻")
        enemy_agents = sorted({
            o.agent
            for r in same_half_rounds
            for o in r.observations
            if o.team == "enemy"
        })

        # 1. 对手个体习惯表（时空概率场 + 行为熵 + 前压 + 速率）
        opponent_profiles: List[Dict[str, object]] = []
        for agent in enemy_agents:
            early_pts = np.array(
                [
                    [o.x, o.y]
                    for r in same_half_rounds
                    for o in r.observations
                    if o.team == "enemy" and o.agent == agent and o.alive and o.t <= 22.0
                ],
                dtype=np.float64,
            )
            mid_pts = np.array(
                [
                    [o.x, o.y]
                    for r in same_half_rounds
                    for o in r.observations
                    if o.team == "enemy" and o.agent == agent and o.alive and 22.0 < o.t <= 60.0
                ],
                dtype=np.float64,
            )

            early_kde = self._compute_kde(early_pts)
            mid_kde = self._compute_kde(mid_pts)

            early_entropy = self._normalized_entropy(early_kde)
            ex, ey, e_conf = self._peak_coord(early_kde)
            mx, my, m_conf = self._peak_coord(mid_kde)
            avg_speed, avg_aggr = self._compute_agent_kinematics(
                same_half_rounds, agent, enemy_is_defender
            )

            # 统计最近两回合该对手是否连续阵亡（辅助判断心态/是否上头或变保守）
            recent_deaths = sum(
                r.meta.enemy_deaths_by_agent.get(agent, 0) for r in rounds[-2:]
            )

            predictability = (
                "极固定(易针对)" if early_entropy < 0.22
                else ("较稳定" if early_entropy < 0.40 else "多变")
            )

            profile: Dict[str, object] = {
                "agent": agent,
                "early_behavior_entropy": round(early_entropy, 3),
                "predictability": predictability,
                "early_hotspot_norm": [round(ex, 2), round(ey, 2)],
                "early_hotspot_callout": self.translator.translate(ex, ey) if len(early_pts) > 0 else "观测不足",
                "early_hotspot_mass": round(e_conf, 2),
                "mid_hotspot_callout": self.translator.translate(mx, my) if len(mid_pts) > 0 else "观测不足",
                "mid_hotspot_mass": round(m_conf, 2),
                "early_aggression_index": round(avg_aggr, 2),
                "avg_move_speed": round(avg_speed, 3),
                "recent_2r_deaths": recent_deaths,
            }
            opponent_profiles.append(profile)

        # 按行为熵升序排列：最死板、最容易抓破绽的对手排最前面
        opponent_profiles.sort(key=lambda p: p["early_behavior_entropy"])

        # 2. 动态交互图双人绑定关系 + 敌方回防/拉扯速度剖析
        strong_pairs = self._compute_pairing_matrix(same_half_rounds, enemy_agents)
        rotation_profile = self._compute_enemy_rotation_profile(
            same_half_rounds, enemy_is_defender
        )

        # 3. 心理与连胜/连败动量指标
        ally_streak = 0
        for r in reversed(rounds):
            if r.meta.ally_won:
                if ally_streak >= 0:
                    ally_streak += 1
                else:
                    break
            else:
                if ally_streak <= 0:
                    ally_streak -= 1
                else:
                    break

        enemy_streak = -ally_streak
        psych_signals: List[str] = []
        if enemy_streak <= -2:
            psych_signals.append(f"对手已连败{abs(enemy_streak)}回合，心态可能急躁，易赌点前压或抱团强冲")
        elif enemy_streak >= 2:
            psych_signals.append(f"对手已连胜{enemy_streak}回合，大概率延续上一把成功的防守/进攻惯性")
        if max(current_score) >= 11:
            psych_signals.append("进入赛点高压回合，对手可能偏保守保点或极端赌招")

        # 4. 低置信度语音线索（仅保留最近 2 回合，明确标注不可完全轻信）
        recent_voice = []
        for r in rounds[-2:]:
            for note in r.meta.voice_notes_low_conf:
                recent_voice.append(f"R{r.meta.round_num}: {note}")

        return {
            "rounds_analyzed": len(same_half_rounds),
            "current_ally_side": current_ally_side,
            "current_score": f"{current_score[0]}:{current_score[1]}",
            "enemy_streak": enemy_streak,
            "psychology_signals": psych_signals,
            "opponent_habit_profiles": opponent_profiles,
            "enemy_strong_pairs": strong_pairs,
            "enemy_rotation_profile": rotation_profile,
            "low_confidence_voice_clues": recent_voice,
        }
