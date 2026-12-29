"""
隐世修所云端战术大脑 v2（两步总思路因果架构 + 职业三元组特征检索 + 自动规则质检）

核心升级（2026-12-28）：
1. 强制两步结构化输出：先锁死唯一一句【总思路因果 thesis】（如“我方短枪拉近距离→Fake A后Rush B”），
   再围绕该总思路生成 55~95 字极简五排口语分工（voice_call），彻底根治“拼凑技能词、没有总思路”的问题。
2. 特征感知职业 IGL 三元组检索：按攻防阵营、经济交火距离、敌方回防速度、大招、低熵前压、心理动量精准召回 Top-3 职业案例。
3. 毫秒级反云玩家质检（TacticalCritic）：自动拦截技能误用、哨位单清车库、A厅抓前压等硬伤，必要时触发 1 次极速自纠。
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from core.math_engine import SpatiotemporalMathEngine
from core.tactical_critic import CriticResult, TacticalCritic


@dataclass
class CurrentRoundState:
    """准备阶段按 Tab 截取到的当前回合硬数据。"""
    round_num: int
    ally_side: str                 # "进攻" 或 "防守"
    ally_agents: List[str]
    enemy_agents: List[str]
    ally_econ_summary: str         # 如 "全员长枪" / "没钱半起短枪" / "ECO"
    enemy_econ_summary: str        # 如 "对手长枪局，捷风大狙经济够" / "对手强起"
    ally_ults_ready: List[str]
    enemy_ults_ready: List[str]


@dataclass
class TacticalDecision:
    thesis: str
    voice_call: str
    elapsed_sec: float
    mode: str
    retrieved_ids: List[str] = field(default_factory=list)
    critic_passed: bool = True
    critic_violations: List[str] = field(default_factory=list)
    retried: bool = False


class TacticalBrain:
    def __init__(
        self,
        agents_path: Path,
        playbook_path: Path,
        provider: str = "auto",
        model_name: str = "deepseek-flash",
        thinking_level: str = "low",
        base_url: Optional[str] = None,
        enable_thinking: bool = False,
    ):
        self.agents_db: Dict[str, Dict[str, str]] = json.loads(
            agents_path.read_text(encoding="utf-8")
        )
        triplets_path = agents_path.parent / "haven_igl_triplets.json"
        if triplets_path.exists():
            self.triplets: List[Dict[str, object]] = json.loads(
                triplets_path.read_text(encoding="utf-8")
            )
        else:
            self.triplets = json.loads(playbook_path.read_text(encoding="utf-8"))

        rules_path = agents_path.parent / "haven_rules.json"
        self.map_rules: List[str] = (
            json.loads(rules_path.read_text(encoding="utf-8")).get("topology_and_engagement_rules", [])
            if rules_path.exists()
            else []
        )
        self.critic = TacticalCritic()
        self.provider = provider
        self.model_name = model_name
        self.thinking_level = thinking_level
        self.enable_thinking = enable_thinking
        self.base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/")

    def _select_agent_cards(self, agents: List[str]) -> Dict[str, Dict[str, str]]:
        return {a: self.agents_db[a] for a in agents if a in self.agents_db}

    def _retrieve_triplets(
        self,
        current: CurrentRoundState,
        math_report: Dict[str, object],
        econ_rule: Dict[str, str],
        top_k: int = 3,
    ) -> List[Dict[str, object]]:
        """
        基于当前局面显式特征（攻防、经济交火距离、敌方回防速度、大招、低熵前压、连败心理）
        精准打分召回最匹配的职业 IGL 决策三元组。
        """
        active_signals: List[str] = [current.ally_side]
        posture = econ_rule["econ_posture"]

        if "经济劣势" in posture:
            active_signals.extend(["经济劣势", "短枪", "ECO", "半起", "拉近距离", "赌点"])
        elif "打对手经济局" in posture:
            active_signals.extend(["长枪打ECO", "拉远距离", "防短喷", "防Rush"])
        elif "大狙" in posture:
            active_signals.extend(["长枪局", "大狙"])
        else:
            active_signals.append("长枪局")

        if "奖励" in current.ally_econ_summary:
            active_signals.extend(["奖励局", "冲锋枪", "换枪"])

        rot = math_report.get("enemy_rotation_profile", {})
        rot_text = str(rot.get("speed_label") or rot.get("judgment") or "")
        if "回防极快" in rot_text or "过度协防" in rot_text:
            active_signals.extend(["回防极快", "吃假打", "夹B", "Rush B"])
        elif "偏慢" in rot_text or "死守" in rot_text:
            active_signals.extend(["回防偏慢", "死守不轻动"])
        if "多路拉扯" in rot_text or "假打" in rot_text:
            active_signals.extend(["高频多路拉扯", "反假打"])

        profiles = math_report.get("opponent_habit_profiles", [])
        if any(p.get("early_aggression_index", 0) >= 0.60 and p.get("early_behavior_entropy", 1) < 0.30 for p in profiles):
            active_signals.extend(["高频前压", "低熵"])

        if math_report.get("enemy_strong_pairs"):
            active_signals.extend(["双人绑定", "反清车库", "假压中路"])

        if any(u in ("奇乐", "铁臂", "蝰蛇") for u in current.enemy_ults_ready):
            active_signals.extend(["敌方有大招", "奇乐大招", "假打骗大"])
        if any(u in ("铁臂", "黑梦", "雷兹") for u in current.ally_ults_ready):
            active_signals.extend(["我方有大招", "强破点", "铁臂大招"])

        psych = " ".join(math_report.get("psychology_signals", []))
        if "连败" in psych:
            active_signals.append("对手连败急躁")
        if "赛点" in psych:
            active_signals.append("赛点")

        scored: List[Tuple[int, Dict[str, object]]] = []
        for item in self.triplets:
            if item.get("side") != current.ally_side:
                continue
            tags = item.get("tags", [])
            score = sum(3 if t in active_signals else 0 for t in tags)
            if "经济劣势" in posture and ("经济劣势" in tags or "拉近距离" in tags):
                score += 8
            if "打对手经济局" in posture and "长枪打ECO" in tags:
                score += 8
            scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def build_prompts(
        self,
        current: CurrentRoundState,
        math_report: Dict[str, object],
        correction_feedback: Optional[List[str]] = None,
    ) -> Tuple[str, str, List[str], Dict[str, str]]:
        econ_rule = SpatiotemporalMathEngine.infer_engagement_distance_rule(
            current.ally_side,
            current.ally_econ_summary,
            current.enemy_econ_summary,
        )
        matched_triplets = self._retrieve_triplets(current, math_report, econ_rule, top_k=3)
        retrieved_ids = [str(t.get("id", "")) for t in matched_triplets]

        system_prompt = (
            "你是《无畏契约》隐世修所（Haven）顶级职业战术指挥（IGL），负责五排准备阶段的语音指挥。\n"
            "你必须像真正的一线职业 IGL 一样思考：先抓出本回合唯一最核心的因果总思路，再让全队分工100%服务于这个总思路，绝不东拼西凑技能词！\n\n"
            "【总思路决策优先级（由高到低）】\n"
            "1. 经济与交火距离原则：短枪/ECO/半起必须强制拉近交火距离（如 Fake A 后 Rush B 或车库近点换枪）；长枪打 ECO 必须拉远距离防近点短喷。\n"
            "2. 对手回防速度与假打收益：对手回防极快→借力打力 Fake 一边抽空另一边（如 Fake A 夹 B/转 C）；对手死守不轻动→别单人假打，改用局部多打少重道具控车库夹击。\n"
            "3. 低熵致命破绽与大招交换：抓高频前压者（在合理交火口架死）、逼退大狙、或假打骗掉奇乐/铁臂大招后转打真空点。\n"
            "4. 心理博弈：利用连败急躁设伏、连胜惯性反制、赛点慢默认耗道具。\n\n"
            "【铁律：严格输出 JSON，包含且仅包含两个字段】\n"
            "{\n"
            "  \"thesis\": \"不超过28字的一句话因果总思路（例如：我方短枪需拉近距离且对面回防快→Fake A骗走人后抱团Rush B）\",\n"
            "  \"voice_call\": \"55~95字可直接播报到队内语音的中文口语指令。开头半句自然点出总思路（如‘对面回防快，这把Fake A夹B’或‘我们短枪拉近距离，Fake A Rush B’），接着按【英雄名】简洁分工，结尾必须带清晰条件分支（如果/只要…就…）。禁止任何坐标/熵值/Markdown/序号！\"\n"
            "}\n\n"
            "【绝不可触犯的实战硬红线】\n"
            "- 严禁编造技能机制（如猎枭大招是穿墙激光，绝不可说‘猎枭开大封路/封A大’）；\n"
            "- 严禁派哨位（零/奇乐）单人进车库/A短硬排道具或当首冲突破手；\n"
            "- 严禁在进攻后场 A厅/C厅 瞎架前压，抓前压只能在 A大口/A短口/车库门外/C大前点。"
        )

        payload = {
            "当前回合硬数据(Tab)": {
                "地图": "隐世修所(Haven)",
                "回合": current.round_num,
                "我方阵营": current.ally_side,
                "我方阵容": current.ally_agents,
                "敌方阵容": current.enemy_agents,
                "我方经济": current.ally_econ_summary,
                "敌方经济": current.enemy_econ_summary,
                "经济交火距离硬法则": econ_rule,
                "我方可用大招": current.ally_ults_ready,
                "敌方可用大招": current.enemy_ults_ready,
            },
            "全局历史数学建模(高频小地图+回防速度+心理动量)": math_report,
            "当前双方英雄机制卡": {
                "我方": self._select_agent_cards(current.ally_agents),
                "敌方": self._select_agent_cards(current.enemy_agents),
            },
            "隐世修所地图常识与硬红线": self.map_rules,
            "职业IGL高匹配决策三元组参考": [
                {
                    "局面": t.get("situation"),
                    "总思路因果": t.get("thesis"),
                    "示范口令": t.get("voice_call"),
                }
                for t in matched_triplets
            ],
        }

        user_prompt = (
            "请先归纳唯一一条最狠的【总思路因果 thesis】，再围绕它输出 55~95 字极简五排语音口令 `voice_call`。\n"
            "严格返回纯 JSON 对象，不要代码块包裹：\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
        )
        if correction_feedback:
            user_prompt += (
                "\n\n【紧急纠偏：你上一版输出触发了以下资深玩家硬伤，请立刻彻底修正并重新输出合法 JSON】\n- "
                + "\n- ".join(correction_feedback)
            )

        return system_prompt, user_prompt, retrieved_ids, econ_rule

    @staticmethod
    def _parse_json_response(raw: str) -> Tuple[str, str]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            obj = json.loads(cleaned)
            thesis = str(obj.get("thesis", "")).strip()
            call = str(obj.get("voice_call", "")).strip().replace("\n", "")
            return thesis, call
        except Exception:
            m_t = re.search(r'"thesis"\s*:\s*"([^"]+)"', cleaned)
            m_c = re.search(r'"voice_call"\s*:\s*"([^"]+)"', cleaned)
            if m_c:
                return (m_t.group(1) if m_t else "宏观博弈执行"), m_c.group(1).strip()
            return "直接口令", cleaned.replace("\n", "")

    def _call_deepseek_raw(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key: str,
    ) -> Tuple[Optional[str], float, str, Optional[str]]:
        candidate_models = []
        for m in [self.model_name, "deepseek-flash", "deepseek-v4-pro"]:
            if m and m not in candidate_models:
                candidate_models.append(m)

        url = f"{self.base_url}/chat/completions"
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if "api.deepseek.com" in self.base_url
            else urllib.request.build_opener()
        )
        last_err = None
        for model_id in candidate_models:
            payload: Dict[str, object] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "thinking": {"type": "enabled" if self.enable_thinking else "disabled"},
                "max_tokens": 1600 if self.enable_thinking else 340,
            }
            if not self.enable_thinking:
                payload["temperature"] = 0.2
                payload["response_format"] = {"type": "json_object"}

            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            try:
                t0 = time.perf_counter()
                with opener.open(req, timeout=45 if self.enable_thinking else 18) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                elapsed = time.perf_counter() - t0
                msg = body.get("choices", [{}])[0].get("message", {})
                text = (msg.get("content") or "").strip()
                if text:
                    tag = "thinking" if self.enable_thinking else "fast"
                    return text, elapsed, f"deepseek_api({model_id}:{tag})", None
                last_err = f"{model_id} -> 返回内容为空"
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="ignore")
                last_err = f"{model_id} -> HTTP {exc.code}: {err_body}"
            except Exception as exc:
                last_err = f"{model_id} -> {type(exc).__name__}: {exc}"
        return None, 0.01, "offline_fallback", last_err

    def _call_gemini_raw(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key: str,
    ) -> Tuple[Optional[str], float, str, Optional[str]]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        candidate_models = []
        for m in [
            self.model_name if "gemini" in self.model_name else "gemini-4-hydrogen",
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-2.5-flash",
        ]:
            if m and m not in candidate_models:
                candidate_models.append(m)

        last_err = None
        for model_id in candidate_models:
            try:
                t0 = time.perf_counter()
                config_kwargs: Dict[str, object] = {
                    "system_instruction": system_prompt,
                    "temperature": 0.2,
                    "max_output_tokens": 340,
                    "response_mime_type": "application/json",
                }
                if "neon" in model_id.lower():
                    try:
                        config_kwargs["thinking_config"] = types.ThinkingConfig(
                            thinking_level=self.thinking_level
                        )
                    except Exception:
                        pass
                resp = client.models.generate_content(
                    model=model_id,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                elapsed = time.perf_counter() - t0
                text = (resp.text or "").strip()
                if text:
                    return text, elapsed, f"gemini_api({model_id})", None
            except Exception as exc:
                last_err = f"{model_id} -> {type(exc).__name__}: {exc}"
        return None, 0.01, "offline_fallback", last_err

    def decide(
        self,
        current: CurrentRoundState,
        math_report: Dict[str, object],
        api_key: Optional[str] = None,
        allow_retry: bool = True,
    ) -> TacticalDecision:
        """
        完整两步式战术决策（总思路因果 -> 极简语音口令 -> 自动规则质检 -> 必要时1次纠偏）。
        """
        sys_p, user_p, retrieved_ids, econ_rule = self.build_prompts(current, math_report)
        ds_key = (api_key if self.provider in ("deepseek", "auto") else None) or os.environ.get("DEEPSEEK_API_KEY")
        gm_key = (api_key if self.provider in ("gemini", "auto") else None) or os.environ.get("GEMINI_API_KEY")

        use_ds = self.provider == "deepseek" or (self.provider == "auto" and bool(ds_key))
        use_gm = (not use_ds) and (self.provider == "gemini" or (self.provider == "auto" and bool(gm_key)))

        def _invoke(sp: str, up: str) -> Tuple[Optional[str], float, str, Optional[str]]:
            if use_ds and ds_key:
                return self._call_deepseek_raw(sp, up, ds_key)
            if use_gm and gm_key:
                return self._call_gemini_raw(sp, up, gm_key)
            return None, 0.0, "offline_fallback(未配置API Key)", None

        raw, elapsed, mode, err = _invoke(sys_p, user_p)
        if not raw:
            if err:
                print(f"[API 诊断详情] {err}")
            thesis, call = self._offline_heuristic_call(current, math_report, econ_rule)
            c_res = self.critic.validate(thesis, call, current.ally_side, econ_rule["econ_posture"])
            return TacticalDecision(
                thesis=thesis,
                voice_call=call,
                elapsed_sec=elapsed,
                mode=mode,
                retrieved_ids=retrieved_ids,
                critic_passed=c_res.passed,
                critic_violations=c_res.violations,
            )

        thesis, call = self._parse_json_response(raw)
        c_res: CriticResult = self.critic.validate(
            thesis, call, current.ally_side, econ_rule["econ_posture"]
        )
        retried = False

        if (not c_res.passed) and allow_retry:
            retried = True
            sp2, up2, _, _ = self.build_prompts(
                current, math_report, correction_feedback=c_res.violations
            )
            raw2, elapsed2, mode2, _ = _invoke(sp2, up2)
            elapsed += elapsed2
            if raw2:
                thesis, call = self._parse_json_response(raw2)
                mode = f"{mode2}+retry"
                c_res = self.critic.validate(
                    thesis, call, current.ally_side, econ_rule["econ_posture"]
                )

        return TacticalDecision(
            thesis=thesis,
            voice_call=call,
            elapsed_sec=elapsed,
            mode=mode,
            retrieved_ids=retrieved_ids,
            critic_passed=c_res.passed,
            critic_violations=c_res.violations,
            retried=retried,
        )

    def generate_call(
        self,
        current: CurrentRoundState,
        math_report: Dict[str, object],
        api_key: Optional[str] = None,
    ) -> Tuple[str, float, str]:
        dec = self.decide(current, math_report, api_key=api_key)
        return dec.voice_call, dec.elapsed_sec, dec.mode

    @staticmethod
    def _offline_heuristic_call(
        current: CurrentRoundState,
        math_report: Dict[str, object],
        econ_rule: Dict[str, str],
    ) -> Tuple[str, str]:
        ally_a = current.ally_agents[0] if len(current.ally_agents) > 0 else "决斗"
        ally_b = current.ally_agents[1] if len(current.ally_agents) > 1 else "先锋"
        if current.ally_side == "进攻" and "经济劣势" in econ_rule["econ_posture"]:
            return (
                "短枪必须拉近交火距离→Fake A骗走防守后抱团Rush B近点换枪",
                f"这把短枪拉近距离，直接Fake A Rush B。{ally_a}去A大响脚步假打，其余四人中路门外静步等；只要对面回防立刻全速冲B贴脸换枪，如果没人管A就偷侧身。",
            )
        return (
            "利用三包点拉扯假打A大，车库配中路双线夹B",
            f"这把打Fake A夹B，{ally_a}和{ally_b}去A大给技能假打吸回防，其余三人控中路和车库；只要对面回防交技能立刻夹B，如果A点空虚就原地转真打A。",
        )
