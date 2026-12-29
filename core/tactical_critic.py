"""
确定性“反云玩家”战术质检器 (Tactical Critic / Validator)

毫秒级校验 LLM 生成的 (thesis, voice_call) 是否触犯无畏契约资深玩家红线：
1. 技能物理机制误用（如“猎枭开大封路/封A大”）
2. 哨位单人高危送死（如“零/保安/奇乐 独自/单人 清车库/排车库道具”）
3. 隐世修所地形荒谬（如“静步过A厅抓前压”“在A厅架前压”）
4. 经济交火距离违背（如我方 ECO 短枪局却让全员 A大/C大 远距离对架）
5. 格式与术语泄漏（超长、出现坐标/熵值/Markdown）
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class CriticResult:
    passed: bool
    violations: List[str] = field(default_factory=list)


class TacticalCritic:
    """无畏契约隐世修所硬规则质检器。"""

    # 1. 绝对禁止的技能机制误用正则
    SKILL_MISUSE_PATTERNS = [
        (r"猎枭.{0,8}(开大|大招|狂猎).{0,6}封", "技能机制错误：猎枭大招是三发穿墙激光，不能用来‘封路/封点/封A大’"),
        (r"(开大|大招).{0,4}封.{0,4}(A大|C大|中路|车库|点).{0,8}猎枭", "技能机制错误：猎枭大招无封路功能"),
        (r"奇乐.{0,8}(开大|大招).{0,6}(穿墙|秒杀|远距离打人)", "技能机制错误：奇乐大招是范围束缚清点，不能穿墙秒杀"),
    ]

    # 2. 绝对禁止的哨位单人高危送死分工
    SOLO_SENTINEL_PATTERNS = [
        (r"(零|保安|奇乐).{0,6}(独自|单独|单人|一个人).{0,8}(排|清|冲|抢|顶).{0,6}(车库|A短|中路)", "职责错误：严禁派哨位（零/奇乐）单人进车库/A短硬排道具或强清"),
        (r"(独自|单独|单人|一个人).{0,6}(排|清).{0,6}车库.{0,8}(零|保安|奇乐)", "职责错误：严禁派哨位单人排车库道具"),
        (r"(零|保安|奇乐)去?(排|清)车库", "风险过高：不要派零/奇乐单人去排/清车库，必须先锋探信息或双人配合"),
    ]

    # 3. 隐世修所地形与交火线常识错误
    MAP_TOPOLOGY_PATTERNS = [
        (r"静步过A厅", "地形常识错误：A厅是进攻方后场集结区，不存在‘静步过A厅抓前压’"),
        (r"在A厅(架|抓|等).{0,6}前压", "地形常识错误：防守方极少前压进A厅，抓前压应在A大口/A短口"),
        (r"在C厅(架|抓|等).{0,6}前压", "地形常识错误：防守方极少前压进C厅，抓前压应在C大前点"),
        (r"(中路.{0,6}夹C|车库配中路.{0,4}夹C|中路配车库.{0,4}夹C)", "地形连通错误：中路窗口通向B点不通C点！夹C只能是‘车库配C大’，夹B才是‘车库配中路’"),
        (r"(C大.{0,6}夹A|A大.{0,6}夹C)", "地形连通错误：A大与C大位于地图两端无法直接夹击同一包点"),
    ]

    # 4. 禁止泄露给语音播报的数学/代码术语
    JARGON_PATTERNS = [
        (r"(熵|entropy|KDE|归一化|绑定系数|0\.\d{2}|```|\*\*|##)", "格式违规：语音口令中泄漏了数学/Markdown术语"),
    ]

    def validate(
        self,
        thesis: str,
        voice_call: str,
        ally_side: str,
        econ_posture: str,
    ) -> CriticResult:
        violations: List[str] = []
        combined = f"{thesis} {voice_call}"

        if not thesis or len(thesis.strip()) < 6:
            violations.append("缺少明确的总思路因果(thesis)")

        if len(voice_call) < 35:
            violations.append(f"口令过短({len(voice_call)}字)，缺少清晰分工或条件分支")
        elif len(voice_call) > 115:
            violations.append(f"口令过长({len(voice_call)}字)，超过 10~12 秒实战播报上限")

        for pat, msg in (
            self.SKILL_MISUSE_PATTERNS
            + self.SOLO_SENTINEL_PATTERNS
            + self.MAP_TOPOLOGY_PATTERNS
        ):
            if re.search(pat, combined):
                violations.append(msg)

        for pat, msg in self.JARGON_PATTERNS:
            if re.search(pat, voice_call):
                violations.append(msg)

        # 经济交火距离一致性检验（排除‘别去/不要去A大对架’这类否定提醒）
        if ally_side == "进攻" and "经济劣势" in econ_posture:
            if re.search(r"(?<!别去)(?<!不要去)(?<!不去)(?<!别打)(平推A大|远距离打A大|A大对架|C大对架)", voice_call) and not re.search(r"(假打|Fake|fake|骗|别去A大|别去C大)", voice_call):
                violations.append("经济逻辑违背：我方短枪/ECO经济劣势时严禁正面远距离平推A大/C大对架，必须拉近交火距离或Fake后Rush近点")

        # 攻防术语合理性校验
        if ally_side == "进攻" and re.search(r"(直接|立刻|就).{0,4}回防抓侧身", voice_call):
            violations.append("术语不地道：我方是进攻方，偷侧身/摸背不能叫‘回防’")
        if ally_side == "防守" and re.search(r"(对面|对手).{0,6}回防快", combined):
            violations.append("攻防角色串台：我方是防守方，对手是进攻方，应说‘对面转点快/爱打假打’，不能说‘对面回防快’")

        # 检查是否包含条件分支词（职业 IGL 指令要求有 Plan B 应对）
        if not re.search(r"(如果|要是|只要|若|没人的话|有人就|交大就|不压就|否则)", voice_call):
            violations.append("缺少实战条件分支（例如‘如果对面…我们就…’或‘只要…立刻…’）")

        return CriticResult(passed=(len(violations) == 0), violations=violations)
