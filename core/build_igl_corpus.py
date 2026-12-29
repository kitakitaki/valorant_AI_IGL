"""
B 阶段核心工具：职业指挥 / 教练复盘语料三元组蒸馏与微调数据集生成器

功能：
1. 读取任意职业复盘字幕/解说文稿 (.txt / .srt / .vtt)，调用 DeepSeek V4.1 批量提炼
   高纯度隐世修所 (Haven) 职业 IGL 决策三元组：(局面特征 -> 总思路因果 thesis -> 极简语音口令 voice_call)。
2. 每条抽取结果自动过 TacticalCritic（反云玩家硬红线质检），过滤低质量或机制错误样本，
   合格样本自动去重合并进 knowledge/haven_igl_triplets.json。
3. 支持 --export-sft 将高质量三元组导出为标准 ChatML/OpenAI SFT 微调格式 (data/sft_haven_igl.jsonl)，
   供后续 Qwen/Llama LoRA 或云端微调直接使用。

用法示例:
  1) 从复盘字幕提炼三元组并入库:
     python core/build_igl_corpus.py --input data/raw_reviews/sliggy_haven.srt
  2) 导出当前三元组库为微调 JSONL:
     python core/build_igl_corpus.py --export-sft
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Dict, List

from core.tactical_critic import TacticalCritic

BASE_DIR = Path(__file__).resolve().parent.parent
TRIPLETS_PATH = BASE_DIR / "knowledge" / "haven_igl_triplets.json"
SFT_OUT_PATH = BASE_DIR / "data" / "sft_haven_igl.jsonl"


def clean_subtitle_text(raw: str) -> str:
    """清理 .srt / .vtt 时间轴与序号，保留纯解说文本。"""
    text = re.sub(r"WEBVTT.*?\n", "", raw)
    text = re.sub(r"\d{2}:\d{2}:\d{2}[,\.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,\.]\d{3}", " ", text)
    text = re.sub(r"^\d+\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def distill_triplets_from_text(
    text: str,
    source_name: str,
    model_name: str = "deepseek-v4-pro",
) -> List[Dict[str, object]]:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("请先配置环境变量 DEEPSEEK_API_KEY")

    sys_prompt = (
        "你是《无畏契约》职业赛复盘数据标注专家，负责把职业教练/IGL复盘字幕清洗为隐世修所(Haven)高质量决策三元组。\n"
        "请只提取其中真正包含【明确宏观总思路因果】的战术案例（如利用快回防Fake A夹B、短枪拉近距离Fake A Rush B、骗奇乐大招转点、反清车库等）。\n"
        "严格输出 JSON 对象 {\"items\": [...]}，每条必须包含:\n"
        "- id: 英文下划线唯一标识\n"
        "- side: '进攻' 或 '防守'\n"
        "- tags: 3~6个关键标签（从 长枪局/经济劣势/短枪/ECO/长枪打ECO/拉近距离/拉远距离/回防极快/回防偏慢/大狙/高频前压/低熵/双人绑定/敌方有大招/我方有大招/对手连败急躁/赛点/高频多路拉扯/防守 中选用）\n"
        "- situation: 触发该战术的客观局面条件\n"
        "- thesis: 不超过28字的一句话因果总思路\n"
        "- voice_call: 55~95字、按英雄名分工、带清晰条件分支（如果/只要…就…）的简短五排中文语音口令（严禁技能误用、严禁哨位单清车库、严禁A厅抓前压）\n"
        "- source: 来源名称"
    )

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"来源：{source_name}\n\n复盘文本：\n{text[:12000]}"},
        ],
        "thinking": {"type": "disabled"},
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "max_tokens": 2500,
    }

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with opener.open(req, timeout=45) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    return parsed.get("items", [])


def export_sft_jsonl(triplets_path: Path = TRIPLETS_PATH, out_path: Path = SFT_OUT_PATH) -> int:
    """将全部通过质检的职业三元组导出为标准 ChatML/OpenAI SFT 微调 JSONL。"""
    items: List[Dict[str, object]] = json.loads(triplets_path.read_text(encoding="utf-8"))
    critic = TacticalCritic()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sys_msg = (
        "你是《无畏契约》隐世修所(Haven)职业五排语音战术指挥(IGL)。"
        "根据当前全局信息，严格输出 JSON：先给出一句核心因果总思路 thesis，再给出 55~95 字按英雄名分工且带条件分支的口语指令 voice_call。"
    )

    kept = 0
    lines: List[str] = []
    for item in items:
        side = str(item.get("side", "进攻"))
        tags = item.get("tags", [])
        econ_posture = "经济劣势" if any(t in tags for t in ("经济劣势", "ECO", "短枪", "半起")) else "均势"
        res = critic.validate(str(item.get("thesis", "")), str(item.get("voice_call", "")), side, econ_posture)
        if not res.passed:
            continue
        user_msg = (
            f"地图：隐世修所(Haven)\n阵营：{side}\n关键特征标签：{', '.join(tags)}\n"
            f"局面状态：{item.get('situation')}\n请给出总思路因果(thesis)与五排语音指令(voice_call)。"
        )
        asst_msg = json.dumps(
            {"thesis": item.get("thesis"), "voice_call": item.get("voice_call")},
            ensure_ascii=False,
        )
        record = {
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": asst_msg},
            ]
        }
        lines.append(json.dumps(record, ensure_ascii=False))
        kept += 1

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="职业 IGL 复盘三元组蒸馏与 SFT 数据集导出工具")
    parser.add_argument("--input", type=Path, default=None, help="职业复盘字幕或文稿路径 (.srt/.vtt/.txt)")
    parser.add_argument("--source", type=str, default="", help="来源标注名称")
    parser.add_argument("--model", type=str, default="deepseek-v4-pro", help="用于蒸馏清洗的模型")
    parser.add_argument("--export-sft", action="store_true", help="导出高质量三元组为 SFT JSONL 微调文件")
    args = parser.parse_args()

    if args.input:
        raw = args.input.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_subtitle_text(raw)
        extracted = distill_triplets_from_text(cleaned, args.source or args.input.stem, model_name=args.model)

        existing = json.loads(TRIPLETS_PATH.read_text(encoding="utf-8"))
        existing_ids = {x.get("id") for x in existing}
        critic = TacticalCritic()
        added = 0
        for item in extracted:
            side = str(item.get("side", "进攻"))
            tags = item.get("tags", [])
            posture = "经济劣势" if any(t in tags for t in ("经济劣势", "ECO", "短枪")) else "均势"
            check = critic.validate(str(item.get("thesis", "")), str(item.get("voice_call", "")), side, posture)
            if check.passed and item.get("id") not in existing_ids:
                existing.append(item)
                existing_ids.add(item.get("id"))
                added += 1
        TRIPLETS_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"从 {args.input.name} 蒸馏出 {len(extracted)} 条，通过质检入库 {added} 条 -> {TRIPLETS_PATH}")

    if args.export_sft:
        n = export_sft_jsonl()
        print(f"已导出 {n} 条通过质检的职业 IGL 三元组微调样本 -> {SFT_OUT_PATH}")


if __name__ == "__main__":
    main()
