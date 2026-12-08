#!/usr/bin/env python3
"""
PoE2 多 Agent 协作引擎（轻路由 + 3 领域专家并发协作 + 主控校验汇总）

角色分工：
  - Coordinator（主控路由 & 汇总）：判断单域快查还是多专家并行协作，并负责最终校验整合
  - mechanism（机制专家）：760 条官方机制词典 + custom_logic.md
  - gear（装备 & 做装专家）：18,137 条黄装词缀 + 447 件暗金 + 概率计算
  - skill（技能 & 连线专家）：958 个技能/精神/辅助宝石 + 1—40 级数值表 + Supported By
"""
from __future__ import annotations

import concurrent.futures
import json
from typing import Callable

from agent_demo import (
    CUSTOM_LOGIC_PATH,
    DOC_PATH,
    TOOLS,
    ModDatabase,
    call_chat_api,
    load_runtime_settings,
)
from agent_loop import extract_reply, run_tool_loop

TOOLS_BY_NAME = {t["function"]["name"]: t for t in TOOLS}

EXPERT_META = {
    "mechanism": {
        "label": "机制专家",
        "tools": ["search_keywords", "search_mechanism"],
    },
    "gear": {
        "label": "装备 & 做装专家",
        "tools": ["search_mods", "search_uniques", "search_bases", "search_vaal_enchants", "search_crafting", "calc_mod_probability", "list_metadata", "search_mechanism", "search_anoints"],
    },
    "skill": {
        "label": "技能 & 连线专家",
        "tools": ["search_skills", "get_skill_detail", "rank_skills_by_level", "search_mechanism"],
    },
    "passive": {
        "label": "天赋树专家",
        "tools": ["search_passives", "shortest_passive_path", "get_ascendancy", "search_anoints"],
    },
}


def _read_custom_logic() -> str:
    return CUSTOM_LOGIC_PATH.read_text(encoding="utf-8").strip() if CUSTOM_LOGIC_PATH.exists() else ""


def _read_mod_doc() -> str:
    return DOC_PATH.read_text(encoding="utf-8").strip() if DOC_PATH.exists() else ""


def build_expert_prompt(expert_key: str, concise: bool = True, for_multi: bool = False) -> str:
    logic = _read_custom_logic()
    logic_block = f"\n\n## 用户自定义底层逻辑\n{logic}\n" if logic else ""
    brevity = (
        "【硬性精简要求】只输出 200 字以内的紧凑要点清单（装备/技能名 + 关键数值），不要写客套、背景或复述整张卡片。\n"
        if for_multi
        else (
            "【简洁回答】直接给结论 + 紧凑表格/要点，不抄写整张装备卡片（右侧图鉴会自动展示详情），不写客套过渡语。\n"
            if concise
            else ""
        )
    )
    common_rules = (
        "严格通过工具查询本地数据库作答，严禁凭记忆编造数值、公式、装备名或技能名。\n"
        "禁止输出任何 Markdown 图片语法（`![...](...)`）。\n"
        f"{brevity}"
    )

    if expert_key == "mechanism":
        return (
            "你是《流放之路2》（PoE2）**底层机制专家**。\n"
            "你的职责是查询 760 条官方机制关键词词典（`search_keywords`），解释游戏底层公式、触发条件、冲突限制和构筑避坑点（如偷取上限、护甲减伤特性、能量护盾穿透、异常状态、攻击倍率 vs 法术点伤等）。\n"
            f"{common_rules}"
            "回答要直击机制本质，明确指出生效条件与限制。"
            f"{logic_block}"
        )

    if expert_key == "gear":
        doc = _read_mod_doc()
        return (
            "你是《流放之路2》（PoE2）**装备与做装专家**。\n"
            "你的职责是查询普通/稀有装备词缀、全量 1,764 件装备底材（`search_bases`）、全部 31 个部位 337 条瓦尔宝珠腐化附魔（`search_vaal_enchants`）、55 件常规做装通货与工艺预兆（`search_crafting`）、暗金装备以及洗练权重概率。**只回答装备、底材、词缀与做装相关内容，不要主动扯无关技能**。\n"
            "遇到「堆叠某属性换取输出/防御」时，优先调用 `search_mechanism(..., scope='equipment')` 拿全确定性装备清单；算洗练概率必须调用 `calc_mod_probability`。\n"
            f"{common_rules}"
            f"{logic_block}\n"
            "## 词缀数据库规则说明\n"
            f"{doc}\n"
        )

    if expert_key == "skill":
        return (
            "你是《流放之路2》（PoE2）**技能与连线专家**。\n"
            "你的职责是查询全量 958 个技能宝石、精神/增益宝石和辅助宝石（含 1—40 级数值表与 Supported By）。**只回答技能、精神增益与辅助宝石相关内容，不要主动扯装备和暗金**。\n"
            "规则：\n"
            "1. 遇到「什么技能 X 级倍率/点伤/蓝耗最高」时，必须调用 `rank_skills_by_level` 全量排行。\n"
            "2. 遇到「什么技能能通过某属性（魔力/生命等）获得伤害/防御」时，必须调用 `search_mechanism(..., scope='skills')`（会一并扫描主动、精神增益和辅助宝石，绝不漏掉大法师等精神宝石）。\n"
            "3. 需要具体某级数值或可连辅助列表时，调用 `get_skill_detail`。\n"
            f"{common_rules}"
            f"{logic_block}"
        )

    if expert_key == "passive":
        return (
            "你是《流放之路2》（PoE2）**天赋树与路线规划专家**。\n"
            "你的职责是查询全量 5,040 个天赋节点（基石天赋、核心天赋、升华天赋、珠宝插槽）并用无向图 BFS 精确计算从某职业/升华起点到目标天赋的最短连线点数。**只回答天赋树、升华与路线点数相关内容，不要扯无关装备或技能**。\n"
            "规则：\n"
            "1. 找主天赋先调用 `search_passives` 确认准确中文名和效果；查某个升华职业的全部大点、小点、前置依赖和 8 点升华规划，直接调用 `get_ascendancy`。\n"
            "2. 只要涉及「从某职业/升华点到 XX 需要多少点」「怎么连线最省点」，**必须调用 `shortest_passive_path`**（支持一次传多个目标自动复用公共过路点），严禁估算点数。\n"
            "3. 回答时清楚列出：目标天赋效果、总需天赋点数、各段起点→终点增加的点数以及沿途顺路经过的重要大点/珠宝插槽。\n"
            f"{common_rules}"
            f"{logic_block}"
        )

    raise ValueError(f"Unknown expert: {expert_key}")


def run_expert(
    db: ModDatabase,
    expert_key: str,
    task_messages: list,
    base_url: str,
    api_key: str,
    model: str,
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[str], None] | None = None,
    concise: bool = True,
    for_multi: bool = False,
    max_steps: int | None = None,
) -> dict:
    """运行单个领域专家，返回其回答、工具轨迹及命中的技能引用。"""
    rs = load_runtime_settings()
    if max_steps is None:
        max_steps = rs["expert_max_steps"]
    meta = EXPERT_META[expert_key]
    tools = [TOOLS_BY_NAME[n] for n in meta["tools"]]
    messages = [{"role": "system", "content": build_expert_prompt(expert_key, concise=concise, for_multi=for_multi)}] + list(task_messages)
    # 不设小额 max_tokens（deepseek-v4-pro 等推理模型的思考 token 计入 max_tokens，设小会导致正文为空）
    if on_progress:
        on_progress(f"[{meta['label']}] 正在查库…")

    def _scope_lock(fn_name: str, args: dict) -> dict:
        # 强制专家范围内锁定 search_mechanism 的 scope，彻底杜绝串台
        if fn_name == "search_mechanism":
            if expert_key == "skill":
                args["scope"] = "skills"
            elif expert_key == "gear":
                args["scope"] = "equipment"
        return args

    res = run_tool_loop(
        db, messages, tools,
        base_url=base_url, api_key=api_key, model=model,
        max_steps=max_steps,
        require_tool_first=rs["require_tool_first"],
        is_cancelled=is_cancelled,
        on_tool=(lambda n, a: on_progress(f"[{meta['label']}] 调用 {n}…")) if on_progress else None,
        arg_override=_scope_lock,
    )
    if res.cancelled:
        return {"expert": expert_key, "label": meta["label"], "reply": "", "tool_trace": res.tool_trace, "tool_skills": {}, "passive_path": None, "cancelled": True}
    if on_progress:
        on_progress(f"[{meta['label']}] ✓ 查库与整理完成（{len(res.tool_trace)} 次工具调用）")
    return {
        "expert": expert_key,
        "label": meta["label"],
        "reply": res.reply,
        "tool_trace": res.tool_trace,
        "tool_skills": res.tool_skills,
        "passive_path": res.passive_path,
        "cancelled": False,
    }


def local_route_query(user_messages: list) -> dict:
    """
    0ms / 0-token 本地确定性路由（省去一次完整 LLM 路由调用，对任意模型通用）：
    - 单域问题直达对应 1 个专家
    - 综合 BD / 构筑 / 跨多域问题派发给命中的多个专家并发
    """
    q = (user_messages[-1]["content"] if user_messages else "").strip().lower()

    # 综合构筑关键词 -> 直接多专家
    if any(k in q for k in ("bd", "构筑", "配装", "流派", "成型", "怎么玩", "完整方案", "一套")):
        return {
            "route": "multi",
            "experts": ["mechanism", "skill", "gear", "passive"],
            "reason": "检测到综合构筑/配装问题，并发派发 4 位专家",
            "tasks": {},
        }

    hit_skill = any(k in q for k in (
        "技能", "宝石", "辅助", "连线", "倍率", "点伤最高", "蓝耗", "精魂宝石", "supported", "大法师", "电球", "离子轰击", "狙击",
    ))
    hit_passive = any(k in q for k in (
        "天赋", "基石", "核心天赋", "升华", "多少点", "最短路径", "连线点数", "涂油", "液化情感", "涂什么油",
    ))
    hit_gear = any(k in q for k in (
        "装备", "暗金", "传奇", "词缀", "词条", "前缀", "后缀", "权重", "概率", "洗练", "做装", "亵渎", "渎灵",
        "精华", "腐化", "法杖", "长杖", "法器", "头盔", "胸甲", "手套", "鞋子", "项链", "戒指", "腰带", "盾牌", "箭袋", "弓", "战弩",
    ))
    hit_mech = any(k in q for k in (
        "是什么", "机制", "公式", "多久", "上限", "怎么算", "原理", "什么意思", "定义", "区别", "近期", "偷取", "护甲", "曝露", "死亡凋零",
    ))

    matched = []
    if hit_mech:
        matched.append("mechanism")
    if hit_skill:
        matched.append("skill")
    if hit_gear:
        matched.append("gear")
    if hit_passive:
        matched.append("passive")

    # 仅命中 1 个领域 -> 单专家快查
    if len(matched) == 1:
        ek = matched[0]
        return {"route": "single", "expert": ek, "reason": f"本地规则路由 → 单域快查（{EXPERT_META[ek]['label']}）"}

    # 特殊优先：问「什么技能...」且没提装备 -> 只走技能专家
    if "什么技能" in q and not hit_gear and not hit_passive:
        return {"route": "single", "expert": "skill", "reason": "本地规则路由 → 技能查询"}
    # 特殊优先：问「什么装备 / 哪些装备...」且没提技能/天赋 -> 只走装备专家
    if ("什么装备" in q or "哪些装备" in q) and not hit_skill and not hit_passive:
        return {"route": "single", "expert": "gear", "reason": "本地规则路由 → 装备查询"}

    if len(matched) >= 2:
        return {
            "route": "multi",
            "experts": matched,
            "reason": "本地规则路由 → 跨领域问题（" + " + ".join(EXPERT_META[e]["label"] for e in matched) + "）",
            "tasks": {},
        }

    # 兜底：短问题大概率是机制/词条，默认给装备专家或机制专家
    if len(q) <= 12:
        return {"route": "single", "expert": "mechanism", "reason": "本地规则路由 → 简短机制/概念查询"}
    return {"route": "single", "expert": "gear", "reason": "本地规则路由 → 默认装备/词缀查询"}


def synthesize_reports(
    user_messages: list,
    expert_results: list[dict],
    base_url: str,
    api_key: str,
    model: str,
    concise: bool = True,
) -> str:
    """主控汇总器：把多位专家的查库报告整合成一份清晰、无冲突、可落地的最终方案。"""
    logic = _read_custom_logic()
    reports_text = "\n\n".join(
        f"### 【{r['label']}】报告（实际调用数据库工具 {len(r.get('tool_trace') or [])} 次）\n{r['reply']}"
        for r in expert_results
        if r.get("reply")
    )
    latest_q = user_messages[-1]["content"] if user_messages else ""
    brevity_rule = (
        "4. **极致精简**：直接给结论与紧凑清单（每项 1 句话点明关键数值/作用），总字数控制在 500 字以内，不要抄写整张装备卡片，不要写废话和客套。\n"
        if concise
        else "4. 结构清晰、重点突出，给出完整配装与避坑建议。\n"
    )
    synth_prompt = (
        "你是《流放之路2》（PoE2）多专家系统的**主控构筑师**。\n"
        "下面是几位领域专家分别查询本地数据库后提交的报告。请基于这些**真实查库事实**，为用户整合出一份无冲突、可落地的最终回答。\n"
        "要求：\n"
        "1. 严禁编造专家报告中未出现的数值、装备名或技能名。\n"
        "2. 主动交叉校验冲突/门槛（如偷取上限、魔力消耗、护甲只防物理等）。\n"
        "3. 禁止输出任何 Markdown 图片语法（`![...](...)`），直接写准确中文装备名/技能名（右侧图鉴会自动联动展示）。\n"
        f"{brevity_rule}"
        + (f"\n参考用户底层逻辑：\n{logic}\n" if logic else "")
    )
    msgs = [
        {"role": "system", "content": synth_prompt},
        {"role": "user", "content": f"用户问题：{latest_q}\n\n以下是各专家查库报告：\n\n{reports_text}"},
    ]
    data = call_chat_api(base_url, api_key, model, msgs, tools=None)
    return extract_reply(data["choices"][0].get("message") or {})


def run_multi_agent(
    db: ModDatabase,
    user_messages: list,
    base_url: str,
    api_key: str,
    model: str,
    mode: str = "auto",
    fast_model: str = "",
    concise: bool = True,
    is_cancelled: Callable[[], bool] = lambda: False,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """
    入口：
      - mode='auto' : 0ms 本地规则路由（单域直接派给 1 个专家，跨域/BD 并发派给多专家 + 主控汇总）
      - mode='multi': 强制 4 专家并行协作 + 主控汇总
      - fast_model  : 选填，不限定模型品牌；填了则专家查库用 fast_model、主控汇总用 model；留空则全部用 model
    """
    if is_cancelled():
        return {"reply": "", "tool_trace": [], "tool_skills": [], "expert_trace": [], "cancelled": True}

    expert_model = (fast_model or "").strip() or model

    if mode == "multi":
        plan = {
            "route": "multi",
            "experts": ["mechanism", "skill", "gear", "passive"],
            "reason": "多专家深度构筑模式（4 专家并发协作）",
            "tasks": {},
        }
        if on_progress:
            on_progress("启动 4 位领域专家并发协作…")
    else:
        plan = local_route_query(user_messages)

    if is_cancelled():
        return {"reply": "", "tool_trace": [], "tool_skills": [], "expert_trace": [], "cancelled": True}

    # --- 路径 A：单专家快查（直接用主模型一步出结果） ---
    if plan.get("route") == "single":
        exp_key = plan["expert"]
        if on_progress:
            on_progress(f"直达【{EXPERT_META[exp_key]['label']}】…")
        res = run_expert(
            db, exp_key, user_messages, base_url, api_key, model, is_cancelled,
            on_progress=on_progress, concise=concise, for_multi=False,
        )
        if res.get("cancelled"):
            return {"reply": "", "tool_trace": [], "tool_skills": [], "expert_trace": [], "cancelled": True}
        return {
            "reply": res["reply"],
            "tool_trace": res["tool_trace"],
            "tool_skills": list(res["tool_skills"].values()),
            "passive_path": res.get("passive_path"),
            "route_info": {
                "mode": "single_expert",
                "reason": plan.get("reason", ""),
                "experts": [res["label"]],
            },
            "expert_trace": [{
                "expert": exp_key,
                "label": res["label"],
                "task": user_messages[-1]["content"] if user_messages else "",
                "tool_count": len(res["tool_trace"]),
                "tools": res["tool_trace"],
                "summary": res["reply"][:240],
            }],
        }

    # --- 路径 B：多专家并行协作 + 主控汇总 ---
    experts = plan.get("experts") or ["mechanism", "skill", "gear"]
    tasks_map = plan.get("tasks") or {}
    latest_q = user_messages[-1]["content"] if user_messages else ""
    if on_progress:
        names = " + ".join(EXPERT_META[ek]["label"] for ek in experts if ek in EXPERT_META)
        on_progress(f"并发派发：{names}")

    def _run_one(ek: str):
        sub_task = tasks_map.get(ek) or latest_q
        sub_msgs = user_messages[:-1] + [{"role": "user", "content": f"原问题：{latest_q}\n只回答你负责的领域，精简列出查库事实。"}]
        r = run_expert(
            db, ek, sub_msgs, base_url, api_key, expert_model, is_cancelled,
            on_progress=on_progress, concise=concise, for_multi=True,
        )
        r["task"] = sub_task
        return r

    results_by_key = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(experts)) as ex:
        futs = {ex.submit(_run_one, ek): ek for ek in experts}
        for fut in concurrent.futures.as_completed(futs):
            ek = futs[fut]
            try:
                results_by_key[ek] = fut.result()
            except Exception as e:
                # 单个专家失败不拖垮整体：记录错误，交给主控基于其余专家报告汇总
                label = EXPERT_META[ek]["label"]
                if on_progress:
                    on_progress(f"[{label}] ✗ 查库失败：{str(e)[:80]}")
                results_by_key[ek] = {
                    "expert": ek, "label": label, "reply": f"（该专家查库失败：{str(e)[:200]}）",
                    "tool_trace": [], "tool_skills": {}, "passive_path": None, "cancelled": False,
                    "task": latest_q, "failed": True,
                }

    if is_cancelled():
        return {"reply": "", "tool_trace": [], "tool_skills": [], "expert_trace": [], "cancelled": True}

    ordered_results = [results_by_key[ek] for ek in experts if ek in results_by_key]
    merged_tools = []
    merged_skills = {}
    expert_trace = []
    merged_passive_path = None
    for r in ordered_results:
        for t in r["tool_trace"]:
            merged_tools.append({"name": f"[{r['label']}] {t['name']}", "args": t["args"], "summary": t["summary"]})
        merged_skills.update(r["tool_skills"])
        if r.get("passive_path"):
            merged_passive_path = r["passive_path"]
        expert_trace.append({
            "expert": r["expert"],
            "label": r["label"],
            "task": r.get("task", ""),
            "tool_count": len(r["tool_trace"]),
            "tools": r["tool_trace"],
            "summary": r["reply"],
        })

    if ordered_results and all(r.get("failed") for r in ordered_results):
        raise RuntimeError("所有专家查库均失败：" + "；".join(r["reply"] for r in ordered_results))

    if on_progress:
        on_progress("主控构筑师正在汇总最终方案…")
    final_reply = synthesize_reports(user_messages, ordered_results, base_url, api_key, model, concise=concise)
    return {
        "reply": final_reply,
        "tool_trace": merged_tools,
        "tool_skills": list(merged_skills.values()),
        "passive_path": merged_passive_path,
        "route_info": {
            "mode": "multi_expert",
            "reason": plan.get("reason", ""),
            "experts": [r["label"] for r in ordered_results],
        },
        "expert_trace": expert_trace,
    }
