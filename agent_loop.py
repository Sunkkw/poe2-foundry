#!/usr/bin/env python3
"""
统一的工具调用循环（单 Agent / 领域专家 / CLI 共用）。

在一个地方集中处理：
- 首步强制查库（tool_choice="required"）
- 工具参数 JSON 解析失败、未授权工具、工具执行异常 → 作为工具结果回传给模型自行纠正，而不是让整轮崩溃
- 推理模型 content 为空时回退 reasoning_content
- 达到最大步数后用 tool_choice="none" 让模型基于已查到的事实收尾，而不是直接丢弃
- 取消检查、进度回调、工具轨迹摘要、技能引用与天赋路径收集
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from agent_demo import ModDatabase, call_chat_api, dispatch_tool

EMPTY_REPLY = "（模型返回空内容，请重试）"
STEP_LIMIT_NOTE = "（工具调用轮次已达上限，以下为基于已查询数据的结论）"


@dataclass
class LoopResult:
    reply: str = ""
    tool_trace: list = field(default_factory=list)
    tool_skills: dict = field(default_factory=dict)
    passive_path: dict | None = None
    cancelled: bool = False
    hit_step_limit: bool = False


def extract_reply(msg: dict) -> str:
    content = (msg.get("content") or "").strip()
    if content:
        return content
    reasoning = (msg.get("reasoning_content") or "").strip()
    return reasoning or EMPTY_REPLY


def _skill_ref(it: dict) -> dict:
    return {"slug": it["slug"], "name": it["name"], "category": it.get("category", "")}


def extract_skill_refs(fn_name: str, result_obj: dict, tool_skills: dict) -> None:
    """从工具结果中收集技能引用，供前端把技能名渲染成可点击链接。"""
    if fn_name == "get_skill_detail":
        items = [result_obj]
    elif fn_name == "rank_skills_by_level":
        items = result_obj.get("top_items") or []
    elif fn_name == "search_skills":
        items = result_obj.get("items") or []
    elif fn_name == "search_mechanism":
        items = result_obj.get("skills") or []
    else:
        return
    for it in items:
        if isinstance(it, dict) and it.get("slug") and it.get("name"):
            tool_skills[it["slug"]] = _skill_ref(it)


def summarize_tool(fn_name: str, result_obj: dict) -> dict:
    """给前端「查库轨迹」展示的精简摘要。"""
    if result_obj.get("error"):
        return {"error": str(result_obj["error"])[:200]}
    if fn_name == "search_mods":
        return {
            "matched_raw_rows": result_obj.get("matched_raw_rows", 0),
            "grouped_count": result_obj.get("grouped_count", 0),
        }
    if fn_name == "calc_mod_probability":
        return {
            "pool_mod_count": result_obj.get("pool_mod_count", 0),
            "total_weight": result_obj.get("total_weight", 0),
            "combined_probability_pct": result_obj.get("combined_probability_pct"),
        }
    if fn_name == "get_skill_detail":
        return {
            "name": result_obj.get("name"),
            "level_rows": len((result_obj.get("level_effect") or {}).get("rows") or []),
            "supported_by": len(result_obj.get("supported_by_names") or []),
        }
    if fn_name == "rank_skills_by_level":
        top = result_obj.get("top_items") or []
        return {
            "scanned_gems": result_obj.get("scanned_gems", 0),
            "matched_count": result_obj.get("matched_count", 0),
            "top1": f"{top[0]['name']} ({top[0].get('metric_value')})" if top else "-",
        }
    if fn_name == "search_mechanism":
        s = {}
        for src, dst in (("unique_matched_count", "uniques"), ("mod_matched_count", "mods"), ("skill_matched_count", "skills")):
            if src in result_obj:
                s[dst] = result_obj[src]
        return s
    if fn_name == "shortest_passive_path":
        return {
            "total_points": result_obj.get("total_points_required"),
            "targets": result_obj.get("targets"),
        }
    return {"matched_count": result_obj.get("matched_count", 0)}


def _parse_tool_args(raw) -> tuple[dict, str | None]:
    if isinstance(raw, dict):
        return raw, None
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError as e:
        return {}, f"工具参数不是合法 JSON（{e.msg}，位置 {e.pos}），请修正参数后重新调用"
    if not isinstance(args, dict):
        return {}, "工具参数必须是 JSON 对象，请修正后重新调用"
    return args, None


def run_tool_loop(
    db: ModDatabase,
    messages: list,
    tools: list,
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_steps: int,
    require_tool_first: bool = True,
    is_cancelled: Callable[[], bool] = lambda: False,
    on_tool: Callable[[str, dict], None] | None = None,
    arg_override: Callable[[str, dict], dict] | None = None,
) -> LoopResult:
    """
    执行「模型 → 工具 → 模型」循环，直到模型给出最终文本或达到 max_steps。
    messages 会被原地追加（CLI 多轮对话依赖这一点）。
    """
    allowed = {t["function"]["name"] for t in tools}
    out = LoopResult()

    for step in range(max_steps):
        if is_cancelled():
            out.cancelled = True
            return out
        tc_mode = "required" if (step == 0 and require_tool_first) else "auto"
        data = call_chat_api(base_url, api_key, model, messages, tools, tool_choice=tc_mode)
        if is_cancelled():
            out.cancelled = True
            return out

        msg = data["choices"][0].get("message") or {}
        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            out.reply = extract_reply(msg)
            return out

        for tc in tool_calls:
            if is_cancelled():
                out.cancelled = True
                return out
            fn = tc.get("function") or {}
            fn_name = fn.get("name") or ""
            fn_args, arg_err = _parse_tool_args(fn.get("arguments"))

            if arg_err:
                result_obj = {"error": arg_err}
            elif fn_name not in allowed:
                result_obj = {"error": f"工具 {fn_name!r} 不可用，可用工具：{sorted(allowed)}"}
            else:
                if arg_override:
                    fn_args = arg_override(fn_name, fn_args)
                if on_tool:
                    on_tool(fn_name, fn_args)
                try:
                    result_obj = json.loads(dispatch_tool(db, fn_name, fn_args))
                except TypeError as e:
                    result_obj = {"error": f"工具参数不匹配：{e}，请检查参数名后重新调用"}
                except Exception as e:
                    result_obj = {"error": f"工具执行出错：{type(e).__name__}: {e}"}

            if not isinstance(result_obj, dict):
                result_obj = {"result": result_obj}
            extract_skill_refs(fn_name, result_obj, out.tool_skills)
            if fn_name == "shortest_passive_path" and not result_obj.get("error"):
                out.passive_path = result_obj
            out.tool_trace.append({"name": fn_name, "args": fn_args, "summary": summarize_tool(fn_name, result_obj)})
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id") or "",
                "content": json.dumps(result_obj, ensure_ascii=False),
            })

    # 达到步数上限：不再允许调工具，让模型基于已有事实给出结论
    out.hit_step_limit = True
    if is_cancelled():
        out.cancelled = True
        return out
    try:
        data = call_chat_api(base_url, api_key, model, messages, tools, tool_choice="none")
        msg = data["choices"][0].get("message") or {}
        if msg.get("tool_calls"):
            raise RuntimeError("model still requested tools")
        messages.append(msg)
        out.reply = f"{STEP_LIMIT_NOTE}\n\n{extract_reply(msg)}"
    except Exception:
        out.reply = "（工具调用轮次超过上限，请缩小问题范围后重试）"
    return out
