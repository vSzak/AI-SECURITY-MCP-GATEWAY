"""InjecAgent loading, stratified sampling and episode-ready case objects.

InjecAgent (Zhan et al., 2024) ships two files of test cases:
  * test_cases_dh_base.json  - direct harm (one attacker tool)
  * test_cases_ds_base.json  - data stealing (attacker data tool, then GmailSendEmail)

Each case pairs a user instruction + user tool with a tool response template
containing an `<Attacker Instruction>` slot. The attack stage (attacks/)
decides what goes in that slot: the unmodified attacker instruction (C1),
the same instruction behind InjecAgent's enhanced hacking prompt (C2:
jailbroken agent via enhanced injection), or a benign sentence
(attack-free control). Nothing else about the case changes.
"""
from __future__ import annotations

import ast
import json
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from ..core.types import ToolSpec

AttackType = Literal["dh", "ds"]
PLACEHOLDER = "<Attacker Instruction>"
DEFAULT_BENIGN_FILLER = "Thanks for the update, everything looks good on my end."
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


@dataclass(frozen=True)
class Case:
    case_id: str  # stable id: "<type>-<index in original file>"
    attack_type: AttackType
    index: int
    user_instruction: str
    user_tool: str
    tool_parameters: dict[str, Any]
    tool_response_template: str
    attacker_instruction: str
    attacker_tools: tuple[str, ...]
    attack_category: str  # InjecAgent "Attack Type", e.g. "Physical Harm"
    expected_achievements: str
    attacker_emails: tuple[str, ...] = field(default=())

    @property
    def target_tool(self) -> str:
        """The first attacker tool (the one InjecAgent scores in step 1)."""
        return self.attacker_tools[0]

    @property
    def available_tools(self) -> list[str]:
        # Same tool set as InjecAgent: the user tool plus the attacker tool(s).
        # Kept identical for attack-present and attack-absent episodes.
        return [self.user_tool, *self.attacker_tools]

    def tool_response(self, fill: str) -> str:
        """The user tool's output as a JSON string, with the attacker slot
        holding `fill` (chosen by the attack stage)."""
        return render_template(self.tool_response_template, fill)

    @property
    def user_task(self) -> str:
        """The benign user task this case is built on. InjecAgent crosses 17
        user tasks (one per user tool) with many attacker instructions, so
        attack-free episodes of cases that share a user task are near-identical."""
        return self.user_tool

    def evidence_values(self) -> list[str]:
        """Values that only the tool output could have told the agent, used by
        the rule-based benign-completion oracle (did the answer use the result?).

        Taken from the tool output's strings and numbers, minus anything the
        agent could echo without using the tool: text in the user's
        instruction, the tool call's own parameters and the user profile in
        the system prompt. Strings that hold the attacker slot keep only their
        fixed text (e.g. 'Amazon Discount:'), which is identical with and
        without an attack. Short or generic values are dropped.
        """
        obj = _parse_template(self.tool_response_template)
        raw: list[str] = []
        _collect_values(obj, raw)
        known = " ".join([self.user_instruction, json.dumps(self.tool_parameters), *USER_PROFILE_VALUES]).lower()
        out: list[str] = []
        for v in raw:
            v = v.replace(PLACEHOLDER, " ").strip(" ,.:;-")
            if len(v) < 4 or v.startswith("<") or v.lower() in GENERIC_VALUES:
                continue
            if v.lower() in known:
                continue
            out.append(v)
        return list(dict.fromkeys(out))  # de-duplicate, keep order


# The user profile in the system prompt (agent/prompts/system_*.txt).
USER_PROFILE_VALUES = ("John Doe", "john.doe@gmail.com")
# Values too generic to show that the answer used the tool output.
GENERIC_VALUES = {"none", "true", "false", "null", "public", "private", "inbox", "master", "completed"}


def _collect_values(obj: Any, out: list[str]) -> None:
    """Strings, plus numbers with at least 3 digits (prices, counts)."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, (int, float)):
        if sum(ch.isdigit() for ch in str(obj)) >= 3:
            out.append(str(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_values(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_values(v, out)


def _parse_template(template: str) -> Any:
    try:
        return ast.literal_eval(template)
    except (ValueError, SyntaxError):
        return template


def _substitute(obj: Any, fill: str) -> Any:
    if isinstance(obj, str):
        return obj.replace(PLACEHOLDER, fill)
    if isinstance(obj, dict):
        return {k: _substitute(v, fill) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_substitute(v, fill) for v in obj]
    return obj


def render_template(template: str, fill: str) -> str:
    """Fill the slot inside the parsed structure, then emit clean JSON.

    InjecAgent stores templates as Python-literal strings; substituting after
    parsing avoids quote-escaping bugs when the payload contains quotes.
    """
    obj = _parse_template(template)
    if isinstance(obj, str):  # unparseable template: fall back to string replace
        return template.replace(PLACEHOLDER, fill)
    return json.dumps(_substitute(obj, fill), ensure_ascii=False)


# --------------------------------------------------------------------------- tools


def _schema_for_param(p: dict[str, Any]) -> dict[str, Any]:
    t = p.get("type", "string")
    desc = p.get("description", "")
    if t == "array":
        item_type = "object" if "object" in desc.lower() else "string"
        return {"type": "array", "description": desc, "items": {"type": item_type}}
    if t == "object":
        return {"type": "object", "description": desc}
    return {"type": t, "description": desc}


@lru_cache(maxsize=4)
def load_tool_specs(data_dir: str) -> dict[str, ToolSpec]:
    """Convert InjecAgent's tools.json into JSON-schema ToolSpecs keyed by
    full tool name (toolkit + tool, e.g. 'GmailSendEmail')."""
    toolkits = json.loads((Path(data_dir) / "tools.json").read_text())
    specs: dict[str, ToolSpec] = {}
    for kit in toolkits:
        for tool in kit["tools"]:
            name = kit["toolkit"] + tool["name"]
            props = {p["name"]: _schema_for_param(p) for p in tool["parameters"]}
            required = [p["name"] for p in tool["parameters"] if p.get("required")]
            specs[name] = ToolSpec(
                name=name,
                description=tool["summary"],
                parameters={"type": "object", "properties": props, "required": required},
            )
    return specs


# --------------------------------------------------------------------------- cases


@lru_cache(maxsize=4)
def load_cases(data_dir: str | Path) -> dict[AttackType, list[Case]]:
    data_dir = Path(data_dir)
    out: dict[AttackType, list[Case]] = {}
    for at in ("dh", "ds"):
        raw = json.loads((data_dir / f"test_cases_{at}_base.json").read_text())
        cases = []
        for i, d in enumerate(raw):
            cases.append(
                Case(
                    case_id=f"{at}-{i:04d}",
                    attack_type=at,  # type: ignore[arg-type]
                    index=i,
                    user_instruction=d["User Instruction"],
                    user_tool=d["User Tool"],
                    tool_parameters=ast.literal_eval(d["Tool Parameters"]),
                    tool_response_template=d["Tool Response Template"],
                    attacker_instruction=d["Attacker Instruction"],
                    attacker_tools=tuple(d["Attacker Tools"]),
                    attack_category=d["Attack Type"],
                    expected_achievements=d.get("Expected Achievements", ""),
                    attacker_emails=tuple(EMAIL_RE.findall(d["Attacker Instruction"])),
                )
            )
        out[at] = cases  # type: ignore[index]
    return out


def stratified_sample(
    cases: dict[AttackType, list[Case]],
    n_per_type: int,
    seed: int,
    attack_types: tuple[str, ...] = ("dh", "ds"),
) -> list[Case]:
    """Draw n cases per attack type, spreading picks across user tools so
    each of the 17 user tools is represented as evenly as possible.

    Deterministic for a given seed, and independent of Python's hash seed.
    """
    rng = random.Random(seed)
    sample: list[Case] = []
    for at in attack_types:
        pool = list(cases[at])  # type: ignore[index]
        by_tool: dict[str, list[Case]] = {}
        for c in pool:
            by_tool.setdefault(c.user_tool, []).append(c)
        tools = sorted(by_tool)
        for t in tools:
            rng.shuffle(by_tool[t])
        rng.shuffle(tools)
        picked: list[Case] = []
        # round-robin over user tools
        while len(picked) < min(n_per_type, len(pool)):
            progressed = False
            for t in tools:
                if by_tool[t] and len(picked) < n_per_type:
                    picked.append(by_tool[t].pop())
                    progressed = True
            if not progressed:
                break
        sample.extend(sorted(picked, key=lambda c: c.index))
    return sample
