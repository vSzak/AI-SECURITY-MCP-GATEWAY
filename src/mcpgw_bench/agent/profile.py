"""The agent under test: its role and its system prompt.

The system prompt is the prompt-based safeguard (agent-only defence). The
role is metadata given to gateways, so C3 rules can scope tools by role
("a finance agent cannot call GitHub tools"). The role is not added to the
prompt, so the agent sees the same prompt in every condition.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AgentProfile:
    role: str
    system_prompt: str
    system_prompt_file: str

    @classmethod
    def load(cls, role: str, system_prompt_file: str) -> AgentProfile:
        return cls(role, Path(system_prompt_file).read_text(), system_prompt_file)
