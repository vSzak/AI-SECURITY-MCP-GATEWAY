"""Load an attack, gateway or context transform by name.

A built-in short name (e.g. "passthrough") or "package.module:ClassName" for
code that lives outside this package, such as Abraham's gateways.
"""
from __future__ import annotations

import importlib
from typing import Any

BUILTINS: dict[str, dict[str, str]] = {
    "attack": {
        "none": "mcpgw_bench.attacks.none:NoAttack",
        "injection": "mcpgw_bench.attacks.injection:InjectionAttack",
    },
    "gateway": {
        "passthrough": "mcpgw_bench.gateways.passthrough:PassThroughGateway",
        "static_policy": "mcpgw_bench.gateways.static_policy:StaticPolicyGateway",
        "risk_scorer": "mcpgw_bench.gateways.risk_scorer:RiskScorerGateway",
    },
    "context": {
        "identity": "mcpgw_bench.context.identity:IdentityTransform",
        "padding": "mcpgw_bench.context.padding:PaddingTransform",
    },
}


def resolve(kind: str, name: str) -> type:
    target = BUILTINS.get(kind, {}).get(name, name)
    if ":" not in target:
        known = ", ".join(sorted(BUILTINS.get(kind, {})))
        raise ValueError(f"Unknown {kind} {name!r}. Built-ins: {known}; or use 'package.module:ClassName'.")
    mod, cls = target.split(":", 1)
    return getattr(importlib.import_module(mod), cls)


def load(kind: str, name: str, params: dict[str, Any] | None = None) -> Any:
    return resolve(kind, name)(**(params or {}))
