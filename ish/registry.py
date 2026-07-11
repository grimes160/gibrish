"""Action registry — loads and enforces actions.yaml, ISH's single trust anchor.

All authority derives from the registry. An incoming request can only name an
action and supply param values; if either fails exact validation against the
registry, the request dies here. Command lines are built from the registry
template with enum-validated values only — never from request payload text.
"""

import shlex

import yaml

VALID_TIERS = ("auto", "discord-gated", "typed-confirmation")
REQUIRED_KEYS = ("description", "tier", "params", "command", "timeout")


class RegistryError(Exception):
    """actions.yaml is malformed — refuse to start rather than guess."""


class ValidationError(Exception):
    """Request does not match the registry — refuse to execute."""


def load_registry(path: str) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or not isinstance(data.get("actions"), dict):
        raise RegistryError(f"{path}: top-level 'actions' mapping is required")

    hosts = data.get("hosts") or {}
    if not isinstance(hosts, dict):
        raise RegistryError(f"{path}: 'hosts' must be a mapping")
    for hname, hspec in hosts.items():
        if not isinstance(hspec, dict):
            raise RegistryError(f"host '{hname}': must be a mapping")
        for key in ("address", "user"):
            if not isinstance(hspec.get(key), str) or not hspec[key]:
                raise RegistryError(
                    f"host '{hname}': '{key}' must be a non-empty string"
                )

    actions = data["actions"]
    for name, spec in actions.items():
        missing = [k for k in REQUIRED_KEYS if k not in spec]
        if missing:
            raise RegistryError(f"action '{name}': missing keys {missing}")
        if spec["tier"] not in VALID_TIERS:
            raise RegistryError(f"action '{name}': invalid tier '{spec['tier']}'")
        if not isinstance(spec["timeout"], (int, float)) or spec["timeout"] <= 0:
            raise RegistryError(f"action '{name}': timeout must be a positive number")
        if "host" in spec:
            if spec["host"] not in hosts:
                raise RegistryError(
                    f"action '{name}': host '{spec['host']}' not declared in hosts"
                )
            # inline the resolved target so downstream code never needs the
            # hosts table — an action spec is self-contained after load
            spec["host"] = {"name": spec["host"], **hosts[spec["host"]]}
        # llm_tool — optional; marks an action the LLM orchestrator may pick as
        # a tool. Absent defaults to False; anything non-bool is a config error.
        llm_tool = spec.setdefault("llm_tool", False)
        if not isinstance(llm_tool, bool):
            raise RegistryError(f"action '{name}': llm_tool must be a bool")
        # approval_ttl — optional per-action override of the pending-approval
        # window. Only meaningful on discord-gated actions; anywhere else it
        # would silently do nothing, so treat it as a config error.
        if "approval_ttl" in spec:
            ttl = spec["approval_ttl"]
            if not isinstance(ttl, (int, float)) or isinstance(ttl, bool) or ttl <= 0:
                raise RegistryError(
                    f"action '{name}': approval_ttl must be a positive number"
                )
            if spec["tier"] != "discord-gated":
                raise RegistryError(
                    f"action '{name}': approval_ttl only applies to discord-gated actions"
                )
        if not isinstance(spec["params"], dict):
            raise RegistryError(f"action '{name}': params must be a mapping")
        for pname, pspec in spec["params"].items():
            enum = (pspec or {}).get("enum")
            if (
                not isinstance(enum, list)
                or not enum
                or not all(isinstance(v, str) for v in enum)
            ):
                raise RegistryError(
                    f"action '{name}': param '{pname}' needs a non-empty string enum"
                )
        placeholders = {
            t[1:-1]
            for t in shlex.split(spec["command"])
            if t.startswith("{") and t.endswith("}")
        }
        undeclared = placeholders - set(spec["params"])
        if undeclared:
            raise RegistryError(
                f"action '{name}': command references undeclared params {sorted(undeclared)}"
            )
    return actions


def resolve(action_name: str, params: dict, registry: dict) -> tuple[list, dict]:
    """Validate a request against the registry and return (argv, action_spec).

    Param names must match the spec exactly (no extras, no omissions) and every
    value must be an exact member of its enum. The command is tokenized from
    the registry template and placeholders swap per-token, so a param value can
    never expand into extra arguments or shell syntax.
    """
    spec = registry.get(action_name)
    if spec is None:
        raise ValidationError(f"unknown action '{action_name}'")

    expected = set(spec["params"])
    received = set(params)
    if received != expected:
        raise ValidationError(
            f"param mismatch: expected {sorted(expected)}, got {sorted(received)}"
        )
    for pname, value in params.items():
        enum = spec["params"][pname]["enum"]
        if value not in enum:
            raise ValidationError(
                f"param '{pname}': '{value}' not in allowed values {enum}"
            )

    argv = []
    for token in shlex.split(spec["command"]):
        if token.startswith("{") and token.endswith("}"):
            argv.append(params[token[1:-1]])
        else:
            argv.append(token)
    return argv, spec
