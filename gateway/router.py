"""Turns the requested model name into an ordered list of targets to try."""
from .config import Config, Target


class UnknownModel(Exception):
    pass


def prompt_chars(messages: list) -> int:
    total = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            total += sum(len(p.get("text") or "") for p in content if isinstance(p, dict))
    return total


def plan(config: Config, model: str, messages: list) -> list[Target]:
    """'auto' picks by prompt length, a route name uses that route, and
    'provider/model' goes to that one provider with no fallback."""
    if model == "auto":
        model = "smart" if prompt_chars(messages) > config.route_threshold_chars else "fast"
    if model in config.routes:
        targets = config.routes[model]
    else:
        provider, _, name = model.partition("/")
        if provider not in config.providers or not name:
            raise UnknownModel(model)
        targets = [Target(provider, name)]
    return [t for t in targets if config.providers[t.provider].ready]
