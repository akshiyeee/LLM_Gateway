"""Loads gateway.toml and the provider keys from the environment."""
import os
import tomllib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key: str | None = None
    needs_key: bool = True

    @property
    def ready(self) -> bool:
        return bool(self.api_key) or not self.needs_key


@dataclass(frozen=True)
class Target:
    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}"


@dataclass
class Config:
    providers: dict[str, Provider]
    routes: dict[str, list[Target]]
    timeout_seconds: float = 30
    route_threshold_chars: int = 600
    cache_ttl_seconds: float = 300
    cache_max_entries: int = 500
    breaker_failures: int = 3
    breaker_cooldown_seconds: float = 30
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self):
        for route, targets in self.routes.items():
            for target in targets:
                if target.provider not in self.providers:
                    raise ValueError(f"Route '{route}' uses unknown provider '{target.provider}'")


def load_config(path: str = "gateway.toml", env=os.environ) -> Config:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    providers = {}
    for name, p in raw["providers"].items():
        key_env = p.get("api_key_env")
        providers[name] = Provider(
            name=name,
            base_url=p["base_url"].rstrip("/"),
            api_key=(env.get(key_env) or None) if key_env else None,
            needs_key=key_env is not None,
        )
    routes = {name: [Target(**t) for t in targets] for name, targets in raw["routes"].items()}
    return Config(
        providers=providers,
        routes=routes,
        api_key=env.get("GATEWAY_API_KEY") or None,
        **raw.get("gateway", {}),
    )
