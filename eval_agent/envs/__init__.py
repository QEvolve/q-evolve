from .base import BaseEnv

# Each environment pulls in its own heavy, optional backend (WebShop needs the
# local `envs.webshop` package + search index, ScienceWorld needs the
# `scienceworld` jar). Import them lazily so evaluating a single task (e.g.
# AlfWorld) does not require the other environments' dependencies to be present.
try:
    from .webshop_env import WebShopEnv
except Exception:  # pragma: no cover - optional dependency
    WebShopEnv = None

try:
    from .sciworld_env import SciWorldEnv
except Exception:  # pragma: no cover - optional dependency
    SciWorldEnv = None

try:
    from .alfworld_env import AlfWorldEnv
except Exception:  # pragma: no cover - optional dependency
    AlfWorldEnv = None
