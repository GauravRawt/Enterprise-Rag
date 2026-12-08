"""Runtime PluginRegistry driven by environment configuration."""

from __future__ import annotations

from typing import Any, Callable, Dict, Generic, List, TypeVar

T = TypeVar("T")


class PluginNotFoundError(KeyError):
    """Raised when a requested plugin backend is not registered."""


class PluginRegistry:
    """
    Central runtime plugin registry allowing backends (vector_store, keyword_search,
    graph_store, llm_provider, source_adapter) to be swapped via `.env` config
    without modifying core service code.
    """

    VALID_CATEGORIES = frozenset(
        {"vector_store", "keyword_search", "graph_store", "llm_provider", "source_adapter"}
    )

    def __init__(self) -> None:
        self._factories: Dict[str, Dict[str, Callable[[], Any]]] = {
            cat: {} for cat in self.VALID_CATEGORIES
        }
        self._instances: Dict[str, Dict[str, Any]] = {
            cat: {} for cat in self.VALID_CATEGORIES
        }
        self._active: Dict[str, str] = {}

    def register(
        self,
        category: str,
        name: str,
        factory_or_instance: Any,
        *,
        set_active: bool = False,
    ) -> None:
        if category not in self.VALID_CATEGORIES:
            raise ValueError(
                f"Unknown plugin category '{category}'. Valid categories: {sorted(self.VALID_CATEGORIES)}"
            )
        key = name.lower().strip()
        if callable(factory_or_instance) and not hasattr(factory_or_instance, "health_check"):
            self._factories[category][key] = factory_or_instance
            self._instances[category].pop(key, None)
        else:
            self._instances[category][key] = factory_or_instance
            self._factories[category][key] = lambda inst=factory_or_instance: inst

        if set_active:
            self._active[category] = key

    def set_active(self, category: str, name: str) -> None:
        key = name.lower().strip()
        if category not in self.VALID_CATEGORIES:
            raise ValueError(f"Unknown plugin category '{category}'.")
        if key not in self._factories[category] and key not in self._instances[category]:
            available = sorted(self._factories[category].keys())
            raise PluginNotFoundError(
                f"Plugin '{key}' is not registered under '{category}'. Available: {available}"
            )
        self._active[category] = key

    def get(self, category: str, name: str | None = None) -> Any:
        if category not in self.VALID_CATEGORIES:
            raise ValueError(f"Unknown plugin category '{category}'.")
        key = (name or self._active.get(category) or "").lower().strip()
        if not key:
            raise PluginNotFoundError(f"No active plugin configured for category '{category}'.")
        if key in self._instances[category]:
            return self._instances[category][key]
        if key in self._factories[category]:
            instance = self._factories[category][key]()
            self._instances[category][key] = instance
            return instance
        available = sorted(self._factories[category].keys())
        raise PluginNotFoundError(
            f"Plugin '{key}' not found in category '{category}'. Available: {available}"
        )

    def list_plugins(self) -> Dict[str, Dict[str, Any]]:
        summary: Dict[str, Dict[str, Any]] = {}
        for cat in sorted(self.VALID_CATEGORIES):
            registered = sorted(
                set(self._factories[cat].keys()) | set(self._instances[cat].keys())
            )
            summary[cat] = {
                "active": self._active.get(cat),
                "registered": registered,
            }
        return summary
