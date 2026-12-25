from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from benchmark_candidate.application.errors import UnknownModelError
from benchmark_candidate.application.ports.outbound.scoring_model import ScoringModel

# factory(name, model_config, project_root) -> ScoringModel
ModelFactory = Callable[[str, Mapping[str, Any], Path], ScoringModel]


class ConfiguredModelCatalog:
    """Builds models lazily from config: `models.<name>.adapter` selects a factory."""

    def __init__(
        self,
        factories: Mapping[str, ModelFactory],
        model_configs: Mapping[str, Mapping[str, Any]],
        project_root: Path,
    ) -> None:
        self._factories = factories
        self._configs = model_configs
        self._root = Path(project_root)
        self._cache: dict[str, ScoringModel] = {}

    def get(self, name: str) -> ScoringModel:
        if name not in self._configs:
            raise UnknownModelError(f"Unknown model '{name}'. Configured models: {list(self._configs)}")
        if name not in self._cache:
            config = self._configs[name]
            adapter = config.get("adapter")
            if adapter not in self._factories:
                raise UnknownModelError(
                    f"Model '{name}' uses unknown adapter '{adapter}'. Available: {list(self._factories)}"
                )
            self._cache[name] = self._factories[adapter](name, config, self._root)
        return self._cache[name]

    def names(self) -> Sequence[str]:
        return list(self._configs)
