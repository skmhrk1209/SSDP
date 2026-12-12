from collections.abc import Callable

from nerfstudio.fields.base_field import FieldConfig
from nerfstudio.models.base_model import ModelConfig
from ssdp.utils.types import OptimizersConfig


class _Registry[T]:
    def __init__(self, name: str) -> None:
        self.name = name
        self.registry: dict[str, Callable[[T], T]] = {}

    def register(self, key: str | None = None) -> Callable[[Callable[[T], T]], Callable[[T], T]]:
        def wrapper(factory: Callable[[T], T], key: str | None = key) -> Callable[[T], T]:
            key = key or factory.__module__.rsplit(".", 1)[-1]
            if key in self.registry:
                raise KeyError(f"Key <{key}> already exists in the registry <{self.name}>.")
            self.registry[key] = factory
            return factory

        return wrapper

    def __getitem__(self, key: str) -> Callable[[T], T]:
        return self.registry[key]

    def __contains__(self, key: str) -> bool:
        return key in self.registry


MODEL_REGISTRY: _Registry[ModelConfig] = _Registry("model_registry")
FIELD_REGISTRY: _Registry[FieldConfig] = _Registry("field_registry")
OPTIMIZERS_REGISTRY: _Registry[OptimizersConfig] = _Registry("optimizers_registry")
