"""Policy names shared by the single-episode, debug and evaluation entry points."""
import importlib
import inspect
import pkgutil
from typing import Dict, Type

from heuristics.base import BaseHeuristic
from heuristics.best_fit import BestFit
from heuristics.corner_point import CornerPoint
from heuristics.empty_maximal_spaces import EmptyMaximalSpace
from heuristics.extreme_point import ExtremePoint
from heuristics.first_fit import FirstFit
from heuristics.floor_building import FloorBuilding
from heuristics.floor_building_buffer import FloorBuildingBuffer
from heuristics.floor_building_buffer_rule_physics import FloorBuildingBufferRulePhysics
from heuristics.largest_volume_lowest_z import LargestVolumeLowestZ
from heuristics.llm_entry import LLMBasedHeuristic, MixedLLMHeuristic

Registry = Dict[str, Type[BaseHeuristic]]
BASELINES = (
    FirstFit, BestFit, CornerPoint, ExtremePoint, EmptyMaximalSpace, FloorBuilding,
    FloorBuildingBuffer, FloorBuildingBufferRulePhysics, LargestVolumeLowestZ,
)
BUILTINS = {cls.name: cls for cls in (*BASELINES, LLMBasedHeuristic, MixedLLMHeuristic)}
# Keep the original CLI spellings out of benchmark sweeps.
ALIASES = {
    "expert_guidance2": "expert_guidance_2",
    "expert_guidance3": "expert_guidance_3",
    "worked1": "destacking_on",
}
# These historical experiments remain addressable by name, but cannot break discovery.
HISTORICAL = {
    "dumb": "dumb",
    "test": "test",
    "failed_one": "failed_one",
    "failed_one_fixed": "test_failed_one",
    "my_best_v1": "my_best_v1",
    "my_best_heuristic_no_physics": "my_best_heuristic_no_physics",
}
ARCHIVE_SUITES = {
    "rigid": ("before_training", "worker_guidance", "expert_guidance",
              "expert_guidance_2", "expert_guidance_3"),
    "soft": ("before_training_soft", "worker_guidance_simple_soft",
             "worker_guidance_specific_soft", "expert_guidance_soft"),
}


def benchmark_names(physics_mode: str):
    """Exclude scratch archives and policies that require a live API request."""
    return [*(cls.name for cls in BASELINES), *ARCHIVE_SUITES[physics_mode],
            "destacking_off", "destacking_on"]


def _archive_classes(module):
    for obj in vars(module).values():
        if (inspect.isclass(obj) and obj.__module__ == module.__name__
                and issubclass(obj, BaseHeuristic)):
            yield obj


def discover_llm_archives(pkg_name: str = "heuristics.llm_archives") -> Registry:
    package = importlib.import_module(pkg_name)
    found = {}
    for entry in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
        if entry.name.rsplit(".", 1)[-1] in HISTORICAL.values():
            continue
        for obj in _archive_classes(importlib.import_module(entry.name)):
            name = obj.name
            if not name or name == BaseHeuristic.name or name in found:
                raise ValueError(f"Missing or duplicate policy name {name!r} in {entry.name}")
            found[name] = obj
    return found


def public_names(registry):
    return sorted(name for name, cls in registry.items() if name == cls.name)


def reserved_name(name, registry):
    return name in registry or name in HISTORICAL or name in HISTORICAL.values()


def build_registry(handcrafted: Registry = BUILTINS, include_archives: bool = True) -> Registry:
    registry = dict(handcrafted)
    if include_archives:
        importlib.invalidate_caches()
        archives = discover_llm_archives()
        collisions = (registry.keys() | ALIASES.keys() | HISTORICAL.keys()) & archives.keys()
        if collisions:
            raise ValueError(f"Duplicate policy names: {sorted(collisions)}")
        registry.update(archives)
        for alias, name in ALIASES.items():
            if name in registry:
                registry[alias] = registry[name]
    return registry


def resolve_policy(spec, registry):
    """Accept an installed or project-local module:Class without editing the registry."""
    if spec in registry:
        return registry[spec]
    if spec in HISTORICAL:
        module = importlib.import_module(f"heuristics.llm_archives.{HISTORICAL[spec]}")
        for cls in _archive_classes(module):
            if cls.name == spec:
                return cls
        raise ValueError(f"Missing historical policy {spec!r}")
    if ":" not in spec:
        raise ValueError(f"Unknown heuristic {spec!r}. Available: {public_names(registry)} or module:Class")
    module, _, name = spec.partition(":")
    try:
        cls = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Cannot import policy {spec!r}: {exc}") from exc
    if not inspect.isclass(cls) or not issubclass(cls, BaseHeuristic) or cls.name == BaseHeuristic.name:
        raise ValueError(f"{spec} must be a named BaseHeuristic subclass")
    return cls
