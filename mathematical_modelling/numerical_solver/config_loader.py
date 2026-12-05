"""Compatibility imports: the canonical configuration lives in shared.config."""
from ..shared.config import DEFAULT_CONFIG, load_config, validate_config, thermal_diffusivity

__all__ = ['DEFAULT_CONFIG', 'load_config', 'validate_config', 'thermal_diffusivity']
