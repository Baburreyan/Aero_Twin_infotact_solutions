"""Load the shared SI-unit physical configuration."""
import json
import math
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'shared' / 'material_config.json'


def validate_config(config):
    fields = {'material': ('thermal_conductivity', 'density', 'specific_heat_capacity'),
              'geometry': ('length', 'width'),
              'conditions': ('initial_temperature', 'hot_boundary_temperature',
                             'cold_boundary_temperature', 'heating_ramp_seconds'),
              'simulation': ('duration',)}
    for section, keys in fields.items():
        for key in keys:
            value = config.get(section, {}).get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{section}.{key} must be a finite positive number')
    c = config['conditions']
    if c.get('top_boundary') != 'insulated' or c.get('bottom_boundary') != 'insulated':
        raise ValueError('Only insulated top/bottom boundaries are supported')
    if c['cold_boundary_temperature'] != c['initial_temperature']:
        raise ValueError('Cold boundary must equal initial temperature for this prototype')
    if c['hot_boundary_temperature'] < c['initial_temperature']:
        raise ValueError('Hot boundary must not be colder than initial temperature')
    thermal_diffusivity(config)
    return config


def thermal_diffusivity(config):
    m = config['material']
    alpha = m['thermal_conductivity'] / (m['density'] * m['specific_heat_capacity'])
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('Invalid thermal diffusivity')
    return alpha


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding='utf-8') as file:
        return validate_config(json.load(file))
