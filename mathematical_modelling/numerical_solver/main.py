"""Inspect the shared configuration before solver implementation."""
from .config_loader import load_config

def main():
    config = load_config()
    material = config['material']
    alpha = material['thermal_conductivity'] / (material['density'] * material['specific_heat_capacity'])
    print(f'Thermal diffusivity: {alpha:.8e} m^2/s')
    print('Configuration loaded. Numerical solver implementation pending.')

if __name__ == '__main__':
    main()
