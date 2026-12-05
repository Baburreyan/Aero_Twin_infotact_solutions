"""Run the complete reference simulation from the repository root."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .config_loader import load_config, thermal_diffusivity, DEFAULT_CONFIG
from .solver_1d import solve_1d
from .solver_2d import solve_2d
from .validation import analytical_1d, analytical_2d
from .export import export_1d, export_2d, export_metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--output', type=Path, default=Path('outputs/numerical'))
    p.add_argument('--nx', type=int, default=51)
    p.add_argument('--ny', type=int, default=26)
    p.add_argument('--dt', type=float, default=0.1)
    args = p.parse_args()
    c = load_config(args.config)
    x, t, H = solve_1d(c, args.nx, args.dt)
    x2, y, t2, H2 = solve_2d(c, args.nx, args.ny, args.dt)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    export_1d(out/'reference_1d.csv', x, t, H)
    export_2d(out/'reference_2d.csv', x2, y, t2, H2)
    validation = {'1d': analytical_1d(), '1d_refined': analytical_1d(101), '2d': analytical_2d(), '2d_refined': analytical_2d(101, 51)}
    export_metadata(out/'metadata.json', {'config': c, 'alpha_m2_s': thermal_diffusivity(c), 'nx': args.nx, 'ny': args.ny, 'dt_1d_s': float(t[1]-t[0]), 'dt_2d_s': float(t2[1]-t2[0]), 'shape_1d': list(H.shape), 'shape_2d': list(H2.shape), 'validation': validation, 'method': 'FTCS; uniform heating; synthetic numerical reference'})
    fig, ax = plt.subplots()
    for n in sorted(set([0, len(t)//2, len(t)-1])):
        ax.plot(x, H[n], label=f'{t[n]:.2f} s')
    ax.set(xlabel='Position (m)', ylabel='Temperature (K)', title='1D heat conduction')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'temperature_1d.png'); plt.close(fig)
    fig, ax = plt.subplots()
    image = ax.pcolormesh(x2, y, H2[-1], shading='auto')
    fig.colorbar(image, ax=ax, label='Temperature (K)')
    ax.set(xlabel='x (m)', ylabel='y (m)', title=f'2D plate at {t2[-1]:.2f} s')
    ax.set_aspect('equal'); fig.tight_layout(); fig.savefig(out/'temperature_2d.png'); plt.close(fig)
    print(f'Thermal diffusivity: {thermal_diffusivity(c):.8e} m^2/s')
    print(f'1D: {H.size} values; 2D: {H2.size} values')
    print(f'Analytical validation: {validation}')
    print(f'Outputs: {out.resolve()}')


if __name__ == '__main__':
    main()
