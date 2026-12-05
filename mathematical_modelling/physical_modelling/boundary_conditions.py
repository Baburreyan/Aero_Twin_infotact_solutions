
"""
AeroTwin - Physical Modelling
Initial and boundary conditions for 2D heat transfer.
"""

import torch


# Physical temperature limits
INITIAL_TEMPERATURE = 300.0
LEFT_START_TEMPERATURE = 300.0
LEFT_END_TEMPERATURE = 800.0
RIGHT_TEMPERATURE = 300.0


def initial_condition(x, y):
    """
    Initial temperature throughout the 2D domain.

    T(x, y, 0) = 300 K
    """
    return torch.full_like(x, INITIAL_TEMPERATURE)


def left_boundary_condition(t, ramp_duration):
    """
    Temperature ramp at the left boundary.

    Temperature increases from 300 K to 800 K.
    Ramp duration must be confirmed by the project team.
    """
    if ramp_duration is None or ramp_duration <= 0:
        raise ValueError(
            "A positive ramp_duration must be confirmed before "
            "calculating the left boundary temperature."
        )

    ramp = torch.clamp(t / ramp_duration, 0.0, 1.0)

    return (
        LEFT_START_TEMPERATURE
        + (LEFT_END_TEMPERATURE - LEFT_START_TEMPERATURE) * ramp
    )


def right_boundary_condition(t):
    """
    Fixed temperature at the right boundary.

    T = 300 K
    """
    return torch.full_like(t, RIGHT_TEMPERATURE)

def insulated_boundary_condition(normal_gradient):
    """
    Returns the residual for an insulated boundary.

    The numerical solver must minimize this residual to zero.
    """
    return normal_gradient

if __name__ == "__main__":
    print("AeroTwin Physical Modelling")
    print("Initial temperature:", INITIAL_TEMPERATURE, "K")
    print("Left boundary:", LEFT_START_TEMPERATURE, "K to",
          LEFT_END_TEMPERATURE, "K")
    print("Right boundary:", RIGHT_TEMPERATURE, "K")
    print("Top and bottom boundaries: Insulated")
