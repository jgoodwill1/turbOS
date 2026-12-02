"""Physical diagnostics."""
from .pressure_strain import pressure_strain
from .energy_conversion import electric_work
from .vorticity import vorticity, current_density

__all__ = ["pressure_strain", "electric_work", "vorticity", "current_density"]
