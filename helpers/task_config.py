"""Default task for one visible box. Experiment files override the templates."""

from helpers.material import darkwood, lightwood, redwood


class TaskConfig:
    class box:
        n_properties = 4
        type_dict = {
            1: {
                "size": (0.03, 0.03, 0.03),
                "friction": (1.0, 0.005, 0.0001),
                "density": 500,
                "softness": 0.9,
                "young": 60000,
                "poisson": 0.2,
                "damping": 0.0004,
                "critical_strain": 0.12,
                "count": 10,
                "material": lightwood,
            },
            2: {
                "size": (0.04, 0.03, 0.03),
                "friction": (1.0, 0.005, 0.0001),
                "density": 500,
                "softness": 0.2,
                "young": 180000,
                "poisson": 0.2,
                "damping": 0.0004,
                "critical_strain": 0.12,
                "count": 10,
                "material": darkwood,
            },
            3: {
                "size": (0.04, 0.04, 0.03),
                "friction": (1.0, 0.005, 0.0001),
                "density": 5000,
                "softness": 0.2,
                "young": 180000,
                "poisson": 0.2,
                "damping": 0.0004,
                "critical_strain": 0.12,
                "count": 10,
                "material": darkwood,
            },
            4: {
                "size": (0.04, 0.04, 0.04),
                "friction": (1.0, 0.005, 0.0001),
                "density": 5000,
                "softness": 0.9,
                "young": 60000,
                "poisson": 0.2,
                "damping": 0.0004,
                "critical_strain": 0.12,
                "count": 10,
                "material": lightwood,
            },
        }
        n_type = len(type_dict)

    class table:
        full_size = (1.0, 2.0, 0.05)
        friction = (1.8, 2.0, 0.05)
        offset = (0, 0, 0.8)

    class pallet:
        size = (0.25, 0.25, 0.02)
        max_pallet_height = 20

        relative_table_displacement = (0, 0.4, 0.01)
        material = redwood

    buffer_size = 1
    bin_size = 0.01  # use 1cm as bin size to discrete the space
