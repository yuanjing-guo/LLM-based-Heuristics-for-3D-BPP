"""MuJoCo tetrahedral solids in pallet-local coordinates, in metres."""

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from envs.contact import (
    FLEX_CONTACT,
    FLEX_DT,
    FLEX_DURATION,
    FLEX_GRID,
    FLEX_RADIUS,
    HARD_THRESHOLD,
    flex_failure,
)
from envs.geometry import mesh_columns


@dataclass(frozen=True)
class Solid:
    center: np.ndarray
    dimensions: np.ndarray
    material: dict


def _numbers(values):
    return " ".join(map(str, values))


def _model(solids, pallet, grid, dt):
    root = ET.Element("mujoco")
    ET.SubElement(root, "option", timestep=str(dt), solver="CG", iterations="25")
    plugin = "mujoco.elasticity.solid"
    ET.SubElement(ET.SubElement(root, "extension"), "plugin", plugin=plugin)
    ET.SubElement(ET.SubElement(root, "visual"), "global", offwidth="1280", offheight="720")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 1", dir="0 0 -1")
    contact = {k: _numbers(v) for k, v in FLEX_CONTACT.items()}
    w, d, h = pallet
    ET.SubElement(
        world,
        "geom",
        type="box",
        size=_numbers(np.array(pallet) / 2),
        pos=_numbers([w / 2, d / 2, -h / 2]),
        rgba=".3 .35 .4 1",
        **contact,
    )
    for bid, solid in solids.items():
        cfg = solid.material
        spacing = (solid.dimensions - 2 * FLEX_RADIUS) / (grid - 1)
        flex = ET.SubElement(
            world,
            "flexcomp",
            name=f"box_{bid}",
            type="grid",
            dim="3",
            count=_numbers([grid] * 3),
            spacing=_numbers(spacing),
            pos=_numbers(solid.center),
            radius=str(FLEX_RADIUS),
            mass=str(np.prod(solid.dimensions) * cfg["density"]),
            rgba=".95 .66 .32 1" if cfg["softness"] > HARD_THRESHOLD else ".19 .55 .65 1",
        )
        ET.SubElement(
            flex,
            "contact",
            selfcollide="none",
            internal="false",
            friction=_numbers(cfg["friction"]),
            **contact,
        )
        elastic = ET.SubElement(flex, "plugin", plugin=plugin)
        for key in ("young", "poisson", "damping"):
            ET.SubElement(elastic, "config", key=key, value=str(cfg[key]))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class FlexScene:
    """Compile only active boxes. Restore each retained node's displacement and velocity."""

    def __init__(self, pallet, grid=FLEX_GRID, dt=FLEX_DT):
        self.pallet = pallet
        self.grid = grid
        self.dt = dt
        self.solids = {}
        self.peak_strain = 0.0
        self.strains = {}
        self.failure = None
        self.failure_box = None
        self.model = self.data = None

    def _rebuild(self, solids):
        model = _model(solids, self.pallet, self.grid, self.dt)
        data = mujoco.MjData(model)
        count = len(solids)
        if self.data is not None:
            data.time = self.data.time
            old = {bid: i for i, bid in enumerate(self.solids)}
            for i, bid in enumerate(solids):
                if bid in old:
                    for key in ("qpos", "qvel", "qacc_warmstart"):
                        prev = getattr(self.data, key).reshape(len(old), -1)
                        getattr(data, key).reshape(count, -1)[i] = prev[old[bid]]
        self.solids = solids
        self.model, self.data = model, data
        mujoco.mj_forward(model, data)
        if count:
            self.rest = model.body_pos[1:].reshape(count, -1, 3)
            # MuJoCo stores negatively oriented grid tetrahedra.
            self.elements = model.flex_elem.reshape(count, -1, 4)[0][:, [0, 2, 1, 3]]
            self.shell = model.flex_shell.reshape(count, -1, 3)[0]
            self.limits = np.array([s.material["critical_strain"] for s in solids.values()])

    def settle(self, add=None, remove=None):
        solids = self.solids.copy()
        if add is not None:
            solids.update([add])
        if remove is not None:
            del solids[remove]
        self._rebuild(solids)
        self.strains = {}
        self.failure = self.failure_box = None
        if not solids:
            return True
        model, data = self.model, self.data
        start = data.time
        steps = round(FLEX_DURATION / self.dt)
        # Inspect the integrated state every millisecond, including the final step.
        block = max(1, round(0.001 / self.dt))
        for i in range(0, steps, block):
            end = min(i + block, steps)
            try:
                mujoco.mj_step(model, data, nstep=end - i)
            except mujoco.FatalError:
                self.failure = "simulation_error"
                break
            if (
                data.warning.number.any()
                or not np.isfinite(data.qvel).all()
                or abs(data.time - start - end * self.dt) > 1e-8
            ):
                self.failure = "simulation_error"
                break
            points = self.rest + data.qpos.reshape(self.rest.shape)
            self.failure, strain = flex_failure(self.rest, points, self.limits, self.elements)
            if strain is not None:
                self.peak_strain = max(self.peak_strain, float(strain.max()))
                self.strains = dict(zip(solids, strain.tolist()))
            if self.failure:
                if self.failure == "compression_failure":
                    self.failure_box = list(solids)[int(np.argmax(strain / self.limits))]
                break
        if self.failure != "simulation_error":
            mujoco.mj_forward(model, data)
            if data.warning.number.any() or not np.isfinite(data.flexvert_xpos).all():
                self.failure = "simulation_error"
                self.failure_box = None
        return self.failure is None

    @property
    def vertices(self):
        return self.data.flexvert_xpos.reshape(len(self.solids), -1, 3)

    def replay_mesh(self):
        """Return the solver state, including uncommitted failed placements."""
        valid = self.failure != "simulation_error"
        fields = {
            "solver_valid": np.asarray(valid),
            "solver_ids": np.asarray(list(self.solids), dtype=int),
        }
        if valid and self.solids:
            fields.update(
                vertices=self.vertices.copy(),
                rest=self.rest.copy(),
                elements=self.elements.copy(),
            )
            fields["strain"] = np.asarray([self.strains.get(bid, 0.0) for bid in self.solids])
        return fields

    def columns(self, shape, pitch):
        for bid, points in zip(self.solids, self.vertices):
            yield bid, mesh_columns(points, self.shell, shape, pitch, FLEX_RADIUS)

    def frame(self):
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [self.pallet[0] / 2, self.pallet[1] / 2, 0.075]
        camera.azimuth, camera.elevation, camera.distance = 115, -32, 0.5
        with mujoco.Renderer(self.model, height=720, width=1280) as renderer:
            renderer.update_scene(self.data, camera=camera)
            return renderer.render()
