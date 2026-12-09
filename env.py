"""Execute discrete placements and score committed, stable occupied volume."""

import copy
import os
from datetime import datetime

import gymnasium as gym
import imageio
import numpy as np
import robosuite.utils.transform_utils as T
from gymnasium import spaces
from robosuite import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string
from robosuite.utils.transform_utils import convert_quat

from envs.contact import SETTLE_STEPS, contact_parameters, stable_poses
from envs.deformable import FlexScene, Solid
from envs.geometry import ORDERS, grid_size, landing_height, place_action
from envs.geometry import (
    encode_choice_to_action_logits as encode_choice_to_action_logits,
)
from helpers.task_config import TaskConfig
from heuristics.feasibility import FeasibilityChecker, RemovalFeasibilityChecker

# Utilities


def resolve_video_path(path: str | None) -> str | None:
    """Append timestamp to a video path and ensure parent folder exists."""
    if path is None:
        return None
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    base, ext = os.path.splitext(path)
    ext = ext or ".mp4"
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    return f"{base}__{timestamp}{ext}"


def quat_xyzw_from_order(order_id: int) -> np.ndarray:
    """Return target quaternion (xyzw) for the 6 discrete orientations."""
    if order_id == 0:
        rotm = np.eye(3)
    elif order_id == 1:
        rotm = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    elif order_id == 2:
        rotm = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    elif order_id == 3:
        rotm = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    elif order_id == 4:
        rotm = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    elif order_id == 5:
        rotm = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    else:
        raise ValueError(f"Invalid order_id: {order_id}")

    # robosuite T.mat2quat returns xyzw
    return T.mat2quat(rotm).astype(np.float32)


def compute_utilization_volume(pallet_obs_density: np.ndarray) -> dict[str, float]:
    """Volume utilization util = occupied_voxels / (X*Y*H)."""
    if pallet_obs_density.ndim != 3:
        raise ValueError(f"pallet_obs_density must be (X,Y,H), got {pallet_obs_density.shape}")

    X, Y, H = pallet_obs_density.shape
    occ = pallet_obs_density > 0

    V_boxes = float(occ.sum())
    V_bin = float(X * Y * H)
    util = float(V_boxes / max(V_bin, 1.0))

    return {
        "util": util,
        "V_boxes_bins3": V_boxes,
        "V_bin_bins3": V_bin,
        "X": float(X),
        "Y": float(Y),
        "H": float(H),
    }


# Core Environment


class BoxPlanning(SingleArmEnv):
    """
    Pure-execution env:
    - PLACE actions or archived logits -> discrete (box_index, rot_id, x, y)
    - env computes z from pallet occupancy
    - teleports the box, runs physics, checks stability, updates state

    Physics-aware obs:
      - obs["pallet_obs_softness"] : voxel field (X,Y,H)
      - obs["buffer_physics"]      : per-slot [softness, friction_mu]
    """

    def __init__(
        self,
        save_video_path: str | None = None,
        init_box_pose_path: str | None = None,
        control_freq: int = 20,
        horizon: int = 100,
        ignore_done: bool = True,
        physics_mode: str | None = None,
        expose_physics_obs: bool = True,
    ):
        self.physics_mode = "rigid" if physics_mode is None else physics_mode.lower().strip()
        if self.physics_mode not in ("soft", "rigid", "deformable"):
            raise ValueError(f"Unknown contact mode: {physics_mode}")
        self.expose_physics_obs = bool(expose_physics_obs)

        self.table_full_size = TaskConfig.table.full_size
        self.table_friction = TaskConfig.table.friction
        self.table_offset = np.array(TaskConfig.table.offset, dtype=np.float32)

        self.pallet_size = np.array(TaskConfig.pallet.size, dtype=np.float32)
        self.pallet_position = self.table_offset + np.array(
            TaskConfig.pallet.relative_table_displacement, dtype=np.float32
        )

        self.N_visible_boxes = int(TaskConfig.buffer_size)
        self.max_pallet_height = int(TaskConfig.pallet.max_pallet_height)
        self.bin_size = float(TaskConfig.bin_size)
        self.pallet_size_discrete = grid_size(self.pallet_size[:2], self.bin_size)  # (X, Y)
        self.n_properties = int(TaskConfig.box.n_properties)
        self.n_box_types = int(TaskConfig.box.n_type)

        self.n_physics_properties = 2  # [softness, friction_mu]

        self.feasibility = FeasibilityChecker(*self.pallet_size_discrete, self.max_pallet_height)
        self.step_counter = 0
        self.verbose = True
        self.record_transitions = True

        self.init_box_pose_path = init_box_pose_path

        self.save_video = save_video_path is not None
        self.writer = None
        self.video_path = resolve_video_path(save_video_path)

        self.flex = None
        if self.physics_mode == "deformable":
            if init_box_pose_path is not None:
                raise ValueError("Rigid staging poses are not supported for FEM")
            self.flex = FlexScene(self.pallet_size)
            self._setup_boxes()
        else:
            self._init_rigid(control_freq, horizon, ignore_done)
        if self.save_video:
            try:
                self.writer = imageio.get_writer(self.video_path, fps=control_freq)
            except Exception:
                self.close()
                raise
            print(f"[Video] Saving to: {self.video_path}")

    def _init_rigid(self, control_freq, horizon, ignore_done):
        controller_configs = load_controller_config(
            custom_fpath=os.path.join(os.path.dirname(__file__), "helpers", "controller.json")
        )

        super().__init__(
            robots=["Panda"],
            controller_configs=controller_configs,
            initialization_noise=None,
            horizon=horizon,
            has_renderer=False,
            has_offscreen_renderer=self.save_video,
            use_camera_obs=self.save_video,
            control_freq=control_freq,
            ignore_done=ignore_done,
        )

        # No controller runs during direct placement. Keep the idle arm at rest.
        model = self.sim.model
        for index in range(model.nbody):
            if (model.body_id2name(index) or "").startswith(("robot", "gripper")):
                model.body_gravcomp[index] = 1.0
        self._initial_state = self.sim.get_state()

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            if self.writer is not None:
                self.writer.close()
        finally:
            if self.flex is None:
                super().close()

    # Model construction

    def create_box(self, box_type: int, box_name: str) -> BoxObject:
        cfg = TaskConfig.box.type_dict[box_type]
        obj = BoxObject(
            name=box_name,
            size=cfg["size"],
            material=cfg["material"],
            friction=cfg["friction"],
            density=cfg["density"],
            **contact_parameters(self.physics_mode, cfg["softness"]),
        )
        # Compile gravity compensation into the model for off-pallet staging.
        obj.get_obj().set("gravcomp", "1")
        return obj

    def _load_model(self):
        super()._load_model()

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        self._load_boxes()

        self.pallet = BoxObject(
            name="pallet",
            joints=None,
            **contact_parameters("rigid", 1.0),
            size=self.pallet_size / 2,
            material=TaskConfig.pallet.material,
        )
        self.pallet.get_obj().set("pos", array_to_string(self.pallet_position))

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self.pallet] + [obj for sub in self.box_obj_list for obj in sub],
        )

    def _load_boxes(self):
        self.total_box_number = 0
        self.box_obj_list = []
        self.lane_width = 0.1 + 2 * max(max(t["size"]) for t in TaskConfig.box.type_dict.values())
        for i, cfg in TaskConfig.box.type_dict.items():
            group = []
            for j in range(cfg["count"]):
                obj = self.create_box(i, f"{i}_{j}")
                obj.get_obj().set(
                    "pos", array_to_string(self.staging_position(self.total_box_number))
                )
                group.append(obj)
                self.total_box_number += 1
            self.box_obj_list.append(group)
        if self.init_box_pose_path is not None:
            poses = np.load(self.init_box_pose_path, allow_pickle=False)
            if poses.shape != (self.total_box_number, 7) or not np.isfinite(poses).all():
                raise ValueError("Expected one finite xyz + xyzw pose per box")
            self.box_init_pose = poses

    def staging_position(self, index):
        return np.array([2.0 + self.lane_width * index, 0.0, 0.8])

    def park_box(self, box_id, lane):
        self.sim.model.body_gravcomp[box_id] = 1.0
        self.place_box(
            self.id_to_box_obj[box_id],
            self.staging_position(lane),
            np.array([0.0, 0.0, 0.0, 1.0]),
        )

    def _setup_references(self):
        super()._setup_references()

        self._setup_boxes()

    def _setup_boxes(self):
        self.boxes_ids = []
        self.materials = {}
        self.id_to_box_obj: dict[int, BoxObject] = {}

        self.id_to_properties: dict[int, np.ndarray] = {}

        # physics properties for obs
        self.id_to_softness: dict[int, float] = {}
        self.id_to_friction_mu: dict[int, float] = {}

        for i in range(self.n_box_types):
            box_type = i + 1
            cfg = TaskConfig.box.type_dict[box_type]

            softness_val = float(cfg.get("softness", 1.0))
            mu_val = float(cfg.get("friction", (1.0, 0.005, 0.0001))[0])

            for j in range(cfg["count"]):
                if self.flex is None:
                    box_obj = self.box_obj_list[i][j]
                    box_id = self.sim.model.body_name2id(box_obj.root_body)
                    self.id_to_box_obj[box_id] = box_obj
                else:
                    box_id = len(self.boxes_ids) + 1
                self.materials[box_id] = cfg

                self.boxes_ids.append(box_id)

                # properties: (half_size * 100) + (density / 1000)
                props = list(np.array(cfg["size"], dtype=np.float32) * 100.0) + [
                    float(cfg["density"]) / 1000.0
                ]
                self.id_to_properties[box_id] = np.array(props, dtype=np.float32)

                self.id_to_softness[box_id] = softness_val
                self.id_to_friction_mu[box_id] = mu_val

        self.total_box_number = len(self.boxes_ids)

    def sync_mesh(self):
        """Reproject current surfaces after loading or unloading, including previous boxes."""
        density = self.obs["pallet_obs_density"]
        labels = self.obs["pallet_obs_softness"]
        surface = self.obs["surface_height_m"]
        self.voxel_owner = np.full(density.shape, -1, np.int32)
        density.fill(0)
        labels.fill(0)
        surface.fill(0)
        self.mesh_mask = np.ones(len(self.boxes_on_pallet_id), dtype=np.int8)
        if not self.boxes_on_pallet_id:
            return
        columns = list(self.flex.columns(surface.shape, self.bin_size))
        levels = (np.arange(self.max_pallet_height) + 0.5) * self.bin_size
        for bid, (x, y, bottom, top) in columns:
            surface[x, y] = np.maximum(surface[x, y], top)
            rows, z = np.where((bottom[:, None] <= levels) & (levels < top[:, None]))
            indices = (x[rows], y[rows], z)
            self.voxel_owner[indices] = int(bid)
            density[indices] = self.id_to_properties[bid][3]
            if self.expose_physics_obs:
                labels[indices] = self.id_to_softness[bid]
        for i, (_, (x, y, _, top)) in enumerate(columns):
            self.mesh_mask[i] = bool(len(x) and np.all(surface[x, y] <= top + 1e-6))

    # Action decoding

    def target_center(self, x, y, z, size):
        origin = self.pallet_position + self.pallet_size * [-0.5, -0.5, 0.5]
        return origin + (np.array([x, y, z]) + size / 2) * self.bin_size

    def place_box(self, box_obj: BoxObject, target_pos: np.ndarray, target_quat_xyzw: np.ndarray):
        self.sim.data.set_joint_qpos(
            box_obj.joints[0],
            np.concatenate([target_pos, T.convert_quat(target_quat_xyzw, to="wxyz")]),
        )
        self.sim.data.set_joint_qvel(box_obj.joints[0], np.zeros(6))

    def settle(self, candidate=None):
        """Check all active poses after each integration step, including the last."""
        targets = dict(self.boxes_on_pallet_target_pose)
        if candidate is not None:
            targets.update([candidate])
        ids = list(targets)
        expected = np.asarray(list(targets.values()))
        self.sim.forward()
        for _ in range(SETTLE_STEPS):
            self.sim.step()
            self.sim.forward()
            if ids and not stable_poses(
                self.sim.data.body_xpos[ids], self.sim.data.body_xquat[ids], expected
            ):
                return False
        return True

    def get_box_pose(self, box_id: int) -> np.ndarray:
        if self.flex is not None:
            index = list(self.flex.solids).index(box_id)
            points = self.flex.vertices[index]
            rest = self.flex.rest[index]
            u, _, vt = np.linalg.svd((points - points.mean(0)).T @ (rest - rest.mean(0)))
            target = self.boxes_on_pallet_target_pose[box_id][3:]
            return np.r_[points.mean(0), T.mat2quat(u @ vt @ T.quat2mat(target))]
        box_pos = np.array(self.sim.data.body_xpos[box_id], dtype=np.float32)
        box_quat = convert_quat(
            np.array(self.sim.data.body_xquat[box_id], dtype=np.float32), to="xyzw"
        )
        return np.hstack((box_pos, box_quat))

    def update_obs_buffer(self) -> None:
        """
        Fill obs['buffer'] with properties of first N unplaced boxes (zero-padded).
        Also fill obs['buffer_physics'].
        """
        buf = np.zeros(self.N_visible_boxes * self.n_properties, dtype=np.float32)
        buf_phy = np.zeros(self.N_visible_boxes * self.n_physics_properties, dtype=np.float32)

        n = min(len(self.unplaced_box_ids), self.N_visible_boxes)
        for i in range(n):
            box_id = self.unplaced_box_ids[i]

            props = self.id_to_properties[box_id]
            buf[self.n_properties * i : self.n_properties * (i + 1)] = props

            if self.expose_physics_obs:
                softness = float(self.id_to_softness.get(box_id, 0.0))
                mu = float(self.id_to_friction_mu.get(box_id, 0.0))
                base = self.n_physics_properties * i
                buf_phy[base + 0] = softness
                buf_phy[base + 1] = mu

        self.obs["buffer"] = buf
        self.obs["buffer_physics"] = buf_phy

    def save_frame(self):
        if not self.save_video:
            return
        if self.flex is not None:
            if self.flex.failure != "simulation_error":
                self.writer.append_data(self.flex.frame())
            return
        self._update_observables()
        img = self.sim.render(height=720, width=1280, camera_name="frontview")[::-1]
        self.writer.append_data(img)

    def record_pallet(
        self,
        box_id: int,
        rot_id: int,
        target_quat: np.ndarray,
        size_after_rotate: np.ndarray,
    ) -> dict:
        rec = {
            "pallet_config": copy.deepcopy(self.boxes_on_pallet_target_pose),
            "pallet_obs_density": self.obs["pallet_obs_density"].copy(),
            "to_place_id": int(box_id),
            "rot_id": int(rot_id),
            "to_place_quat": target_quat.copy(),  # xyzw
            "size_after_rotate": size_after_rotate.copy(),
            "to_place_density": float(self.id_to_properties[box_id][3]),
        }
        if self.flex is not None:
            rec["surface_height_m"] = self.obs["surface_height_m"].copy()
        if "pallet_obs_softness" in self.obs:
            rec["pallet_obs_softness"] = self.obs["pallet_obs_softness"].copy()
            rec["to_place_softness"] = float(self.id_to_softness.get(box_id, 0.0))
        return rec

    # Reward

    def reward_func(self, termination_reason: int) -> tuple[float, dict]:
        reason = termination_reason
        if self.flex is not None and self.flex.failure in (
            "compression_failure",
            "simulation_error",
        ):
            reason = self.flex.failure
        info = {
            "termination_reason": reason,
            "physics_mode": str(self.physics_mode),
            "expose_physics_obs": int(self.expose_physics_obs),
        }

        if self.flex is not None:
            info.update(
                peak_strain=self.flex.peak_strain,
                box_strains=self.flex.strains.copy(),
                failure_box=self.flex.failure_box,
            )
        if reason == "simulation_error":
            info["error"] = "Invalid FEM state or MuJoCo solver warning"
        if reason in (2, 3, "compression_failure"):
            metrics = compute_utilization_volume(self.obs["pallet_obs_density"])
            r = float(metrics["util"])
            info.update(metrics)
        else:
            r = 0.0

        info["reward_util_final"] = float(r)
        return float(r), info

    # Reset / Reinit

    def reinit(self, rng: np.random.Generator) -> dict:
        self.step_counter = 0
        self.unplaced_box_ids = self.boxes_ids.copy()
        # Shuffle first to preserve the arrival order for existing episode seeds.
        rng.shuffle(self.unplaced_box_ids)
        if self.flex is not None:
            self.flex = FlexScene(self.pallet_size)
        else:
            self.sim.reset()
            self.sim.set_state(self._initial_state)
            for lane, box_id in enumerate(self.unplaced_box_ids):
                self.park_box(box_id, lane)
            if hasattr(self, "box_init_pose"):
                self._reset_boxes_to_init_pose_if_available()
            self.sim.forward()

        X, Y = int(self.pallet_size_discrete[0]), int(self.pallet_size_discrete[1])

        self.obs = {
            "pallet_obs_density": np.zeros((X, Y, self.max_pallet_height), dtype=np.float32),
            "pallet_obs_softness": np.zeros((X, Y, self.max_pallet_height), dtype=np.float32),
            "buffer": np.zeros((self.N_visible_boxes * self.n_properties,), dtype=np.float32),
            "buffer_physics": np.zeros(
                (self.N_visible_boxes * self.n_physics_properties,), dtype=np.float32
            ),
        }

        self.update_obs_buffer()

        self.footprints = []
        self.boxes_on_pallet_id = []
        self.boxes_on_pallet_target_pose = {}
        if self.flex is not None:
            self.obs["surface_height_m"] = np.zeros((X, Y), dtype=np.float32)
            self.mesh_mask = np.empty(0, np.int8)
        return self.obs

    def _reset_boxes_to_init_pose_if_available(self):
        if not hasattr(self, "box_init_pose"):
            return
        for i in range(self.total_box_number):
            box_id = self.boxes_ids[i]
            init_pose = np.array(self.box_init_pose[i], dtype=np.float32)  # xyz + quat(xyzw)
            box_obj = self.id_to_box_obj[box_id]
            self.place_box(box_obj, init_pose[:3], init_pose[3:])

    # Step

    def invalid(self, message):
        return (
            self.obs,
            0.0,
            True,
            {"termination_reason": "invalid_action", "error": message},
        )

    def step(self, action):
        self.step_counter += 1
        try:
            _, slot, rot, x, y = map(
                int,
                place_action(action, self.N_visible_boxes, *self.pallet_size_discrete),
            )
        except (ValueError, TypeError) as exc:
            return self.invalid(str(exc))
        if slot >= len(self.unplaced_box_ids):
            return self.invalid("Empty buffer slot")

        bid = self.unplaced_box_ids[slot]
        size = grid_size(2 * np.asarray(self.materials[bid]["size"]), self.bin_size)[ORDERS[rot]]
        dx, dy, dz = map(int, size)
        if not self.feasibility.is_within_pallet(x, y, dx, dy):
            return self.invalid("Footprint outside pallet")
        pallet = self.obs["pallet_obs_density"]
        z = landing_height(pallet, x, y, dx, dy)
        if not self.feasibility.height_ok(z, dz):
            return self.invalid("Height exceeds pallet limit")
        if not self.feasibility.supported(pallet, x, y, dx, dy, z):
            return self.invalid("Insufficient support")

        if getattr(self, "trace_enabled", False):
            patch = pallet[x : x + dx, y : y + dy]
            labels = self.obs["pallet_obs_softness"][x : x + dx, y : y + dy]
            support = float(np.mean(patch[:, :, z - 1] > 0)) if z else 1.0
            weak = float(np.mean(labels[:, :, z - 1] > 0.5)) if z else 0.0
        quat = quat_xyzw_from_order(rot)
        if self.flex is not None:
            try:
                landing = self.feasibility.surface_landing(
                    self.obs["surface_height_m"], x, y, dx, dy, self.bin_size
                )
            except ValueError as exc:
                return self.invalid(str(exc))
            pos = (np.array([x, y, 0]) + size / 2) * self.bin_size
            pos[2] += landing
        else:
            pos = self.target_center(x, y, z, size)
        pose = np.concatenate([pos, quat])
        record = self.record_pallet(bid, rot, quat, size) if self.record_transitions else None
        if self.flex is not None:
            solid = Solid(pos, size * self.bin_size, self.materials[bid])
            stable = self.flex.settle(add=(bid, solid))
        else:
            self.sim.model.body_gravcomp[bid] = 0.0
            self.place_box(self.id_to_box_obj[bid], pos, quat)
            stable = self.settle((bid, pose))
        density = float(self.id_to_properties[bid][3])
        label = self.id_to_softness[bid]
        footprint = (x, y, z, dx, dy, dz)
        if stable:
            self.unplaced_box_ids.pop(slot)
            self.boxes_on_pallet_id.append(bid)
            self.boxes_on_pallet_target_pose[bid] = pose
            self.footprints.append(footprint)
            if self.flex is not None:
                self.sync_mesh()
            else:
                region = np.s_[x : x + dx, y : y + dy, z : z + dz]
                pallet[region] = density
                if self.expose_physics_obs:
                    self.obs["pallet_obs_softness"][region] = label
            self.update_obs_buffer()
        complete = len(self.boxes_on_pallet_id) == self.total_box_number
        reason = 2 if not stable else 3 if complete else 0
        reward, info = self.reward_func(reason)
        if self.flex is not None:
            info["landing_height_m"] = landing
        info.update(
            record_data=record,
            box_density=density,
            box_softness=label,
            box_weight_kg=float(np.prod(size * self.bin_size) * density * 1000),
            chosen_discrete=dict(box_buffer_index=slot, rot_id=rot, x=x, y=y, z=z),
        )
        if getattr(self, "trace_enabled", False):
            info["trace"] = {
                "action": [slot, rot, x, y, z],
                "size_cm": [dx, dy, dz],
                "mass_kg": round(info["box_weight_kg"], 4),
                "softness": label,
                "support": round(support, 3),
                "soft_support": round(weak, 3),
                "box": int(bid),
                "failure_box": info.get("failure_box"),
                "max_current_strain": round(
                    max(info.get("box_strains", {}).values(), default=0), 5
                ),
            }
        if stable:
            info["footprint"] = footprint
        if self.verbose:
            print(
                f"[Place] step={self.step_counter} slot={slot} rotation={rot} "
                f"footprint={footprint} stable={stable}"
            )
        self.save_frame()
        return self.obs, reward, bool(reason), info


class BoxPlanningEnvWrapper(gym.Env):
    """Gymnasium wrapper to standardize reset(seed=...) and step(...) signature."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        save_video_path: str | None = None,
        physics_mode: str | None = None,
        expose_physics_obs: bool = True,
    ):
        super().__init__()
        self.env = BoxPlanning(
            save_video_path=save_video_path,
            init_box_pose_path=None,
            physics_mode=physics_mode,
            expose_physics_obs=expose_physics_obs,
        )

        X, Y = (
            int(self.env.pallet_size_discrete[0]),
            int(self.env.pallet_size_discrete[1]),
        )
        H = int(self.env.max_pallet_height)
        N = int(self.env.N_visible_boxes)

        total = self.env.total_box_number
        self.action_space = spaces.Box(
            low=np.zeros(5, dtype=np.int32),
            high=np.array([0, N - 1, 5, X - 1, Y - 1], dtype=np.int32),
            dtype=np.int32,
        )
        obs_spaces = {
            "pallet_obs_density": spaces.Box(
                low=0.0,
                high=np.inf,
                shape=(X, Y, H),
                dtype=np.float32,
            ),
            "buffer": spaces.Box(
                low=0.0,
                high=np.inf,
                shape=(N * self.env.n_properties,),
                dtype=np.float32,
            ),
            "pallet_obs_softness": spaces.Box(
                low=0.0,
                high=np.inf,
                shape=(X, Y, H),
                dtype=np.float32,
            ),
            "buffer_physics": spaces.Box(
                low=0.0,
                high=np.inf,
                shape=(N * self.env.n_physics_properties,),
                dtype=np.float32,
            ),
        }
        obs_spaces.update(
            front_ids=spaces.Box(-1, max(self.env.boxes_ids), (N,), np.int32),
            pallet_ids=spaces.Box(-1, max(self.env.boxes_ids), (total,), np.int32),
            pallet_count=spaces.Discrete(total + 1),
            pallet_footprints=spaces.Box(0, max(X, Y, H), (total, 6), np.int32),
            removable_mask=spaces.MultiBinary(total),
        )
        if self.env.flex is not None:
            obs_spaces["surface_height_m"] = spaces.Box(0, np.inf, (X, Y), np.float32)
        self.observation_space = spaces.Dict(obs_spaces)

    def _observe(self):
        env = self.env
        total = env.total_box_number
        n = self.N_visible_boxes
        count = len(env.footprints)
        front = np.full(n, -1, np.int32)
        ids = np.full(total, -1, np.int32)
        boxes = np.zeros((total, 6), np.int32)
        mask = np.zeros(total, np.int8)
        front[: min(n, len(env.unplaced_box_ids))] = env.unplaced_box_ids[:n]
        ids[:count] = env.boxes_on_pallet_id
        if count:
            boxes[:count] = env.footprints
            if getattr(self, "allow_removal", False):
                mask[:count] = (
                    env.mesh_mask
                    if env.flex is not None
                    else RemovalFeasibilityChecker.compute_removable_mask(
                        env.obs["pallet_obs_density"], env.footprints
                    )
                )
        env.obs.update(
            front_ids=front,
            pallet_ids=ids,
            pallet_count=np.int64(count),
            pallet_footprints=boxes,
            removable_mask=mask,
        )
        # A policy must not mutate the simulator or a previous observation.
        return {key: value.copy() for key, value in env.obs.items()}

    def step(self, action):
        _, reward, done, info = self.env.step(action)
        truncated = False
        return self._observe(), reward, done, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.env.reinit(rng=self.np_random)
        return self._observe(), {}

    def close(self):
        self.env.close()

    @property
    def pallet_size_discrete(self):
        return self.env.pallet_size_discrete

    @property
    def N_visible_boxes(self):
        return self.env.N_visible_boxes
