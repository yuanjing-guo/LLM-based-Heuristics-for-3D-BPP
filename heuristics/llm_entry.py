"""Generate once per task context and reuse the policy across episode seeds."""

import hashlib
import os

import numpy as np

from heuristics.base import BaseHeuristic
from heuristics.feasibility import NoFeasiblePlacement
from heuristics.floor_building import FloorBuilding
from heuristics.llm_based.llm_based_function import generate_heuristic
from heuristics.llm_based.llm_interface import is_ollama


class LLMBasedHeuristic(BaseHeuristic):
    name = "llm_based"

    def __init__(self):
        super().__init__()
        self.api_url = os.getenv("LLM_API_URL", "https://api.deepseek.com/v1/chat/completions")
        self.api_key = os.getenv("LLM_API_KEY", "")
        default = "qwen_lora" if is_ollama(self.api_url) else "deepseek-chat"
        self.model = os.getenv("LLM_MODEL", default)
        self.state = {}
        self._context = None
        self._feedback_history = []
        self._policy = None
        self._fallback = FloorBuilding()
        self.current_code = None
        self.fallback_reason = None
        self.policy_sha256 = None

    @property
    def actual_policy(self):
        return self._fallback.name if self.fallback_reason else self.name

    def prepare(self, context):
        # A seed changes the arrival order, not the policy being benchmarked.
        task = {k: v for k, v in context.items() if k not in ("seed", "max_steps")}
        if self._context != task:
            self._context = task
            self.current_code = None
            self._generate()

    def get_current_code(self):
        return self.current_code

    def regenerate(self, feedback: str):
        if self._context is None:
            self._feedback_history.append(feedback)
            print("[LLM] Feedback queued until the first evaluation.")
            return
        self._generate(feedback)
        self._feedback_history.append(feedback)

    def reset(self):
        self.state = {}
        if self.fallback_reason:
            self._fallback.reset()
        elif self.current_code:
            # Generated functions may attach memory to themselves or their globals.
            self._compile(self.current_code)

    def _compile(self, code):
        namespace = {"np": np}
        exec(compile(code, "<llm_policy>", "exec"), namespace)
        self._policy = namespace["llm_policy"]

    def __call__(self, obs):
        if self.fallback_reason:
            return self._fallback(obs)
        if self._policy is None:
            raise RuntimeError("Call prepare with the current episode context before inference")
        action = self._policy(self, obs)
        if action is None:
            raise NoFeasiblePlacement
        return self._encode(action)

    def _encode(self, action):
        return self.encode_action_logits(*action)

    def _use_fallback(self, reason):
        self._policy = self.current_code = self.policy_sha256 = None
        self.fallback_reason = reason
        print(f"[LLM] {reason}. Using {self.actual_policy}.")

    def _generate(self, feedback=None):
        if not self.api_key and not is_ollama(self.api_url):
            return self._use_fallback("missing_api_key")
        try:
            code = generate_heuristic(
                self.api_url,
                self.api_key,
                self.model,
                self.current_code,
                feedback,
                list(self._feedback_history),
                run_context=self._context,
            )
            if not code:
                return self._use_fallback("generation_failed")
            # Live generation executes trusted Python. Keep it out of the source tree.
            self._compile(code)
        except (
            SyntaxError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
        ) as exc:
            return self._use_fallback(f"invalid_generation:{type(exc).__name__}")
        except OSError as exc:
            return self._use_fallback(f"request_failed:{type(exc).__name__}")
        self.fallback_reason = None
        self.current_code = code
        self.policy_sha256 = hashlib.sha256(code.encode()).hexdigest()


class MixedLLMHeuristic(LLMBasedHeuristic):
    """Generate an explicit PLACE/REMOVE policy using the live observation schema."""

    name = "llm_mixed"
    mixed = True

    def __init__(self):
        super().__init__()
        from heuristics.llm_archives.worked1 import Worked1

        self._fallback = Worked1()

    def _encode(self, action):
        return np.asarray(action)


class RankedExpression(BaseHeuristic):
    """Select a legal action using a frozen, validated model-generated expression."""

    def __init__(self, expression, *, study=False, removal=False, residual=None, max_steps=200):
        super().__init__()
        from heuristics.llm_based.validation import parse_score

        self.tree, self.policy_sha256 = parse_score(expression, study=study)
        self.study_features = study
        self.mixed = study
        self.allow_removal = removal
        self.gate = None
        self.delta = None
        if residual is not None:
            from heuristics.llm_based.validation import parse_joint, parse_residual

            if not study or not removal:
                raise ValueError("Residual policies require mixed actions")
            if "delta" in residual:
                self.delta, self.gate, self.rank, self.policy_sha256 = parse_joint(
                    self.policy_sha256, residual
                )
            else:
                self.gate, self.rank, self.policy_sha256 = parse_residual(self.policy_sha256, residual)
        self.max_steps = max_steps
        self.reset()
        self.name = "astra_" + self.policy_sha256[:12]

    def reset(self):
        self.rehandled = set()
        self.steps = 0
        self.removals = 0
        self.first_deviation = None
        self.first_place_change = None
        self.first_proactive_removal = None
        self.proactive_removals = 0

    def __call__(self, obs):
        from numpy.lib.stride_tricks import sliding_window_view

        from envs.geometry import heights
        from heuristics.llm_based.validation import evaluate_score

        pallet = obs["pallet_obs_density"]
        top = heights(pallet)
        surface = obs.get("surface_height_m", top * self.bin_size)
        soft = obs["pallet_obs_softness"] > 0.5
        buried = soft.any(axis=2)
        top_soft = np.take_along_axis(soft, np.maximum(top - 1, 0)[..., None], axis=2)[..., 0]
        fill = np.count_nonzero(pallet) / pallet.size
        if self.study_features:
            owners = obs["voxel_owner"]
            strain = np.zeros_like(pallet, dtype=float)
            for bid, ratio in obs["strain_ratio"].items():
                strain[owners == bid] = ratio
            column_strain = strain.max(axis=2)
        best, action = -np.inf, None
        base_best, base_action = -np.inf, None
        if self.delta is not None:
            feasible_slots = set()
            visible_max = max(
                (np.prod(self.props_to_size_bins(self.get_slot_props(obs, slot))) / 512
                 for slot in range(self.N) if not self.slot_is_empty(obs, slot)),
                default=0.0,
            )
        cache = {}
        for slot, rotation, dims, x, y, z in self.candidates(obs):
            dx, dy, dz = dims
            if dims not in cache:

                def patch(field):
                    return sliding_window_view(field, (dx, dy))[x, y]

                local = patch(top)
                supported = local == z[:, None, None]
                cache[dims] = {
                    "volume": dx * dy * dz / 512,
                    "area": dx * dy / 64,
                    "floor": (z == 0).astype(float),
                    "z": z / self.H,
                    "height": dz / self.H,
                    "support": supported.mean((1, 2)),
                    "weak": (supported & patch(top_soft)).mean((1, 2)),
                    "buried": patch(buried).mean((1, 2)),
                    "relief": np.ptp(patch(surface), axis=(1, 2)) * 100,
                    "gap": (z - local.mean((1, 2))) / self.H,
                    "edge": np.sum([x == 0, y == 0, x + dx == self.X, y + dy == self.Y], axis=0)
                    / 4,
                    "center": abs((x + dx / 2) / self.X - 0.5) + abs((y + dy / 2) / self.Y - 0.5),
                    "fill": fill,
                }
            mass = (
                float(self.get_slot_props(obs, slot)[3]) * 1000 * np.prod(dims) * self.bin_size**3
            )
            features = dict(
                cache[dims],
                mass=mass,
                pressure=mass * 25 / (dx * dy),
                soft=float(self.slot_physics(obs, slot)[0] > 0.5),
            )
            if self.study_features:
                if "strain" not in cache[dims]:
                    cache[dims]["strain"] = sliding_window_view(column_strain, (dx, dy))[x, y].max(
                        (1, 2)
                    )
                features.update(
                    remove=0.0,
                    strain=cache[dims]["strain"],
                    rehandled=float(int(obs["front_ids"][slot]) in self.rehandled),
                )
            scores = np.broadcast_to(evaluate_score(self.tree, features), x.shape)
            if self.delta is not None:
                feasible_slots.add(slot)
                base_index = int(np.argmax(scores))
                if scores[base_index] > base_best:
                    base_best = scores[base_index]
                    base_action = (0, slot, rotation, int(x[base_index]), int(y[base_index]))
                features.update(
                    visible_max=visible_max,
                    remaining=self.max_steps - self.steps,
                    removals=self.removals,
                )
                scores = scores + evaluate_score(self.delta, features)
            i = int(np.argmax(scores))
            if scores[i] > best:
                best = scores[i]
                action = (slot, rotation, int(x[i]), int(y[i]))
        if self.study_features and action is not None:
            action = (0, *action)
        if self.allow_removal:
            action_available = action is not None
            place_score = best if action_available else 0.0
            if self.gate is not None:
                # A positive gate admits a removal. Rank admitted boxes independently of B.
                best = -np.inf
            removable = np.flatnonzero(obs["removable_mask"])
            for index in removable:
                bid = int(obs["pallet_ids"][index])
                x, y, z, dx, dy, dz = map(int, obs["pallet_footprints"][index])
                region = np.s_[x : x + dx, y : y + dy]
                below = owners[region][:, :, :z]
                material = pallet[owners == bid]
                mass = (
                    float(material.mean()) * 1000 * dx * dy * dz * self.bin_size**3
                    if material.size
                    else 0.0
                )
                under = soft[region][:, :, :z]
                surface_under = owners[region][:, :, z - 1] if z else None
                features = dict(
                    remove=1.0,
                    rehandled=float(bid in self.rehandled),
                    strain=max(
                        (obs["strain_ratio"].get(int(k), 0.0) for k in np.unique(below)),
                        default=0.0,
                    ),
                    volume=dx * dy * dz / 512,
                    area=dx * dy / 64,
                    mass=mass,
                    pressure=mass * 25 / (dx * dy),
                    soft=float(np.any(soft[owners == bid])),
                    floor=float(z == 0),
                    z=z / self.H,
                    height=dz / self.H,
                    support=float((surface_under >= 0).mean()) if z else 1.0,
                    weak=float(under[:, :, -1].mean()) if z else 0.0,
                    buried=float(under.any(axis=2).mean()),
                    relief=float(np.ptp(surface[region]) * 100),
                    gap=0.0,
                    edge=sum((x == 0, y == 0, x + dx == self.X, y + dy == self.Y)) / 4,
                    center=abs((x + dx / 2) / self.X - 0.5) + abs((y + dy / 2) / self.Y - 0.5),
                    fill=fill,
                )
                if self.gate is not None:
                    features.update(
                        has_place=float(action_available),
                        place_score=place_score,
                        remaining=self.max_steps - self.steps,
                        removals=self.removals,
                    )
                    if self.delta is not None:
                        features.update(visible_max=visible_max, fit_count=len(feasible_slots))
                    if evaluate_score(self.gate, features) <= 0:
                        continue
                    score = float(evaluate_score(self.rank, features))
                else:
                    score = float(evaluate_score(self.tree, features))
                if score > best:
                    best, action = score, (1, int(index), 0, 0, 0)
            if self.gate is not None and action is None and removable.size:
                from core.context import PolicyStop

                raise PolicyStop
        if action is None:
            raise NoFeasiblePlacement
        self.steps += 1
        if self.delta is not None:
            # Compare with B on exactly the state used for this decision.
            if action != base_action and self.first_deviation is None:
                self.first_deviation = self.steps
            if action[0] == 0 and action != base_action and self.first_place_change is None:
                self.first_place_change = self.steps
            if action[0] == 1 and base_action is not None:
                self.proactive_removals += 1
                if self.first_proactive_removal is None:
                    self.first_proactive_removal = self.steps
        if self.allow_removal and action[0] == 1:
            self.removals += 1
            self.rehandled.add(int(obs["pallet_ids"][action[1]]))
        return action
