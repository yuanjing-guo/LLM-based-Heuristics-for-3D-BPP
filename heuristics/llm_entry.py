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
        except (SyntaxError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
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

    def __init__(self, expression):
        super().__init__()
        from heuristics.llm_based.validation import parse_score

        self.tree, self.policy_sha256 = parse_score(expression)
        self.name = "astra_" + self.policy_sha256[:12]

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
        best, action = -np.inf, None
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
            scores = np.broadcast_to(evaluate_score(self.tree, features), x.shape)
            i = int(np.argmax(scores))
            if scores[i] > best:
                best = scores[i]
                action = (slot, rotation, int(x[i]), int(y[i]))
        if action is None:
            raise NoFeasiblePlacement
        return action
