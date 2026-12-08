"""Generate once per task context and reuse the policy across episode seeds."""
import hashlib
import os

import numpy as np

from heuristics.base import BaseHeuristic
from heuristics.floor_building import FloorBuilding
from heuristics.llm_based.llm_based_function import generate_heuristic


class LLMBasedHeuristic(BaseHeuristic):
    name = "llm_based"

    def __init__(self):
        super().__init__()
        self.api_url = os.getenv("LLM_API_URL", "https://api.deepseek.com/v1/chat/completions")
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.model = os.getenv("LLM_MODEL", "deepseek-chat")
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
        if self.fallback_reason:
            self._fallback.reset()

    def __call__(self, obs):
        if self.fallback_reason:
            return self._fallback(obs)
        if self._policy is None:
            raise RuntimeError("Call prepare with the current episode context before inference")
        return self.encode_action_logits(*self._policy(self, obs))

    def _use_fallback(self, reason):
        self._policy = self.current_code = self.policy_sha256 = None
        self.fallback_reason = reason
        print(f"[LLM] {reason}. Using {self.actual_policy}.")

    def _generate(self, feedback=None):
        if not self.api_key:
            return self._use_fallback("missing_api_key")
        try:
            code = generate_heuristic(
                self.api_url, self.api_key, self.model, self.current_code, feedback,
                list(self._feedback_history), run_context=self._context,
            )
            if not code:
                return self._use_fallback("generation_failed")
            # Live generation executes trusted Python. Keep it out of the source tree.
            namespace = {"np": np}
            exec(compile(code, "<llm_policy>", "exec"), namespace)
            self._policy = namespace["llm_policy"]
        except (SyntaxError, ValueError, TypeError, KeyError) as exc:
            return self._use_fallback(f"invalid_generation:{type(exc).__name__}")
        except OSError as exc:
            return self._use_fallback(f"request_failed:{type(exc).__name__}")
        self.fallback_reason = None
        self.current_code = code
        self.policy_sha256 = hashlib.sha256(code.encode()).hexdigest()
