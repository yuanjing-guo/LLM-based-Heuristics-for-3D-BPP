"""State shared by the terminal and local web demo. All scoring lives in core.runner."""

from pathlib import Path

from core import runner
from core.context import task_scope, validate_task
from core.registry import build_registry, reserved_name
from debug.storage import write_archive
from envs.contact import PROTOCOL


class DemoSession:
    """Keep live revisions for a single task and invalidate them when its schema changes."""

    choices = {
        "source": ("archive", "live"),
        "buffer": ("first", "full"),
        "unstack": ("off", "on"),
        "physics": ("rigid", "soft"),
        "observations": ("on", "off"),
    }

    def __init__(self, *, task=None, soft=False, expose_physics_obs=True, video_dir="video_demo"):
        self.task = dict(task or {})
        self.full_size = self.task.get("buffer_size", 5)
        self.video_dir = Path(video_dir)
        self.registry = build_registry()
        self._caps = {
            "source": "archive",
            "buffer": "full" if self.full_size > 1 and "buffer_size" in self.task else "first",
            "unstack": "off",
            "physics": "soft" if soft else "rigid",
            "observations": "on" if expose_physics_obs else "off",
        }
        self.reset()

    @property
    def policy_name(self):
        if self._caps["source"] == "archive":
            return "destacking_" + self._caps["unstack"]
        return "llm_mixed" if self._caps["unstack"] == "on" else "llm_based"

    @property
    def task_config(self):
        size = 1 if self._caps["buffer"] == "first" else self.full_size
        return validate_task(self.task, size)

    def capabilities(self):
        return {
            **self._caps,
            "protocol": PROTOCOL,
            "buffer_size": self.task_config["buffer_size"],
            "policy": self.policy_name,
        }

    def set_capability(self, key, value):
        if value not in self.choices.get(key, ()):
            raise ValueError(f"Unknown setting {key}={value}")
        if self._caps[key] != value:
            self._caps[key] = value
            self.reset()

    def reset(self):
        self._policy = None
        self._last_run = None

    def _active_policy(self):
        if self._policy is None:
            self._policy = self.registry[self.policy_name]()
        return self._policy

    def evaluate(self, *, seed, max_steps, video):
        self._last_run = None
        with task_scope(self.task_config):
            runner.seed_policy(seed)
            result = runner.run_episode_once(
                self._active_policy(),
                max_steps=max_steps,
                seed=seed,
                save_video=video,
                physics_mode=self._caps["physics"],
                expose_physics_obs=self._caps["observations"] == "on",
                video_dir=str(self.video_dir),
            )
        self._last_run = result
        return result

    def revise(self, feedback):
        if self._caps["source"] != "live":
            raise ValueError("Select the live model before sending feedback.")
        if not feedback.strip():
            raise ValueError("Feedback is empty.")
        with task_scope(self.task_config):
            policy = self._active_policy()
            policy.regenerate(feedback.strip())
        self._last_run = None
        if policy.fallback_reason:
            raise ValueError(f"Revision failed ({policy.fallback_reason}).")
        return "ready" if policy.get_current_code() else "queued"

    def save(self, name):
        if reserved_name(name, self.registry):
            raise ValueError("A policy already uses that name.")
        if (
            self._caps["source"] != "live"
            or self._policy is None
            or not self._policy.get_current_code()
        ):
            raise ValueError("No generated policy to save.")
        meta = {
            **self.capabilities(),
            "mixed": self._caps["unstack"] == "on",
            "task": self.task_config,
            "policy_sha256": self._policy.policy_sha256,
        }
        if self._last_run is not None:
            meta["seed"] = self._last_run.seed
        path = write_archive(name, self._policy.get_current_code(), meta=meta, overwrite=False)
        self.registry = build_registry()
        return path
