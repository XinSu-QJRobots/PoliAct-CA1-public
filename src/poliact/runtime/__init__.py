"""Episode runtime bridging poliact_harness (sim.sock), offline H5 replay, and visual diagnostics."""
from .bridge import SandboxRobotIO
from .context import Budget, EpisodeContext, EvidenceLog, RuntimeLimits
from .render import annotate_candidates, build_filmstrip, to_pil
from .replay import H5Episode, camera_to_world, list_h5_episodes, load_h5_episode, load_observation, save_observation

__all__ = [
    "Budget",
    "EpisodeContext",
    "EvidenceLog",
    "H5Episode",
    "RuntimeLimits",
    "SandboxRobotIO",
    "annotate_candidates",
    "build_filmstrip",
    "camera_to_world",
    "list_h5_episodes",
    "load_h5_episode",
    "load_observation",
    "save_observation",
    "to_pil",
]
