"""Bind colocated TP=1 SGLang actors to their rollout worker's GPU before imports."""

import os

from verl.utils.device import get_visible_devices_keyword
from verl.workers.rollout.replica import RolloutMode, RolloutReplicaRegistry


def register_sglang_tp1_affinity() -> None:
    """Keep the original rollout replica behavior while setting Ray actor affinity early."""
    native = RolloutReplicaRegistry.get("sglang")
    device_key = get_visible_devices_keyword()

    class DevicePinnedReplica(native):
        _pinned_device: str | None = None

        async def launch_servers(self):
            if (
                self.world_size == 1
                and self.rollout_mode == RolloutMode.HYBRID
                and not os.environ.get(f"RAY_EXPERIMENTAL_NOSET_{device_key}")
            ):
                visible = await self.workers[0].__ray_call__.remote(
                    lambda self: os.environ.get(device_key, "")
                )
                if visible.isdecimal():
                    self._pinned_device = visible
            await super().launch_servers()

        def _get_server_env_vars(self, node_ids):
            env = super()._get_server_env_vars(node_ids)
            if self._pinned_device is not None:
                env[device_key] = self._pinned_device
            return env

    RolloutReplicaRegistry.register("sglang", lambda: DevicePinnedReplica)
