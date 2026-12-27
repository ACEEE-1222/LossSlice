"""Run the opt-in LossSlice veRL trainer using veRL's task-runner extension."""

import os
from pathlib import Path

import hydra
import ray
from verl.trainer import main_ppo


@ray.remote
class LossSliceRunner:
    def run(self, config):
        from . import verl_metrics  # noqa: F401

        if os.environ.get("LOSSSLICE_SGLANG_PIN_TP1") == "1":
            from .sglang_affinity import register_sglang_tp1_affinity

            register_sglang_tp1_affinity()

        official = main_ppo.TaskRunnerV1.__ray_metadata__.modified_class()
        return official.run(config)


@hydra.main(
    config_path=str(Path(main_ppo.__file__).parent / "config"),
    config_name="ppo_trainer",
    version_base=None,
)
def main(config):
    main_ppo.auto_set_device(config)
    main_ppo.validate_config(
        config=config,
        use_reference_policy=main_ppo.need_reference_policy(config),
        use_critic=main_ppo.need_critic(config),
    )
    main_ppo.run_ppo(config, task_runner_class=LossSliceRunner)


if __name__ == "__main__":
    main()
