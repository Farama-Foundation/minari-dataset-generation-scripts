"""Collect seeded FetchReach-v4 demonstrations in a local Minari dataset."""

import argparse
from importlib.metadata import version

import gymnasium as gym
import gymnasium_robotics
import minari
import numpy as np
from minari.storage import get_dataset_path

ENV_ID = "FetchReach-v4"


def reach_action(obs):
    """Move toward the goal using the three Cartesian action components."""
    # Fetch scales each Cartesian action component by 0.05 metres.
    delta = obs["desired_goal"] - obs["achieved_goal"]
    action = np.zeros(4, dtype=np.float32)
    action[:3] = np.clip(delta / 0.05, -1, 1)
    return action


class FetchStepData(minari.StepDataCallback):
    def __call__(self, env, obs, info, **kwargs):
        # Fetch supplies is_success only on step. Minari also needs it at reset.
        if kwargs.get("action") is None:
            distance = np.linalg.norm(obs["desired_goal"] - obs["achieved_goal"])
            success = np.float32(distance < env.unwrapped.distance_threshold)
            info = {**info, "is_success": success}
        return super().__call__(env, obs, info, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-id", default="fetch/reach/expert-v0")
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=0, help="First episode seed")
    parser.add_argument("--author")
    parser.add_argument("--author-email")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("Use a positive episode count and a non-negative seed")
    if get_dataset_path(args.dataset_id).exists():
        parser.error(f"{args.dataset_id} already exists. Choose a new --dataset-id")

    gym.register_envs(gymnasium_robotics)
    with minari.DataCollector(
        gym.make(ENV_ID), step_data_callback=FetchStepData, record_infos=True
    ) as env:
        successes = 0
        for seed in range(args.seed, args.seed + args.episodes):
            obs, _ = env.reset(seed=seed)
            while True:
                obs, _, terminated, truncated, info = env.step(reach_action(obs))
                if terminated or truncated:
                    successes += int(info["is_success"])
                    break

        dataset = env.create_dataset(
            dataset_id=args.dataset_id,
            eval_env=ENV_ID,
            expert_policy=reach_action,
            algorithm_name="Cartesian feedback controller",
            author=args.author,
            author_email=args.author_email,
            code_permalink="https://github.com/Farama-Foundation/minari-dataset-generation-scripts/tree/main/scripts/fetch",
            description=(
                f"FetchReach-v4 demonstrations with reset seeds {args.seed} through "
                f"{args.seed + args.episodes - 1}. The controller moves the gripper "
                "toward the goal and holds it there until the time limit."
            ),
            requirements=[
                f"{name}=={version(name)}"
                for name in ("gymnasium", "gymnasium-robotics", "mujoco", "numpy")
            ],
        )
        print(f"Saved {dataset.total_steps} steps to {args.dataset_id}")
        print(f"Final-step successes: {successes}/{dataset.total_episodes}")


if __name__ == "__main__":
    main()
