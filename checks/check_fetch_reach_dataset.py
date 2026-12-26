"""Replay a local FetchReach dataset using the recorded seeds and actions."""

import argparse

import minari
import numpy as np


def check_replay(dataset):
    metadata = dataset.storage.get_episode_metadata(dataset.episode_indices)
    successes = 0
    with dataset.recover_environment() as env:
        assert env.spec.id == "FetchReach-v4"
        for episode, meta in zip(dataset, metadata, strict=True):
            seed = meta["seed"]
            assert len(episode) == env.spec.max_episode_steps, seed
            obs, _ = env.reset(seed=seed)
            observations = [obs]
            distance = np.linalg.norm(obs["desired_goal"] - obs["achieved_goal"])
            success = [distance < env.unwrapped.distance_threshold]
            for i, action in enumerate(episode.actions):
                assert env.action_space.contains(action), (seed, i)
                obs, reward, terminated, truncated, info = env.step(action)
                assert reward == episode.rewards[i], (seed, i)
                assert terminated == episode.terminations[i], (seed, i)
                assert truncated == episode.truncations[i], (seed, i)
                observations.append(obs)
                success.append(info["is_success"])

            for key in obs:
                np.testing.assert_allclose(
                    episode.observations[key],
                    [step[key] for step in observations],
                    atol=1e-8,
                    err_msg=f"{key} differs for seed {seed}",
                )
            np.testing.assert_array_equal(episode.infos["is_success"], success)
            successes += int(success[-1])
    print(
        f"Replayed {dataset.total_steps} steps. Final-step successes: {successes}/{len(dataset)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_id")
    args = parser.parse_args()
    check_replay(minari.load_dataset(args.dataset_id))
