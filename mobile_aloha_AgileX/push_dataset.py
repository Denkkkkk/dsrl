import os

from huggingface_hub import login
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


def main() -> None:
    token = os.getenv("HF_TOKEN")
    if token:
        login(token=token, add_to_git_credential=True)
    else:
        # Reuse the local Hugging Face CLI session when HF_TOKEN is not set.
        login()

    # 本地路径或 repo-id 路径
    dataset = LeRobotDataset("zhou410/Agilex_pi0_towel_fold2")  # 如果已经 consolidate
    # 推送到 Hugging Face
    dataset.push_to_hub()


if __name__ == "__main__":
    main()
