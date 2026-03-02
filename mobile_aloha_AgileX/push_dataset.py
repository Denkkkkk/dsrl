from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# 本地路径或 repo-id 路径
dataset = LeRobotDataset("zhou410/Agilex_pi0_towel_fold2")  # 如果已经 consolidate
HF_TOKEN_PLACEHOLDER
# 推送到 Hugging Face
dataset.push_to_hub()