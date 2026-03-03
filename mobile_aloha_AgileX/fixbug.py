from huggingface_hub import HfApi

hub_api = HfApi()
hub_api.create_tag(
    repo_id="zhou410/Agilex_pi0_towel_fold",  # 你的数据集仓库
    tag="v2.0",                          # �� tag 名称，必须是 _version_
    repo_type="dataset"                       # 说明你打 tag 的是一个数据集
)
