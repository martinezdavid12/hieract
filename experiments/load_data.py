from huggingface_hub import snapshot_download

# login()  # if private
local_dir = "/home/ubuntu/datasets/masked_mri_local"

local_path = snapshot_download(
    repo_id="dahvid12/masked_mri_with_label",
    repo_type="dataset",
    local_dir=local_dir,
    local_dir_use_symlinks=False,  # real files, not symlinks
    tqdm_class=None                 # or keep the progress bar
)
print("Local snapshot at:", local_path)