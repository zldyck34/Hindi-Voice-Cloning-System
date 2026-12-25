"""Uploads an exported dataset folder to the Hugging Face Hub."""
from __future__ import annotations

from pathlib import Path


def upload_to_hf_hub(
    dataset_dir: str | Path,
    repo_id: str,
    token: str | None = None,
    private: bool = True,
) -> str:
    """Create Hugging Face dataset repository and upload formatted files."""
    from huggingface_hub import HfApi

    p = Path(dataset_dir)
    if not (p / "metadata.csv").exists() or not (p / "audio").exists():
        raise FileNotFoundError(f"Dataset directory {p} does not contain metadata.csv and audio/ folder.")

    api = HfApi(token=token)

    user_info = api.whoami()
    token_role = user_info.get("auth", {}).get("accessToken", {}).get("role")
    if token_role == "read":
        raise PermissionError(
            f"Your current Hugging Face token '{user_info.get('auth', {}).get('accessToken', {}).get('displayName')}' "
            "has 'read' permission only.\n"
            "To create repositories and upload datasets, a token with 'write' permission is required.\n"
            "Please visit https://huggingface.co/settings/tokens to generate a Write token,\n"
            "then pass it via --token <YOUR_TOKEN> or set the HF_TOKEN environment variable."
        )

    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)

    api.upload_folder(
        folder_path=str(p),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Sync voice-cloned dataset",
    )

    return f"https://huggingface.co/datasets/{repo_id}"
