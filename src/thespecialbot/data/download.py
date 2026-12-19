"""Download the original source datasets into ``data/datasets``.

Kaggle archives are fetched through the official Kaggle CLI. Existing complete
folders are left untouched unless ``force=True`` is supplied.
"""

from __future__ import annotations

import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from thespecialbot.config import DATASETS_DIR


KAGGLE_DATASETS = {
    "player-scores": {
        "handle": "davidcariboo/player-scores",
        "required_files": (
            "appearances.csv",
            "club_games.csv",
            "clubs.csv",
            "competitions.csv",
            "game_events.csv",
            "game_lineups.csv",
            "games.csv",
            "players.csv",
            "transfers.csv",
        ),
    },
    "more-football-data": {
        "handle": "marwanmahmoud42/more-football-data",
        "required_files": (
            "game_events.csv",
            "game_lineups.csv",
            "games.csv",
            "national_teams.csv",
            "players.csv",
            "transfers.csv",
            "trophies.csv",
        ),
    },
}
MANAGER_HISTORY_URL = "https://managerhistory.com/data/snapshot.json"


class DatasetDownloadError(RuntimeError):
    """Raised when a source dataset could not be downloaded or verified."""


def _has_required_files(folder: Path, required_files: tuple[str, ...]) -> bool:
    return all((folder / filename).is_file() for filename in required_files)


def download_kaggle_dataset(
    handle: str,
    destination: Path,
    required_files: tuple[str, ...],
    *,
    force: bool = False,
) -> bool:
    """Download only missing Kaggle files; return whether anything was downloaded."""
    destination = Path(destination)
    if force and destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    missing = [
        filename for filename in required_files
        if force or not (destination / filename).is_file()
    ]
    if not missing:
        print(f"Already present; skipping Kaggle dataset {handle}.")
        return False

    for filename in missing:
        command = [
            "kaggle",
            "datasets",
            "download",
            "-d",
            handle,
            "-f",
            filename,
            "-p",
            str(destination),
            "--unzip",
        ]
        if force:
            command.append("--force")
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise DatasetDownloadError(
                "The Kaggle CLI is not installed. Install the project dependencies "
                "(which include 'kaggle') and retry."
            ) from exc
        except subprocess.CalledProcessError as exc:
            # CLI diagnostics are intentionally not echoed: avoid accidentally
            # exposing credential-related details from external command output.
            raise DatasetDownloadError(
                f"Kaggle download failed for {handle}/{filename}. Check Kaggle "
                "authentication, dataset access, and the network connection."
            ) from exc

        if not (destination / filename).is_file():
            raise DatasetDownloadError(
                f"Kaggle reported success for {handle}/{filename}, but the expected "
                f"file was not found in {destination}. Inspect the extracted layout."
            )

    print(f"Downloaded {len(missing)} file(s) from {handle} to {destination}.")
    return True


def download_managerhistory(
    destination: Path,
    *,
    force: bool = False,
    url: str = MANAGER_HISTORY_URL,
) -> bool:
    """Download the public ManagerHistory snapshot if it is not already present."""
    destination = Path(destination)
    snapshot_path = destination / "snapshot.json"
    if snapshot_path.is_file() and not force:
        print(f"Already present; skipping ManagerHistory snapshot at {snapshot_path}.")
        return False

    destination.mkdir(parents=True, exist_ok=True)
    temporary_path = snapshot_path.with_suffix(".json.tmp")
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "TheSpecialBot-data-preparation/0.1"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 200:
                raise DatasetDownloadError(
                    f"ManagerHistory returned HTTP {response.status}."
                )
            payload = response.read()
        if not payload:
            raise DatasetDownloadError("ManagerHistory returned an empty snapshot.")
        temporary_path.write_bytes(payload)
        # Validate JSON before replacing a previously downloaded snapshot.
        import json

        json.loads(payload.decode("utf-8"))
        temporary_path.replace(snapshot_path)
    except (urllib.error.URLError, TimeoutError, UnicodeDecodeError, ValueError) as exc:
        temporary_path.unlink(missing_ok=True)
        raise DatasetDownloadError(
            f"Could not download or validate ManagerHistory snapshot from {url}: {exc}"
        ) from exc

    print(f"Downloaded ManagerHistory snapshot to {snapshot_path}.")
    return True


def download_all_datasets(
    datasets_dir: Path = DATASETS_DIR,
    *,
    force: bool = False,
) -> None:
    """Download both Kaggle datasets and the ManagerHistory JSON snapshot."""
    datasets_dir = Path(datasets_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)

    for folder_name, definition in KAGGLE_DATASETS.items():
        download_kaggle_dataset(
            definition["handle"],
            datasets_dir / folder_name,
            definition["required_files"],
            force=force,
        )

    download_managerhistory(datasets_dir / "managerhistory", force=force)
