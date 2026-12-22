"""Compatibility wrapper forwarding to ifg.data.generate_extra."""
from pathlib import Path

from ifg.config import get_settings
from ifg.data.generate_extra import generate as _generate, main

DATA_DIR: Path = get_settings().data_dir or Path(__file__).resolve().parent.parent / "data"


def generate(output_dir=None, config_path=None, seed=None):
    target = output_dir if output_dir is not None else DATA_DIR
    return _generate(output_dir=target, config_path=config_path, seed=seed)


if __name__ == "__main__":
    main()
