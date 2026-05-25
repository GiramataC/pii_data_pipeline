# def save_report(path, content):
#     with open(path, "w", encoding="utf-8") as f:
#         f.write(content)

"""
utils.py
--------
Shared utility functions used across pipeline modules.
"""

import logging
import os


def save_report(path: str, content: str) -> None:
    """Write *content* to *path*, creating intermediate directories as needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    logging.getLogger(__name__).info("Report saved → %s", path)


def setup_logging(log_level: int = logging.INFO) -> None:
    """
    Configure root logger to write timestamped entries to stdout.
    Call once at the top of pipeline.py before importing other modules.
    """
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )