#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
paths.py — Centralized path resolution for the segmentation-gap-iad repo.

All scripts import from here so that no absolute machine-specific paths
are hard-coded. Resolution order (first wins):

    1. Explicit CLI argument (--outputs_dir / --paper_dir / --data_dir)
    2. Environment variable (SGAP_OUTPUTS / SGAP_PAPER_DIR / SGAP_DATA_DIR)
    3. Repository-relative default (../outputs, ../paper, ../data relative to
       this file's parent src/ dir — i.e. the repo root)

Override example:
    export SGAP_OUTPUTS=/data/sgap/outputs
    export SGAP_PAPER_DIR=/data/sgap/paper
"""
import os

# Repo root = parent of this src/ directory
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve(env_var, cli_value, repo_rel_default):
    """First non-empty of: cli_value, env var, repo-relative default."""
    if cli_value:
        return os.path.abspath(cli_value)
    env = os.environ.get(env_var)
    if env:
        return os.path.abspath(env)
    return os.path.normpath(os.path.join(_REPO_ROOT, repo_rel_default))


def outputs_dir(cli_value=None):
    """Where PatchCore/Dinomaly/EfficientAD energy maps live."""
    return _resolve("SGAP_OUTPUTS", cli_value, "outputs")


def data_dir(cli_value=None):
    """Where raw datasets live (data/mvtec, data/visa, ...)."""
    return _resolve("SGAP_DATA_DIR", cli_value, "data")


def paper_dir(cli_value=None):
    """Where the LaTeX paper + tables/ live (for consistency_check & figures).

    The code repo (segmentation-gap-iad/) and the paper LaTeX live as siblings
    under the same parent (e.g. .../paper/segmentation-gap-iad and .../paper/*.tex),
    so the default is one level above the repo root. Override with SGAP_PAPER_DIR
    or the --paper_dir CLI flag if your layout differs.
    """
    return _resolve("SGAP_PAPER_DIR", cli_value, os.path.join(".."))


def figures_dir(cli_value=None):
    """Where generated figures are written."""
    return _resolve("SGAP_FIGURES_DIR", cli_value, os.path.join(paper_dir(cli_value), "figures"))


def numbers_json(cli_value=None):
    """Path to the single-source-of-truth numbers.json."""
    env = os.environ.get("SGAP_NUMBERS_JSON")
    if cli_value:
        return os.path.abspath(cli_value)
    if env:
        return os.path.abspath(env)
    # repo ships its own copy at repo root
    repo_copy = os.path.join(_REPO_ROOT, "numbers.json")
    if os.path.exists(repo_copy):
        return repo_copy
    return os.path.join(paper_dir(cli_value), "numbers.json")


REPO_ROOT = _REPO_ROOT
