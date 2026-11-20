"""
infill
Shared code for the generative infillers (CVAE, diffusion, flow matching).

@author: Sevval
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def use_trafficdiffuser(repo_path: str | os.PathLike | None = None) -> Path:
    """Put the TrafficDiffuser repository first on the import path.

    Call this before importing infill.backbone. The repository must be at commit
    ba0d5d1 with trafficdiffuser_colab/patches/01_subset_and_eval.patch applied.
    Without an argument, the path is read from the environment variable
    TRAFFICDIFFUSER_REPO.

    TrafficDiffuser has a top-level package called utils, and so does this
    repository. After this call, `import utils` gives TrafficDiffuser's.
    """
    repo_path = repo_path or os.environ.get("TRAFFICDIFFUSER_REPO")
    if not repo_path:
        raise RuntimeError(
            "Pass the path of the TrafficDiffuser repository to use_trafficdiffuser(), "
            "or set the environment variable TRAFFICDIFFUSER_REPO."
        )
    repo = Path(repo_path).resolve()
    if not (repo / "module_trajectory_infill" / "infiller_module.py").is_file():
        raise RuntimeError(f"{repo} is not a TrafficDiffuser repository.")

    loaded = sys.modules.get("utils")
    loaded_file = getattr(loaded, "__file__", None)
    if loaded is not None and (loaded_file is None or repo not in Path(loaded_file).resolve().parents):
        raise RuntimeError(
            "A different package called utils is already imported "
            f"({loaded_file}). Call use_trafficdiffuser() before importing it."
        )

    # TrafficDiffuser imports matplotlib. A notebook kernel's inline backend does not exist in
    # TrafficDiffuser's own environment, so scripts started from a notebook use the file backend.
    if os.environ.get("MPLBACKEND", "").startswith("module://"):
        os.environ["MPLBACKEND"] = "Agg"

    if str(repo) in sys.path:
        sys.path.remove(str(repo))
    sys.path.insert(0, str(repo))
    return repo
