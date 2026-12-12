"""Dataset roots read from the environment when data modules are imported."""

import os

PATH_TO_MTL_DATA = os.environ.get("MTL_NYU_ROOT", "")
PATH_TO_VIDEO_DATA = os.environ.get("MTL_VIDEO_ROOT", "")
PATH_TO_PASCAL_DATA = os.environ.get("MTL_PASCAL_ROOT", "")
