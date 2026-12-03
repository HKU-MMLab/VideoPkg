"""VideoPkg inference: multi-turn video QA with the CAVH tool harness.

    from videopkg_infer import VideoPkgInference
    result = VideoPkgInference().run(video="my_video.mp4", question="...")
"""
from .agent import Sample
from .api import VideoPkgInference

__version__ = "0.1.0"
__all__ = ["VideoPkgInference", "Sample", "__version__"]
