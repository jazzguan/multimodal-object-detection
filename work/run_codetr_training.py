"""Launch Co-DETR with a fallback for MMCV's Windows compiler-banner decoding."""

import importlib.util
from pathlib import Path
import sys
import warnings

import torch


def main():
    repo = Path(__file__).resolve().parent / "external" / "Co-DETR"
    entry = repo / "tools" / "train.py"
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location("codetr_train", entry)
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    collect_env = training.collect_env

    def collect_env_with_windows_fallback():
        try:
            return collect_env()
        except UnicodeDecodeError:
            if sys.platform != "win32":
                raise
            import mmcv
            import mmdet
            from mmcv.ops import get_compiler_version, get_compiling_cuda_version

            warnings.warn("MMCV could not decode the Windows compiler banner. Reporting build metadata instead.")
            return {
                "PyTorch": torch.__version__, "CUDA": torch.version.cuda,
                "MMCV": mmcv.__version__, "MMDetection": mmdet.__version__,
                "MMCV compiler": get_compiler_version(),
                "MMCV CUDA compiler": get_compiling_cuda_version(),
            }

    training.collect_env = collect_env_with_windows_fallback
    sys.argv[0] = str(entry)
    training.main()


if __name__ == "__main__":
    main()
