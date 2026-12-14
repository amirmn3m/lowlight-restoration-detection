"""Stage 1 pipeline for "Restoration before detection".

Modules
-------
``config``      Typed, validated configuration.
``constants``   Dataset and COCO vocabulary shared by every module.
``logging_utils`` Logging and run-directory helpers.
``runtime``     Device selection, seeding, environment metadata.
``visualize``   Drawing and image statistics shared by the converter and the GUI.
``data``        Download, verification, label conversion, datasets.
``datacard``    Descriptive statistics of the datasets.
``evaluate``    Stage 1 baseline: frozen detector on raw ExDark.
``train``       Stage 2: the trainer for the three restoration families.
``models``      Stage 2: the shared U-Net backbone and the PatchGAN discriminator.
``losses``      Stage 2: the three objectives.
``image_metrics`` PSNR, SSIM and LPIPS.
``ema``         Stage 2: the weight average the reported checkpoint is built from.
"""

from __future__ import annotations

__version__ = "0.1.0"
