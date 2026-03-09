"""VRAM-aware GPU scheduler.

Tracks what's loaded on each GPU and decides when to load/unload models
to fit within VRAM budgets.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from videointel.extractors.base import BaseExtractor

logger = logging.getLogger(__name__)


@dataclass
class GPUState:
    device: str
    total_vram_gb: float
    reserved_gb: float = 1.0
    loaded_extractors: list[str] = field(default_factory=list)
    used_vram_gb: float = 0.0

    @property
    def available_vram_gb(self) -> float:
        return self.total_vram_gb - self.reserved_gb - self.used_vram_gb


class GPUScheduler:
    """Manages model loading/unloading across multiple GPUs.

    Ensures we never exceed VRAM budget on any device.
    """

    def __init__(self, gpus: list[dict] | None = None):
        self._gpus: dict[str, GPUState] = {}
        self._extractors: dict[str, BaseExtractor] = {}

        if gpus:
            for gpu in gpus:
                state = GPUState(
                    device=gpu["device"],
                    total_vram_gb=gpu["total_vram_gb"],
                    reserved_gb=gpu.get("reserved_gb", 1.0),
                )
                self._gpus[gpu["device"]] = state
        else:
            self._detect_gpus()

    def _detect_gpus(self) -> None:
        """Auto-detect available GPUs."""
        try:
            import torch
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                vram_gb = props.total_memory / (1024**3)
                device = f"cuda:{i}"
                self._gpus[device] = GPUState(
                    device=device,
                    total_vram_gb=round(vram_gb, 1),
                )
                logger.info("Detected %s: %s (%.1f GB)", device, props.name, vram_gb)
        except ImportError:
            logger.warning("PyTorch not available, no GPU scheduling")

    def register(self, extractor: BaseExtractor) -> None:
        """Register an extractor for scheduling."""
        self._extractors[extractor.name] = extractor

    def can_load(self, extractor: BaseExtractor) -> bool:
        """Check if we can load this extractor without exceeding VRAM."""
        if extractor.device == "cpu" or extractor.vram_gb == 0:
            return True
        gpu = self._gpus.get(extractor.device)
        if not gpu:
            return False
        return gpu.available_vram_gb >= extractor.vram_gb

    def load(self, extractor: BaseExtractor) -> None:
        """Load an extractor, unloading others if needed to make room."""
        if extractor.device == "cpu" or extractor.vram_gb == 0:
            extractor.load_model()
            return

        device = extractor.device
        gpu = self._gpus.get(device)
        if not gpu:
            logger.warning("Unknown device %s, loading anyway", device)
            extractor.load_model()
            return

        # Unload others on same device if needed
        while gpu.available_vram_gb < extractor.vram_gb:
            if not gpu.loaded_extractors:
                logger.error(
                    "Cannot free enough VRAM on %s for %s (need %.1f GB, have %.1f GB)",
                    device,
                    extractor.name,
                    extractor.vram_gb,
                    gpu.available_vram_gb,
                )
                break

            # Unload oldest loaded extractor on this device
            oldest_name = gpu.loaded_extractors[0]
            oldest = self._extractors.get(oldest_name)
            if oldest:
                self.unload(oldest)

        extractor.load_model()
        gpu.loaded_extractors.append(extractor.name)
        gpu.used_vram_gb += extractor.vram_gb
        logger.info(
            "Loaded %s on %s (%.1f/%.1f GB used)",
            extractor.name,
            device,
            gpu.used_vram_gb,
            gpu.total_vram_gb,
        )

    def unload(self, extractor: BaseExtractor) -> None:
        """Unload an extractor from GPU."""
        extractor.unload_model()
        gpu = self._gpus.get(extractor.device)
        if gpu and extractor.name in gpu.loaded_extractors:
            gpu.loaded_extractors.remove(extractor.name)
            gpu.used_vram_gb = max(0, gpu.used_vram_gb - extractor.vram_gb)
            logger.info(
                "Unloaded %s from %s (%.1f/%.1f GB used)",
                extractor.name,
                extractor.device,
                gpu.used_vram_gb,
                gpu.total_vram_gb,
            )

    def unload_all(self) -> None:
        """Unload everything from all GPUs."""
        for extractor in list(self._extractors.values()):
            if extractor.is_loaded:
                self.unload(extractor)

    def status(self) -> dict[str, dict]:
        """Get current GPU utilization."""
        return {
            device: {
                "total_vram_gb": gpu.total_vram_gb,
                "used_vram_gb": gpu.used_vram_gb,
                "available_vram_gb": gpu.available_vram_gb,
                "loaded": list(gpu.loaded_extractors),
            }
            for device, gpu in self._gpus.items()
        }
