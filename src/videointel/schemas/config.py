"""Configuration models loaded from YAML files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ExtractorConfig(BaseModel):
    enabled: bool = True
    device: str = "cpu"  # "cpu", "cuda:0", "cuda:1"
    vram_gb: float = 0.0
    params: dict[str, Any] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    output_dir: str = "output"
    fps_sample: float = 2.0  # frames per second to extract
    max_frames: int = 0  # 0 = no limit
    audio_sample_rate: int = 16000
    batch_size: int = 8
    num_workers: int = 4


class ProviderConfig(BaseModel):
    name: str
    api_base: str = ""
    api_key_env: str = ""  # env var name holding the key
    model: str = ""
    max_tokens: int = 4096
    temperature: float = 0.1


class ProvidersConfig(BaseModel):
    roles: dict[str, str] = Field(default_factory=dict)  # role -> provider name
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)


class GPUConfig(BaseModel):
    device: str  # "cuda:0"
    total_vram_gb: float
    reserved_gb: float = 1.0  # reserve for system


class VideoIntelConfig(BaseModel):
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    extractors: dict[str, ExtractorConfig] = Field(default_factory=dict)
    gpus: list[GPUConfig] = Field(default_factory=list)
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> VideoIntelConfig:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config not found: {p}")
        with open(p) as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data or {})

    @classmethod
    def from_files(
        cls,
        default_config: str | Path,
        providers_config: str | Path | None = None,
        models_config: str | Path | None = None,
        override_config: str | Path | None = None,
    ) -> VideoIntelConfig:
        """Load and merge multiple config files."""
        cfg = cls.from_yaml(default_config)

        if providers_config and Path(providers_config).exists():
            with open(providers_config) as f:
                pdata = yaml.safe_load(f) or {}
            cfg.providers = ProvidersConfig.model_validate(pdata)

        if models_config and Path(models_config).exists():
            with open(models_config) as f:
                mdata = yaml.safe_load(f) or {}
            for name, ext_cfg in mdata.get("extractors", {}).items():
                if name in cfg.extractors:
                    cfg.extractors[name] = cfg.extractors[name].model_copy(update=ext_cfg)
                else:
                    cfg.extractors[name] = ExtractorConfig.model_validate(ext_cfg)
            for gpu_data in mdata.get("gpus", []):
                cfg.gpus.append(GPUConfig.model_validate(gpu_data))

        if override_config and Path(override_config).exists():
            override = cls.from_yaml(override_config)
            # Merge: override wins
            cfg.pipeline = cfg.pipeline.model_copy(update=override.pipeline.model_dump(exclude_defaults=True))
            for name, ext_cfg in override.extractors.items():
                if name in cfg.extractors:
                    cfg.extractors[name] = cfg.extractors[name].model_copy(
                        update=ext_cfg.model_dump(exclude_defaults=True)
                    )
                else:
                    cfg.extractors[name] = ext_cfg

        return cfg
