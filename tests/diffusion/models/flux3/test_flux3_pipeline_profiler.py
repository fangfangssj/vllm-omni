# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pipeline-profiler wiring for Flux3.

The tests build Flux3Pipeline through its real ``__init__`` (stub components,
like the LingBot World profiler tests from #7744) so a removed or miswired
``setup_diffusion_pipeline_profiler`` call fails here. Flux3 encodes text
through ``text_encoder.encode`` and the distilled package denoises through
``_diffuse_flow_map``; both denoise loops must land on the shared
``.diffuse`` metric that ``extract_diffusion_denoise_ms`` reads (the naming
convention Qwen-Image adopted in #4517).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.data import OmniDiffusionConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _no_device_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the CPU lane free of accelerator synchronize calls."""
    monkeypatch.setattr(
        "vllm_omni.diffusion.profiler.diffusion_pipeline_profiler._sync_if_useful",
        lambda: None,
    )


def _write_f3_package_config(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "model": "flux-3-image-klein",
                "quantization": None,
                "dit": {
                    "hidden": 3072,
                    "heads": 24,
                    "depth": 5,
                    "depth_single": 28,
                    "mlp_ratio": 3.0,
                    "axes_dim": [32, 32, 32, 32],
                    "theta": 10000,
                    "in_channels": {"image": 128, "image_cond": 128, "text": 20480},
                    "out_modes": ["image"],
                    "vec_in_dim": None,
                    "image_rope_scale": 0.5,
                },
                "text_encoder": {
                    "path": "text_encoder",
                    "tokenizer": "tokenizer",
                    "layers": [4, 8, 12, 16, 20, 24, 28, 32],
                    "pad_multiple": 80,
                    "max_tokens": 8192,
                    "dtype": "bfloat16",
                },
                "vae": {"path": "ae.safetensors", "dtype": "float32"},
                "sampler": {"steps": 50, "guidance": 3.5, "alpha": 6.93, "size": [1024, 1024]},
            }
        )
    )


def _make_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    enable_profiler: bool,
) -> Any:
    """Construct a real Flux3Pipeline over stub components on CPU."""
    from vllm_omni.diffusion.models.flux3 import pipeline_flux3

    _write_f3_package_config(tmp_path)
    monkeypatch.setattr("vllm_omni.diffusion.data.is_port_available", lambda _port: True)
    monkeypatch.setattr("vllm_omni.diffusion.data.get_model_path", lambda model, _revision: model)
    config = OmniDiffusionConfig(model=str(tmp_path), master_port=29500)
    config.enable_diffusion_pipeline_profiler = enable_profiler
    config.enrich_config()

    vae_stub = SimpleNamespace(
        encode=lambda *a, **k: None,
        decode=lambda *a, **k: None,
        config=SimpleNamespace(block_out_channels=[128, 256, 512, 512], latent_channels=32),
    )
    transformer_stub = SimpleNamespace(
        forward=lambda *a, **k: None,
        config=SimpleNamespace(context_in_dim=20480, vec_in_dim=None),
    )
    text_stub = SimpleNamespace(encode=lambda *a, **k: None)

    monkeypatch.setattr(pipeline_flux3, "get_local_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(pipeline_flux3, "get_transformer_config_kwargs", lambda *args: {})
    monkeypatch.setattr(pipeline_flux3, "Flux3ImageVAE", lambda *a, **k: vae_stub)
    monkeypatch.setattr(pipeline_flux3, "Flux3Transformer2DModel", lambda *a, **k: transformer_stub)
    monkeypatch.setattr(pipeline_flux3.AutoProcessor, "from_pretrained", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(pipeline_flux3.AutoConfig, "from_pretrained", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(pipeline_flux3.Flux3TextEncoder, "from_config", lambda *a, **k: text_stub)
    # Cheap denoise/forward bodies: the profiler wrap under test happens in
    # __init__, and the stubs keep calling them free of real model work.
    monkeypatch.setattr(pipeline_flux3.Flux3Pipeline, "diffuse", lambda self, *a, **k: None)
    monkeypatch.setattr(pipeline_flux3.Flux3Pipeline, "_diffuse_flow_map", lambda self, *a, **k: None)
    monkeypatch.setattr(pipeline_flux3.Flux3Pipeline, "forward", lambda self, *a, **k: None)
    return pipeline_flux3.Flux3Pipeline(od_config=config)


def test_declared_targets_cover_flux3_entry_points() -> None:
    from vllm_omni.diffusion.models.flux3.pipeline_flux3 import FLUX3_PIPELINE_PROFILER_TARGETS

    assert "text_encoder.encode" in FLUX3_PIPELINE_PROFILER_TARGETS
    assert {"diffuse", "_diffuse_flow_map", "transformer.forward"} <= set(FLUX3_PIPELINE_PROFILER_TARGETS)
    assert {"vae.encode", "vae.decode"} <= set(FLUX3_PIPELINE_PROFILER_TARGETS)


def test_constructor_wires_both_denoise_loops_onto_the_diffuse_metric(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CFG ``diffuse`` and distilled ``_diffuse_flow_map`` share one metric.

    ``extract_diffusion_denoise_ms`` sums keys ending in ``.diffuse``; the
    flow-map loop renames onto that suffix, so a distilled request reports a
    denoise time instead of an invisible stage. Both wraps are installed by
    the real constructor, not by this test.
    """
    pipeline = _make_pipeline(tmp_path, monkeypatch, enable_profiler=True)

    pipeline.diffuse()
    cfg = pipeline.stage_durations["Flux3Pipeline.diffuse"]
    assert cfg > 0.0

    pipeline._diffuse_flow_map()
    flow_map = pipeline.stage_durations["Flux3Pipeline.diffuse"]
    # Same key, accumulated across the CFG and flow-map calls.
    assert flow_map > cfg
    assert not any(k.endswith("._diffuse_flow_map") for k in pipeline.stage_durations)


def test_constructor_records_component_and_dit_detail_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = _make_pipeline(tmp_path, monkeypatch, enable_profiler=True)

    pipeline.transformer.forward()
    pipeline.text_encoder.encode("prompt")
    pipeline.vae.decode(None)

    durations = pipeline.stage_durations
    assert durations["Flux3Pipeline.transformer.forward"] > 0.0
    assert durations["Flux3Pipeline.text_encoder.encode"] > 0.0
    assert durations["Flux3Pipeline.vae.decode"] > 0.0


def test_forward_resets_records_between_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _make_pipeline(tmp_path, monkeypatch, enable_profiler=True)

    pipeline._diffuse_flow_map()
    assert "Flux3Pipeline.diffuse" in pipeline.stage_durations  # the previous request's stage

    # ``forward`` clears the records on entry and then records only itself,
    # so stages from the previous request must not leak into the next one.
    pipeline.forward()
    assert "Flux3Pipeline.diffuse" not in pipeline.stage_durations
    assert set(pipeline.stage_durations) <= {"Flux3Pipeline.forward"}


def test_constructor_leaves_methods_unwrapped_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = _make_pipeline(tmp_path, monkeypatch, enable_profiler=False)

    assert "diffuse" not in vars(pipeline)  # no instance-level profiler wrapper
    assert "_diffuse_flow_map" not in vars(pipeline)
    assert pipeline.enable_diffusion_pipeline_profiler is False
    assert not hasattr(pipeline, "_profiler_lock")
