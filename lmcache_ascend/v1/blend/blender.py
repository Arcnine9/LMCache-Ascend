# SPDX-License-Identifier: Apache-2.0
# Standard
import os
import time
from typing import Optional, Union

# Third Party
from lmcache.logging import init_logger
from lmcache.v1.compute.blend.metadata import LMCBlendCommonMetadata, LMCBlendMetadata
from lmcache.v1.config import LMCacheEngineConfig
import torch

# First Party
from lmcache_ascend.v1.blend.models.utils import infer_model_from_vllm

logger = init_logger(__name__)


class LMCBlender:
    """
    Cache-blender backend for LMCache.
    This backend uses the Blender implementation for efficient blending computation.
    """

    def __init__(
        self,
        cache_engine,
        gpu_connector,
        vllm_model,
        config: LMCacheEngineConfig,
    ):
        self.cache_engine = cache_engine
        self.gpu_connector = gpu_connector

        self.layerwise_model = infer_model_from_vllm(vllm_model, self)

        # TODO: remove this hardcode
        self.num_layers = len(vllm_model.model.layers)

        # TODO (Jiayi): make this less hard-coded
        self.common_metadata = LMCBlendCommonMetadata(
            check_layers=config.blend_check_layers,
            recomp_ratios=config.blend_recompute_ratios,
            thresholds=config.blend_thresholds,
        )

        # This will be set during the blending process
        self.metadata = LMCBlendMetadata(
            imp_indices=None,
            attn_mask=None,
            positions=None,
        )
        self._profile = os.environ.get("LMCACHE_ASCEND_BLEND_PROFILE") == "1"
        self._profile_qkv = []
        self._profile_layer_spans = []
        self._profile_timing = {}

    def _new_profile_event(self):
        if not self._profile:
            return None
        event = torch.npu.Event(enable_timing=True)
        event.record()
        return event

    @staticmethod
    def _elapsed_ms(events):
        start, end = events
        return start.elapsed_time(end)

    def _log_profile(self):
        if not self._profile:
            return
        torch.npu.synchronize()
        phase_names = ("process_total", "qk_rope", "diff", "select", "merge")
        phases = {
            name: sum(
                self._elapsed_ms(record[name])
                for record in self._profile_qkv
                if name in record
            )
            for name in phase_names
        }
        layer_span = sum(
            self._elapsed_ms(events) for events in self._profile_layer_spans
        )
        accounted = sum(phases[name] for name in phase_names[1:])
        logger.info(
            "CacheBlend model profile: blend_total=%.3fms retrieve_generator=%.3fms "
            "model_generator=%.3fms layer_device=%.3fms process_qkv=%.3fms "
            "qk_norm_rope=%.3fms diff=%.3fms token_select=%.3fms "
            "kv_merge=%.3fms other_layer_device=%.3fms get_kv_host=%.3fms",
            self._profile_timing.get("blend_total", 0.0),
            self._profile_timing.get("retrieve_generator", 0.0),
            self._profile_timing.get("model_generator", 0.0),
            layer_span,
            phases["process_total"],
            phases["qk_rope"],
            phases["diff"],
            phases["select"],
            phases["merge"],
            layer_span - accounted,
            sum(record["get_kv_host"] for record in self._profile_qkv),
        )

    def process_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        residual: torch.Tensor,
        layer_id: int,
        attn_output: Optional[torch.Tensor],
        attn_metadata,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        profile = {"get_kv_host": 0.0}
        process_start = self._new_profile_event()
        logger.debug(f"Blender is processing KV for layer {layer_id}")
        host_start = time.perf_counter()
        old_k, old_v = self.gpu_connector.get_kv(layer_id)
        if self._profile:
            profile["get_kv_host"] = (time.perf_counter() - host_start) * 1000

        if mask is not None:
            num_falses = mask.numel() - mask.long().sum().item()
        else:
            num_falses = 0

        if attn_output is None:
            attn_output = torch.empty(
                q.shape,
                dtype=q.dtype,
                device=q.device,
            )

        # perform positional encoding
        if self.metadata.positions is None:
            self.metadata.positions = torch.arange(
                q.shape[0], device=q.device, dtype=torch.int64
            )
        layer = self.layerwise_model.vllm_model.model.layers[layer_id]
        attn_layer = layer.self_attn
        phase_start = self._new_profile_event()
        if "qk_post_processing" in kwargs:
            q, k = kwargs["qk_post_processing"](
                q, k, attn_layer, self.metadata.positions
            )
        else:
            q, k = attn_layer.rotary_emb(self.metadata.positions, q, k)
        if self._profile:
            profile["qk_rope"] = (phase_start, self._new_profile_event())

        if (
            layer_id in self.common_metadata.check_layers
            and self.common_metadata.recomp_ratios[0] > 0
        ):
            assert k[num_falses:].shape[0] == old_k.shape[0], (
                "Mismatch between number of tokens in k "
                "(after skipping falses) and old_k"
            )

            phase_start = self._new_profile_event()
            diff_k = torch.sum(
                (k[num_falses:].to(torch.float32) - old_k.to(torch.float32)) ** 2,
                dim=[1],
            )
            if self._profile:
                profile["diff"] = (phase_start, self._new_profile_event())

            total_len = diff_k.shape[0]

            # TODO(Jiayi): remove `[0]` hardcode
            topk_num = int(total_len * self.common_metadata.recomp_ratios[0])
            topk_num = max(topk_num, 1)

            phase_start = self._new_profile_event()
            top_indices = torch.topk(diff_k, k=topk_num).indices
            top_indices, _ = torch.sort(top_indices)

            k, v = k[top_indices], v[top_indices]
            q = q[top_indices]
            residual = residual[top_indices]

            logger.debug(f"Number of indices picked: {len(top_indices)}")
            logger.debug(f"Picking indices: {top_indices}")
            self.metadata.imp_indices = top_indices
            self.metadata.positions = self.metadata.positions[top_indices]
            attn_output = attn_output[:topk_num]

            attn_metadata.update_from_top_indices(top_indices)
            attn_metadata.max_query_len = topk_num
            attn_metadata.query_start_loc = torch.tensor(
                [0, topk_num], dtype=torch.int32, device=q.device
            )
            if self._profile:
                profile["select"] = (phase_start, self._new_profile_event())

        phase_start = self._new_profile_event()
        if self.metadata.imp_indices is not None:
            old_k[self.metadata.imp_indices] = k
            old_v[self.metadata.imp_indices] = v
            k, v = old_k, old_v
        if self._profile:
            profile["merge"] = (phase_start, self._new_profile_event())
            profile["process_total"] = (process_start, self._new_profile_event())
            self._profile_qkv.append(profile)
        return q, k, v, residual, attn_output, attn_metadata

    # NOTE(Jiayi): Exposing this `blend_layer` interface as we might
    # want to ochestrate the blending process elsewhere
    def blend_layer(
        self,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform layerwiese retrieve + blending.
        """

        # TODO(Jiayi): store is currently not included in this function

        layerwise_model_executor = self.layerwise_model.compute_layer(tokens, mask)
        layerwise_retriever = self.cache_engine.retrieve_layer(tokens, mask, **kwargs)

        def next_profiled(generator, name):
            if not self._profile:
                return next(generator)
            start = time.perf_counter()
            result = next(generator)
            self._profile_timing[name] = self._profile_timing.get(name, 0.0) + (
                time.perf_counter() - start
            ) * 1000
            return result

        next_profiled(layerwise_retriever, "retrieve_generator")
        yield

        for i in range(self.num_layers):
            next_profiled(layerwise_retriever, "retrieve_generator")
            layer_start = self._new_profile_event()
            next_profiled(layerwise_model_executor, "model_generator")
            layer_end = self._new_profile_event()
            if self._profile:
                self._profile_layer_spans.append((layer_start, layer_end))
            yield

        next_profiled(layerwise_retriever, "retrieve_generator")

        self.metadata.clean()
        yield

    def blend(
        self,
        tokens: Union[torch.Tensor, list[int]],
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        Perform blending for the given tokens.
        """
        self._profile_qkv = []
        self._profile_layer_spans = []
        self._profile_timing = {}
        blend_start = time.perf_counter()
        if isinstance(tokens, list):
            tokens = torch.tensor(tokens).npu()
        layerwise_blender = self.blend_layer(tokens, mask, **kwargs)

        for i in range(self.num_layers + 2):
            next(layerwise_blender)
        self._profile_timing["blend_total"] = (time.perf_counter() - blend_start) * 1000
        self._log_profile()
