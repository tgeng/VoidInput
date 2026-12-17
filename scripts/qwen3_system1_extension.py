"""VoidInput System-1 LiteRT export extension for Qwen3 split-cache NPU models.

By default, `litert-torch export_hf --split_cache` omits `logits` from the
`prefill_*` signatures (returning only `kv_slice_k_*` / `kv_slice_v_*`).
VoidInput's System-1 direct-logprob NPU engine needs full-sequence prefill
logits `[1, prefill_length, vocab_size]` so Stage-1 surprisal auditing
(`nativeNpuAuditSpans`) and multi-token candidate scoring can evaluate an
entire clause or candidate tail in a single NPU invocation while simultaneously
warming the split KV cache.

Activate via:
  litert-torch export_hf Qwen/Qwen3-0.6B \
    --extension_modules=./scripts/qwen3_system1_extension.py \
    --split_cache --externalize_embedder --prefill_logits=True ...
"""

from __future__ import annotations

from litert_torch.generative.export_hf.core.split_cache import exportable_module as split_cache_module
from litert_torch.generative.export_hf.model_ext import extension as extension_lib
from litert_torch.generative.export_hf.model_ext.qwen3 import extension as qwen3_extension
import torch


class LiteRTSplitCachePrefillWithLogits(
    split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMPrefill
):
  """Split-cache prefill exportable that also emits full-sequence fp32 logits."""

  def forward(
      self,
      embeddings,
      pos_emb,
      mask,
      kv_cache,
  ):
    inputs = self.adapt_inputs(
        embeddings,
        pos_emb,
        mask,
        kv_cache,
    )
    inputs |= self.attention_kwargs()
    # Keep logits for every sequence position [1, prefill_length, vocab_size]
    # so System-1 AuditSpans & chunked candidate scoring run in one NPU pass.
    output = self.model(**inputs)
    output_cache = output.past_key_values
    ret = self.post_process_kv_cache(output_cache)
    ret['logits'] = output.logits.to(torch.float32)
    return ret


@extension_lib.register_model_extension(override=True)
class Qwen3System1Extension(qwen3_extension.Qwen3Extension):
  """Qwen3 extension emitting full prefill logits when `prefill_logits=True`."""

  model_types = ('qwen3', 'qwen3_text')

  def get_prefill_decode_exportables(self, model_config, export_config):
    del model_config
    if export_config.split_cache and bool(export_config.prefill_logits):
      return (
          LiteRTSplitCachePrefillWithLogits,
          split_cache_module.LiteRTSplitCacheExportableModuleForDecoderOnlyLMGenerate,
      )
    return None
