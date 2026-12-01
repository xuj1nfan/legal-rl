"""Interventions on full, sliding-window, and recurrent text decoders."""
import torch

from .mechanism_adapter import MechanismAdapter


class FullAttentionAdapter(MechanismAdapter):
    default_protocol = 'masked'

    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        config = model.config
        if (config.model_type not in ('llama', 'qwen3') or config._attn_implementation != 'eager'
                or getattr(config, 'use_sliding_window', False)):
            raise ValueError('Masked CCR requires an eager full-attention Llama or Qwen3 text model')
        base = model.get_base_model() if hasattr(model, 'peft_config') else model
        if not all(hasattr(layer, 'self_attn') for layer in base.model.layers):
            raise ValueError('Masked CCR requires self-attention in every decoder layer')

    def pathway_metadata(self, protocol):
        if protocol != 'masked':
            raise ValueError('Full-attention adapter supports CCR-masked')
        return dict(ccr_protocol='CCR-masked', intervention='all_layer_4d_attention_mask',
                    blocked_pathways=['reasoning_to_anchor_and_answer_self_attention'],
                    residual_pathways=[], position_control='identical_input_ids_and_positions')

    def blocked_inputs(self, ids, prompt_end, reasoning_end, protocol):
        self.pathway_metadata(protocol)
        length = ids.shape[1]
        mask = torch.full((length, length), torch.finfo(self.model.dtype).min,
                          dtype=self.model.dtype, device=ids.device).triu(diagonal=1)
        # The first candidate is predicted by the final anchor query. Mask the
        # entire anchor as well to prevent relaying reasoning across layers.
        mask[reasoning_end:, prompt_end:reasoning_end] = torch.finfo(mask.dtype).min
        return ids, {'attention_mask': mask[None, None]}


GEMMA4_TYPES = ('gemma4', 'gemma4_text', 'gemma4_unified', 'gemma4_unified_text')


class Gemma4Adapter(MechanismAdapter):
    default_protocol = 'masked'

    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        base = model.get_base_model() if hasattr(model, 'peft_config') else model
        config = base.config.get_text_config()
        decoder = getattr(base.model, 'language_model', base.model)
        self.layer_types = list(config.layer_types)
        self.sliding_window = config.sliding_window
        if (config.model_type not in GEMMA4_TYPES or config._attn_implementation != 'eager'
                or config.use_bidirectional_attention == 'all'
                or set(self.layer_types) != {'full_attention', 'sliding_attention'}
                or not self.sliding_window or len(self.layer_types) != len(decoder.layers)
                or any(getattr(layer.self_attn, 'layer_type', None) != kind
                       for kind, layer in zip(self.layer_types, decoder.layers))):
            raise ValueError('Expected the native Gemma 4 causal full/sliding attention text decoder')

    def pathway_metadata(self, protocol):
        if protocol != 'masked':
            raise ValueError('Gemma 4 supports CCR-masked')
        return dict(ccr_protocol='CCR-masked', intervention='gemma4_layer_type_4d_attention_masks',
                    blocked_pathways=['reasoning_to_anchor_and_answer_full_attention',
                                      'reasoning_to_anchor_and_answer_sliding_attention'],
                    residual_pathways=[], position_control='identical_input_ids_and_positions',
                    sliding_window=self.sliding_window, layer_types=self.layer_types)

    def blocked_inputs(self, ids, prompt_end, reasoning_end, protocol):
        self.pathway_metadata(protocol)
        positions = torch.arange(ids.shape[1], device=ids.device)
        distance = positions[:, None] - positions[None, :]
        visible = distance >= 0
        visible[reasoning_end:, prompt_end:reasoning_end] = False
        local = visible & (distance < self.sliding_window)
        # A raw 4D mask short-circuits HF's native mask builders. Pass the
        # complete per-type intersection to preserve the local window.
        zeros = torch.zeros_like(distance, dtype=self.model.dtype)
        masks = {kind: zeros.masked_fill(~allowed, -torch.inf)[None, None]
                 for kind, allowed in (('full_attention', visible), ('sliding_attention', local))}
        return ids, {'attention_mask': masks}


class Qwen35Adapter(MechanismAdapter):
    default_protocol = 'replay'

    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        base = model.get_base_model() if hasattr(model, 'peft_config') else model
        config = getattr(base.config, 'text_config', base.config)
        self.layer_types = list(config.layer_types)
        decoder = getattr(base.model, 'language_model', base.model)
        layers = list(decoder.layers)
        if (config.model_type != 'qwen3_5_text' or len(layers) != len(self.layer_types)
                or set(self.layer_types) != {'full_attention', 'linear_attention'}):
            raise ValueError('Unexpected Qwen3.5 text decoder layout')
        for kind, layer in zip(self.layer_types, layers):
            if kind == 'full_attention' and not hasattr(layer, 'self_attn'):
                raise ValueError('Qwen3.5 full-attention graph differs from config')
            if kind == 'linear_attention':
                mixer = getattr(layer, 'linear_attn', None)
                if (mixer is None or 'GatedDeltaNet' not in type(mixer).__name__
                        or not hasattr(mixer, 'conv1d')):
                    raise ValueError('Unexpected Qwen3.5 recurrent or convolution pathway')
        if tokenizer.pad_token_id is None:
            raise ValueError('Qwen3.5 replay requires a fixed padding token ID')
        if config._attn_implementation != 'eager':
            raise ValueError('Qwen3.5 replay requires eager attention for interior padding')

    def pathway_metadata(self, protocol):
        if protocol != 'replay':
            raise ValueError('Hybrid Qwen3.5 supports CCR-replay. Select protocol=replay.')
        return dict(ccr_protocol='CCR-replay', intervention='qwen35_position_matched_neutral_replay',
                    blocked_pathways=['actual_reasoning_to_full_attention_keys_values',
                                      'actual_reasoning_to_gated_delta_recurrent_state',
                                      'actual_reasoning_to_causal_convolution_state'],
                    residual_pathways=['prompt_state_through_neutral_recurrent_transitions',
                                       'prompt_history_through_causal_convolution',
                                       'progress_visible_through_positions'],
                    position_control='same_tensor_length_and_absolute_text_rope_positions',
                    layer_types=self.layer_types, replay_fill_token_id=self.tokenizer.pad_token_id)

    def blocked_inputs(self, ids, prompt_end, reasoning_end, protocol):
        self.pathway_metadata(protocol)
        replay = ids.clone()
        replay[:, prompt_end:reasoning_end] = self.tokenizer.pad_token_id
        mask = torch.ones_like(replay)
        mask[:, prompt_end:reasoning_end] = 0
        positions = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
        # Run a fresh pass. The recurrent arm traverses only prompt, neutral
        # placeholders and scoring tokens and cannot inherit the sampled state.
        return replay, dict(attention_mask=mask, position_ids=positions)


def adapter_for(model, tokenizer):
    if model.config.model_type in GEMMA4_TYPES:
        return Gemma4Adapter(model, tokenizer)
    if model.config.model_type in ('qwen3_5', 'qwen3_5_text'):
        return Qwen35Adapter(model, tokenizer)
    return FullAttentionAdapter(model, tokenizer)
