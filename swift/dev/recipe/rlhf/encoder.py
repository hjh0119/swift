# Copyright (c) ModelScope Contributors. All rights reserved.
# The offline RLHF family's batch encoder + console line: raw rows -> forward kwargs.
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from swift.dev.template import TRAIN
from swift.dev.template.inputs import kto_sample_from_row, preference_sample_from_row
from swift.dev.template.preference import encode_kto_pair, last_assistant_content, mismatched_completions
from swift.dev.utils.logger import get_logger
from swift.dev.utils.scoring import sequence_logps

if TYPE_CHECKING:
    from swift.dev.model import TrainableModel

logger = get_logger()


class PreferenceBatchEncoder:
    """Build one update's preference inputs and reference signals for training or evaluation."""

    def __init__(self,
                 model: 'TrainableModel',
                 template: Any,
                 *,
                 rl_type: str,
                 reference: Optional[Any] = None,
                 calculate_kl: bool = True,
                 data_parallel_size: int = 1,
                 offload_ref_model: bool = False):
        self.model = model
        self.template = template
        self.rl_type = rl_type
        self.reference = reference
        #: Move the separately built reference to the CPU between its forwards: under
        #: --sampler_mode colocate it shares the trainer's cards, one set of weights at a time.
        self.offload_ref_model = offload_ref_model
        #: KTO only: whether to estimate the z_KL reference point from a mismatched KL batch. Off
        #: (``calculate_KL=False``) anchors the KTO loss at z_KL=0 and skips the two extra KL forwards.
        self.calculate_kl = calculate_kl
        self.data_parallel_size = data_parallel_size
        #: RM scores a num_labels=1 seq_cls head (no labels, no logps); the rest read per-token labels.
        self._is_reward = rl_type == 'rm'

    @staticmethod
    def _strip_side(encoded: dict, side: str) -> dict:
        """Extract one nested chosen/rejected feature and drop per-side length bookkeeping."""
        feature = dict(encoded[side])
        feature.pop('length', None)
        return feature

    def _encode_pair(self, row: dict) -> List[dict]:
        """Encode one raw preference row into chosen and rejected features."""
        encoded = self.template.encode(preference_sample_from_row(row), intent=TRAIN)
        pair = []
        for side in ('chosen', 'rejected'):
            feature = self._strip_side(encoded, side)
            if 'input_ids' not in feature:
                raise ValueError(f'preference row did not encode a {side!r} sequence '
                                 f'(rl_type={self.rl_type} needs paired chosen/rejected data).')
            pair.append(feature)
        return pair

    def _interleave(self, rows: List[dict]) -> List[dict]:
        """Raw rows -> interleaved feature list ``[chosen_1, rejected_1, chosen_2, rejected_2, ...]``."""
        features: List[dict] = []
        for row in rows:
            features.extend(self._encode_pair(row))
        return features

    def _encode_kto_batch(self, rows: List[dict]) -> Tuple[List[dict], List[dict], List[bool]]:
        """Encode a KTO batch into completion features, KL features, and labels."""
        completions = [last_assistant_content(row) for row in rows]
        completion_features: List[dict] = []
        kl_features: List[dict] = []
        labels: List[bool] = []
        for row, kl_completion in zip(rows, mismatched_completions(completions)):
            encoded = self._encode_kto_pair(row, kl_completion)
            completion = self._strip_side(encoded, 'chosen')
            if 'input_ids' not in completion:
                raise ValueError('KTO row did not encode a completion.')
            completion_features.append(completion)
            kl_features.append(self._strip_side(encoded, 'rejected'))
            labels.append(bool(encoded['label']))
        return completion_features, kl_features, labels

    def _encode_kto_pair(self, row: dict, kl_completion: str) -> dict:
        """Encode one (chosen, mismatched-KL) pair with the shared truncation policy."""
        pair = kto_sample_from_row({**row, 'rejected_response': kl_completion})
        own = kto_sample_from_row(row)
        return encode_kto_pair(self.template, lambda: self.template.encode(pair, intent=TRAIN),
                               lambda: self.template.encode(own, intent=TRAIN))

    def _sequence_logps(self, logps: Any, features: List[dict]) -> Any:
        """Per-feature summed sequence logps; the shared reduction lives in ``utils.scoring``."""
        return sequence_logps(logps, features)

    def _kto_kl_term(self, kl_features: List[dict], *, micro_batch_size: int) -> Optional[float]:
        """Compute the detached, clamped z_KL estimate for the mismatched KL batch."""
        if not self.calculate_kl or not kl_features:
            return None
        policy_out = self.model.forward_only(inputs=kl_features, compute_loss=False, micro_batch_size=micro_batch_size)
        policy_logps = policy_out.get('logps')
        ref_logps = self._ref_logps(kl_features, micro_batch_size=micro_batch_size)
        if policy_logps is None or ref_logps is None:
            return None
        policy_seq = self._sequence_logps(policy_logps, kl_features)
        ref_seq = self._sequence_logps(ref_logps, kl_features)
        return float((policy_seq - ref_seq).mean().clamp(min=0).detach())

    def _kto_step_kwargs(self, rows: List[dict], kwargs: Dict[str, Any], *, micro_batch_size: int) -> List[dict]:
        """Assemble one KTO update and return its completion features."""
        completion_features, kl_features, labels = self._encode_kto_batch(rows)
        ref_logps = self._ref_logps(completion_features, micro_batch_size=micro_batch_size)
        if ref_logps is not None:
            kwargs['ref_logps'] = ref_logps
        z_kl = self._kto_kl_term(kl_features, micro_batch_size=micro_batch_size)
        if z_kl is not None:
            kwargs['z_kl'] = z_kl
        kwargs['label'] = labels
        return completion_features

    def _ref_logps(self, features: List[dict], *, micro_batch_size: int) -> Optional[Any]:
        """Return per-token reference logps, or None for a reference-free update."""
        if self.reference is None:
            return None
        if self.reference is self.model:
            outputs = self.model.forward_only(
                inputs=features,
                disable_lora=True,
                compute_loss=False,
                micro_batch_size=micro_batch_size,
            )
        else:
            if self.offload_ref_model:
                # A no-op until the first offload below has moved something.
                self.reference.reload_to_gpu()
            try:
                outputs = self.reference.forward_only(
                    inputs=features,
                    compute_loss=False,
                    micro_batch_size=micro_batch_size,
                )
            finally:
                if self.offload_ref_model:
                    self.reference.offload_to_cpu()
        return outputs.get('logps')

    def __call__(self, unit: Any, *, micro_batch_size: int) -> Dict[str, Any]:
        rows = list(unit)
        if self.rl_type != 'kto' and len(rows) % self.data_parallel_size:
            raise ValueError(f'Preference updates need a record count divisible by DP={self.data_parallel_size}; '
                             f'got {len(rows)} records. Each rank must receive whole chosen/rejected pairs.')
        # Convert records to sequences once; every forward uses this call's micro-batch size.
        micro_batch_size *= 1 if self.rl_type == 'kto' else 2
        kwargs: Dict[str, Any] = {}
        if self.rl_type == 'kto':
            kwargs['inputs'] = self._kto_step_kwargs(rows, kwargs, micro_batch_size=micro_batch_size)
        else:
            features = self._interleave(rows)
            if not self._is_reward:
                ref_logps = self._ref_logps(features, micro_batch_size=micro_batch_size)
                if ref_logps is not None:
                    kwargs['ref_logps'] = ref_logps
            kwargs['inputs'] = features
        if self._is_reward:
            kwargs['task'] = 'seq_cls'
        kwargs['gradient_accumulation_steps'] = 1
        kwargs['micro_batch_size'] = micro_batch_size
        return kwargs


def preference_log_line(record: dict, loss: float) -> str:
    parts = [f"step {record.get('step')}", f'loss={loss:.4f}']
    margins = record.get('rewards/margins')
    if margins is not None:
        parts.append(f'rewards/margins={margins:.4f}')
    accuracies = record.get('rewards/accuracies')
    if accuracies is not None:
        parts.append(f'rewards/accuracies={accuracies:.1f}%')
    gn = record.get('grad_norm')
    if gn is not None:
        parts.append(f'grad_norm={gn:.6g}')
    return '  '.join(parts)
