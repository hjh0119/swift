# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from .base import Preprocessor

if TYPE_CHECKING:
    from swift.dev.template import Template

__all__ = ['EncodePreprocessor']


class EncodePreprocessor(Preprocessor):
    """Run ``template.encode`` on each row, producing ``input_ids`` / ``labels`` / ``attention_mask``.

    The materialising pass, as opposed to ``EncodedDataset`` (the view over what it leaves behind):
    needed where the row count itself depends on encoding (``truncation_strategy='split'``), or on a
    stream, which has no separate pass to put encoding in.
    """

    def __init__(self,
                 template: 'Template',
                 *,
                 seed: int = 42,
                 sample_factory: Optional[Callable[[Dict[str, Any]], Any]] = None):
        super().__init__(seed=seed)
        self.template = template
        self.sample_factory = sample_factory

    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sample = self.sample_factory(row) if self.sample_factory is not None else row
        return self.template.encode(sample, return_length=True)
