from typing import Iterator, List, Optional, Sequence

import torch


class BaseSampler(torch.utils.data.Sampler[int]):
    def __iter__(self) -> Iterator[int]:
        raise NotImplementedError("__iter__ method needs to be overridden in subclass")

    def get_last_indices_loaded(self) -> Sequence[int]:
        raise NotImplementedError("get_last_indices_loaded is not implemented")
