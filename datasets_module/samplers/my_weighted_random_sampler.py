import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from typing import Iterator, List, Optional, Sequence

import torch

import datasets_module.samplers.base_sampler as base_sampler_file


class MyWeightedRandomSampler(base_sampler_file.BaseSampler):
    r"""Samples elements from ``[0,..,len(weights)-1]`` with given probabilities (weights).

    Args:
        weights (sequence)   : a sequence of weights, not necessary summing up to one
        num_samples (int): number of samples to draw
        replacement (bool): if ``True``, samples are drawn with replacement.
            If not, they are drawn without replacement, which means that when a
            sample index is drawn for a row, it cannot be drawn again for that row.
        generator (Generator): Generator used in sampling.
    """

    weights: torch.Tensor
    num_samples: int
    replacement: bool

    def __init__(
        self,
        weights: Sequence[float],
        num_samples: int,
        replacement: bool = True,
        generator=None,
    ) -> None:
        if (
            not isinstance(num_samples, int)
            or isinstance(num_samples, bool)
            or num_samples <= 0
        ):
            raise ValueError(
                f"num_samples should be a positive integer value, but got num_samples={num_samples}"
            )
        if not isinstance(replacement, bool):
            raise ValueError(
                f"replacement should be a boolean value, but got replacement={replacement}"
            )

        weights_tensor = torch.as_tensor(weights, dtype=torch.double)
        if len(weights_tensor.shape) != 1:
            raise ValueError(
                "weights should be a 1d sequence but given "
                f"weights have shape {tuple(weights_tensor.shape)}"
            )

        self.weights = weights_tensor
        self.num_samples = num_samples
        self.replacement = replacement
        self.generator = generator
        self.last_indices_loaded: Optional[List[int]] = (
            None  # optional means None or List, like Union[None, List[int]]
        )

    def get_last_indices_loaded(self):
        return self.last_indices_loaded

    def __iter__(self) -> Iterator[int]:
        indices_to_load = torch.multinomial(
            self.weights, self.num_samples, self.replacement, generator=self.generator
        ).tolist()
        self.last_indices_loaded = indices_to_load
        yield from iter(indices_to_load)

    def __len__(self) -> int:
        return self.num_samples
