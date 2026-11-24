from typing import Any, TypeAlias

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from typing_extensions import overload

from xtuner.v1.loss.ce_loss import LMHeadLossContext


Loss: TypeAlias = torch.Tensor
Logits: TypeAlias = torch.Tensor
Weight: TypeAlias = torch.Tensor | DTensor
Bias: TypeAlias = torch.Tensor | DTensor | None
HiddenStates: TypeAlias = torch.Tensor
Labels: TypeAlias = torch.Tensor


class LMHead(nn.Linear):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.vocab_parallel_size = 1
        self.vocab_start_index = 0
        self.vocab_end_index = self.out_features
        self.vocab_group: dist.ProcessGroup | None = None

    def set_vocab_parallel(
        self,
        size: int,
        start_index: int,
        end_index: int,
        group: dist.ProcessGroup,
    ) -> None:
        """Record the vocabulary slice this rank owns.

        Args:
            size (int): Number of vocabulary shards.
            start_index (int): First global vocabulary id owned by this rank.
            end_index (int): One past the last global vocabulary id owned by this rank.
            group (torch.distributed.ProcessGroup): Group whose ranks partition the vocabulary.
        """
        if size <= 1:
            raise ValueError("vocab parallel size must be greater than 1")
        if not 0 <= start_index < end_index <= self.out_features:
            raise ValueError("invalid vocabulary slice")
        self.vocab_parallel_size = size
        self.vocab_start_index = start_index
        self.vocab_end_index = end_index
        self.vocab_group = group

    @overload  # type: ignore[override]
    def forward(
        self, hidden_states: HiddenStates, loss_ctx: None = None
    ) -> tuple[None, tuple[Logits | None, dict[str, Any]]]: ...

    @overload  # type: ignore[override]
    def forward(
        self, hidden_states: HiddenStates, loss_ctx: LMHeadLossContext
    ) -> tuple[Loss, tuple[Logits | None, dict[str, Any]]]: ...

    def forward(  # type: ignore[override]
        self, hidden_states: torch.Tensor, loss_ctx: LMHeadLossContext | None = None
    ) -> tuple[Loss | None, tuple[Logits | None, dict[str, Any]]]:
        """Forward pass of the language model head."""
        if isinstance(self.weight, DTensor):
            w = self.weight.to_local()
            if self.bias is not None:
                assert isinstance(self.bias, DTensor), "Bias should be a DTensor if weight is a DTensor"
                b = self.bias.to_local()
            else:
                b = None
        else:
            w = self.weight
            b = self.bias
        if loss_ctx is None:
            if self.vocab_parallel_size > 1:
                raise NotImplementedError("A vocab-parallel lm_head cannot return full logits")
            logits = F.linear(hidden_states, w, b)
            return None, (logits.float(), {})
        if self.vocab_parallel_size > 1:
            if type(loss_ctx) is not LMHeadLossContext:
                raise NotImplementedError("A vocab-parallel lm_head supports only the plain CE loss context")
            return loss_ctx.forward(
                hidden_states,
                w,
                b,
                vocab_start_index=self.vocab_start_index,
                vocab_end_index=self.vocab_end_index,
                vocab_group=self.vocab_group,
            )
        else:
            return loss_ctx.forward(hidden_states, w, b)

    @overload  # type: ignore
    def __call__(
        self, hidden_states: HiddenStates, loss_ctx: None = None
    ) -> tuple[None, tuple[Logits | None, dict[str, Any]]]: ...

    @overload  # type: ignore
    def __call__(
        self, hidden_states: HiddenStates, loss_ctx: LMHeadLossContext
    ) -> tuple[Loss, tuple[Logits | None, dict[str, Any]]]: ...

    __call__ = nn.Module.__call__
