"""Configuration objects for checkpointed executions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

COMPILE_BACKENDS: tuple[str | None, ...] = (None, "eager", "aot_eager")


@dataclass(frozen=True)
class CheckpointConfig:
    """A bounded checkpoint configuration to compare against ordinary execution.

    ``region_mask`` selects which sequential regions are checkpointed.  ``None``
    means every region.  ``compile_backend`` mirrors ``torch.compile``'s
    ``backend=`` argument; ``None`` means eager execution without compilation.
    """

    use_reentrant: bool = False
    preserve_rng_state: bool = True
    compile_backend: str | None = None
    region_mask: tuple[bool, ...] | None = None

    def __post_init__(self) -> None:
        if self.compile_backend is not None and not isinstance(self.compile_backend, str):
            raise TypeError("compile_backend must be None or a backend name string")
        if self.region_mask is not None:
            object.__setattr__(
                self, "region_mask", tuple(bool(flag) for flag in self.region_mask)
            )

    def mask_for(self, n_regions: int) -> tuple[bool, ...]:
        if n_regions < 1:
            raise ValueError("a case must contain at least one region")
        if self.region_mask is None:
            return (True,) * n_regions
        if len(self.region_mask) != n_regions:
            raise ValueError(
                f"region_mask has {len(self.region_mask)} entries for {n_regions} regions"
            )
        return self.region_mask

    def with_mask(self, mask: tuple[bool, ...] | list[bool]) -> CheckpointConfig:
        return replace(self, region_mask=tuple(bool(flag) for flag in mask))

    def with_(self, **changes: Any) -> CheckpointConfig:
        return replace(self, **changes)

    def to_dict(self, n_regions: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "use_reentrant": self.use_reentrant,
            "preserve_rng_state": self.preserve_rng_state,
            "compile_backend": self.compile_backend,
            "region_mask": list(self.region_mask) if self.region_mask is not None else None,
        }
        if n_regions is not None:
            payload["effective_region_mask"] = list(self.mask_for(n_regions))
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CheckpointConfig:
        mask = payload.get("region_mask")
        return cls(
            use_reentrant=bool(payload.get("use_reentrant", False)),
            preserve_rng_state=bool(payload.get("preserve_rng_state", True)),
            compile_backend=payload.get("compile_backend"),
            region_mask=tuple(bool(v) for v in mask) if mask is not None else None,
        )
