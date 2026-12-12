# Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The TransferQueue Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lossless per-sample tensor compression for SimpleStorage."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import zstandard as zstd


class _ZstdTensor:
    """Keep a distinct type across both MessagePack's pickle extension and checkpoints."""

    def __init__(self, tensor: torch.Tensor, frame: bytes):
        self.dtype = tensor.dtype
        self.shape = tuple(tensor.shape)
        self.frame = frame

    def decode(self) -> torch.Tensor:
        """Inflate into the final writable buffer without a second full-size copy."""
        tensor = torch.empty(self.shape, dtype=self.dtype, device="cpu")
        raw = memoryview(tensor.flatten().view(torch.uint8).numpy())
        if zstd.frame_content_size(self.frame) != len(raw):
            raise ValueError("Compressed tensor size does not match its shape and dtype")
        with zstd.ZstdDecompressor().stream_reader(self.frame) as reader:
            while raw:
                n = reader.readinto(raw)
                if not n:
                    raise ValueError("Incomplete zstd tensor")
                raw = raw[n:]
        return tensor


def _map_sample(value: Any, transform: Callable[[Any], Any]) -> Any:
    # A sample can be a tensor or a record such as {pixel_values, image_grid_thw}.
    # Leave arbitrary objects inside the record to the existing serializer.
    if type(value) is dict:
        return {key: transform(item) for key, item in value.items()}
    return transform(value)


class TensorCompression:
    """Select top-level fields and compress each qualifying tensor independently."""

    def __init__(self, config: Mapping[str, Any]):
        fields = config.get("fields")
        if fields is not None and (
            isinstance(fields, str) or not isinstance(fields, Sequence) or not all(isinstance(f, str) for f in fields)
        ):
            raise ValueError("compression.fields must be a list of field names or null")
        self.fields = None if fields is None else frozenset(fields)
        self.threshold = config.get("threshold_bytes", 65536)
        if type(self.threshold) is not int or self.threshold <= 0:
            raise ValueError("compression.threshold_bytes must be a positive integer")

    def _compress(self, value: Any) -> Any:
        if (
            not isinstance(value, torch.Tensor)
            or value.device.type != "cpu"
            or value.layout != torch.strided
            or value.is_nested
            or value.is_quantized
            or value.nbytes < self.threshold
        ):
            return value

        raw = value.detach().resolve_conj().resolve_neg().contiguous().flatten().view(torch.uint8).numpy()
        frame = zstd.ZstdCompressor().compress(raw)
        # Leave room for the type and shape in the pickle extension.
        return _ZstdTensor(value, frame) if len(frame) + 256 < value.nbytes else value

    def compress(self, data: dict[str, Any]) -> dict[str, Any]:
        """Transform routed columns without changing the caller's tensors or dictionaries."""
        result = data.copy()
        for name, values in data.items():
            if self.fields is not None and name not in self.fields:
                continue
            if isinstance(values, torch.Tensor) and values.nbytes < len(values) * self.threshold:
                continue
            if isinstance(values, list | torch.Tensor):
                result[name] = [_map_sample(v, self._compress) for v in values]
        return result


def is_compressed(value: Any) -> bool:
    """Detect compressed samples even when reading a checkpoint with compression off."""
    if type(value) is dict:
        return any(isinstance(v, _ZstdTensor) for v in value.values())
    return isinstance(value, _ZstdTensor)


def restore(value: Any) -> Any:
    """Restore a sample according to its contents, independent of the writer's settings."""
    if not is_compressed(value):
        return value
    return _map_sample(value, lambda v: v.decode() if isinstance(v, _ZstdTensor) else v)


def restore_columns(data: dict[str, list]) -> dict[str, list]:
    """Restore per-sample columns for consumers that need the original values."""
    return {name: [restore(v) for v in values] for name, values in data.items()}
