# Compress CPU tensors in SimpleStorage

A multimodal agent can keep many screenshots in each training sample.
Enable zstd on the column that holds those tensors to reduce network traffic
and the memory that storage units use between rollout and training.

Pass this configuration to `tq.init()` when you start the queue.

```yaml
backend:
  SimpleStorage:
    compression:
      enabled: true
      fields: [multi_modal_inputs]
      threshold_bytes: 65536
```

Compression is off by default. Omit `fields` or set it to `null` to select
all columns. Use `fields: [input_ids, responses]` to select token tensors
instead. Names refer to top-level columns. An empty list selects none.

The threshold defaults to 64 KiB and must be a positive integer. It applies
to each dense CPU tensor in a sample or directly inside a plain sample
dictionary. Deeper containers stay raw. For example, a large `pixel_values` tensor can qualify while
`image_grid_thw` in the same dictionary stays raw. SimpleStorage keeps the
original tensor if compression saves too little to cover the metadata.

The client compresses ordinary puts before transfer. Storage units keep
the compressed values and return them on reads. The client restores the
original shape, dtype, and bits in writable CPU memory. The trainer still
needs room for the full batch. Measure put and get latency on your workload.
The CPU cost can outweigh the transfer savings on fast local connections.

Storage units decompress values before a read parser, a merge, or a
[selective dump](data_dump.md). Writes with a put parser, merge results,
and rows loaded from a selective dump stay uncompressed.
[Checkpoints](checkpoint.md) preserve compressed values. A reader can mix
raw and compressed samples even when compression is off.
