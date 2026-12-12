# Compress CPU tensors in SimpleStorage

Agents that work with images or other visual data keep large tensors in each
training sample. SimpleStorage keeps every sample in host RAM until it is
cleared. To lower peak host RAM, enable zstd compression on the columns that
hold those tensors. Compression also reduces network traffic between nodes.

Enable compression for columns where each sample holds large tensors with
repeated content, such as image or video pixels. Screenshots with flat areas
shrink by more than 30 times. Columns that are small in each sample, such as
token IDs and masks, save little memory. Floating-point model outputs, such as
log probabilities, are close to random and barely compress.

Pass this configuration to `tq.init()` when you start the queue.

```yaml
backend:
  SimpleStorage:
    compression:
      enabled: true
      fields: [multi_modal_inputs]
      threshold_bytes: 65536
```

Compression is off by default. `fields` lists top-level column names. Omit
`fields` or set it to `null` to compress every column.

`threshold_bytes` applies to each tensor of one sample, not to the whole
column. For example, a large `pixel_values` tensor is compressed while
`image_grid_thw` in the same dictionary stays raw. The default is 64 KiB.

The client compresses tensors on put and decompresses them on get. Reads
return the original tensors, bit for bit. Compression shrinks only the copy in
storage units. The trainer still needs room for the full decoded batch.
Encoding and decoding take CPU time on every put and get, so measure step time
on your workload.

Writes with a put parser stay uncompressed. [Checkpoints](checkpoint.md) keep
compressed values, and readers decode them even with compression off.
