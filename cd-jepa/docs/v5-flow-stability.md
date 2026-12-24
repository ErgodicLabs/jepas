# CD-JEPA v5 batch stability

Compare duplicate masking on and off, keeping the v5 training recipe and 4,096-entry
FIFO queue fixed. Within each seed, both arms share the v4 context checkpoint, flow
initialization, shuffled batch order, and per-bubble mixed context draws. Run one
epoch per arm on the same 114,014 `manga_train` bubbles from `processed_v3` as
[v5](v5-flow-matching-results.md). Each arm starts with an empty queue.

From the experiment checkout on the GPU host, point `ASSET_CHECKOUT` to the existing
checkout containing `cd-jepa/data/processed_v3` and the v3 and v4 checkpoints.
Submit after the inputs are available; do not bypass the GPU queue's external-job check.

```sh
# Smoke test: append 42 to run just one pair. Default: seeds 42, 43, 44.
sparkie run --name v5-flow-stability -- \
  bash cd-jepa/scripts/run-flow-stability.sh "$ASSET_CHECKOUT"
```

Each arm writes `stability_steps.jsonl` with raw per-step InfoNCE, positive and
hardest eligible negative cosine, pre-clip gradient norm, clipping flag, and queue
fill. After queue fill and 32 warm-up observations, a spike is a loss above the
previous 32 steps' median by more than `max(0.05, 5 × 1.4826 × MAD)`, where MAD is
median absolute deviation. Compare excess magnitudes too: a noisier arm raises
its own spike threshold.

The deterministic retrieval head scores the same 512 `manga_val` rows in
`bidirectional_infill` mode before and after a spike update, 10 updates later
(if the run is still active), at step 0, and every 50 steps. The probe measures
cosine 1-in-50 Recall@1; it does not sample the flow or decode dialogue.

Compare clipping fraction on the common post-warm-up steps, the magnitude of
loss excesses, and immediate and 10-step probe changes against the pre-spike
score. Use the last `metrics.jsonl` record's
`val.manga_val.bidirectional_infill.retrieval_cloze_1in50.recall_at_1` as a
full-split retrieval check. Report paired differences per seed. A stability
improvement means fewer disruptive updates without worse held-out retrieval,
not just a lower or smoother raw loss. This run does not isolate queue size.
