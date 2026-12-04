# Lab weight transfer (standing rule)

Wes, Friday 4 December 2026, 11:00 America/New_York. This is a standing Benchmark Lab rule for every model, not a one-off.

Every weight file crosses the internet once.

- Download a given Hugging Face repo, GGUF set, or container image on exactly one lab machine.
- Copy it to any other Spark over the direct Spark-to-Spark link (`rsync` for cache snapshots and GGUF files, preserving blobs and snapshot symlinks; `docker save` piped to `docker load` for images).
- Never run `hf download`, `huggingface-cli download`, or `docker pull` for a repo or image that already exists on the other Spark.
- Before any internet fetch, check both Sparks and the lab host. If a copy is already on one machine, transfer it locally; do not fetch it again.
- Pin the revision or image digest, then verify byte counts and file hashes on both sides after the copy.

The live lab copy of this rule, including the Qwen4-35B-A3B card ids, is `STANDING-WEIGHTS-TRANSFER.md` in the benchlab tree (a sibling of the leaderboard-fill `PROTOCOL.md`). That protocol file was left unchanged so its v3 pin hash would stay stable.
