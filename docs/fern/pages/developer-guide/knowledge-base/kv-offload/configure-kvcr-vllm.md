---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Configure KVCR for vLLM
subtitle: Run the Dynamo KV router and a KVCR-enabled vLLM worker on one GPU server
---

These commands run the Dynamo frontend and a vLLM worker with a KVCR tier on one host with two GPUs. Pick a variant:

- **Guard** (recommended): the KVCR pool lives in a separate Guard service and survives a worker crash.
- **KVCR pool**: KVCR keeps its own pool of shareable blocks in the worker, sized separately from vLLM's CPU cache. The pool is lost when the worker crashes.
- **Peer-only** (testing only): workers fetch from each other's vLLM CPU cache.

## Before You Begin

- A Linux host with two NVIDIA GPUs.
- A runtime with matching Dynamo, vLLM, KVCR 0.2.1, and NIXL builds. Dynamo release images do not include the KVCR package yet; build one with the [KVCR vLLM quick start](https://github.com/ai-dynamo/kvcr/blob/release/0.2.1/docs/quick-start-vllm.md) (`Dockerfile.quick-start-vllm`) and run the commands below inside it.
- Enough `/dev/shm` for vLLM's CPU cache (`cpu_bytes_to_use` for every rank) and any Guard pools. The quick start gives the container 8 GB, which covers the KVCR pool example; for the Guard example, start the container with about 35 GB of `/dev/shm` per worker (`docker run --shm-size`).
- These environment variables, for one host without etcd or NATS. The quick-start image already sets them:

  | Variable | Value | Purpose |
  |---|---|---|
  | `DYN_DISCOVERY_BACKEND`, `DYN_FILE_KV` | `file`, `/tmp/dynamo-kvcr` | The frontend and workers find each other through files in this directory instead of etcd. |
  | `DYN_REQUEST_PLANE` | `tcp` | Sends requests to workers over TCP instead of NATS. |
  | `DYN_EVENT_PLANE` | `zmq` | Sends KV events to the router over ZeroMQ instead of NATS. |
  | `PYTHONHASHSEED` | `0` | Makes block hashes identical across processes, so the router matches blocks from different workers. |
  | `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES` | `1` | Publishes block hashes as integers, the form the router indexes. |

Each command below runs in the foreground; use a separate terminal for each. A worker is ready when `curl -s localhost:8000/v1/models` lists the model.

## Start the Frontend

KVCR fetches are planned by the KV router, so the frontend runs with `--router-mode kv` and the `kvcr` worker-selection policy, which turns on the KV fetch hints that tell a worker which peer holds a prefix. The default policy sends none:

```bash
DYN_ROUTER_WORKER_SELECTION_POLICY=kvcr python3 -m dynamo.frontend --router-mode kv --http-port 8000
```

## Start a Worker

This worker has two data-parallel ranks, and they act as peers. Each rank has a small vLLM CPU cache (`cpu_bytes_to_use`) and a KVCR pool (`secondary_g2_slots`), and fetches blocks from the other rank's pool.

```bash
export MODEL=Qwen/Qwen3-0.6B

export KV_TRANSFER_CONFIG='{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "spec_name": "TieringOffloadingSpec",
    "cpu_bytes_to_use": 2000000000,
    "self_describing_kv_events": true,
    "secondary_tiers": [{
      "type": "kvcr",
      "router_capabilities": ["router_hint"],
      "control_ports": [17771, 17772],
      "control_advertise_host": "127.0.0.1",
      "secondary_g2_slots": 1024,
      "enable_telemetry": true
    }]
  }
}'

CUDA_VISIBLE_DEVICES=0,1 DYN_SYSTEM_PORT=8081 python3 -m dynamo.vllm \
  --model "$MODEL" \
  --data-parallel-size 2 \
  --block-size 64 \
  --enable-prefix-caching \
  --kv-transfer-config "$KV_TRANSFER_CONFIG" \
  --kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:20081","enable_kv_cache_events":true}'
```

`--kv-events-config` publishes the worker's cache contents to the router; without it the router never sends hints. `DYN_SYSTEM_PORT` exposes the worker's `/metrics`. To confirm a transfer, see [Verify and Monitor KVCR](kvcr-testing-monitoring-vllm.md).

For a quick functional test you can remove `secondary_g2_slots` (peer-only): ranks then fetch from each other's vLLM CPU cache. Keep the pool for real use: it is faster, because KVCR registers it once at startup and transfers do not wait for vLLM to pin memory.

## Size the Tiers

`secondary_g2_slots` is a number of KV blocks, not bytes. The pool is ordinary host memory in the worker process, not `/dev/shm`. Pool size per rank = slots x bytes per block. Bytes per block for a dense model = 2 x layers x KV heads x head dim x dtype bytes x block size. For Qwen3-0.6B at block size 64 that is 7.34 MB, so 1024 slots is 7.5 GB per rank, 15 GB for this two-rank worker. After one transfer you can also read it from the worker metrics: `vllm:kvcr_transfer_bytes_total / vllm:kvcr_transfer_blocks_total`.

Host memory for cached KV is split between two tiers:

| Tier | Set by | Memory | Shared with other workers |
|---|---|---|---|
| vLLM CPU cache (engine-managed) | `cpu_bytes_to_use`, per rank | `/dev/shm` | Only until vLLM evicts the block |
| KVCR pool | `secondary_g2_slots`, or `--pool-sizes-gb` with Guard | Host memory (Guard: `/dev/shm`) | Yes, under KVCR's policy; survives a crash with Guard |

Keep the vLLM CPU cache small and give the rest of the budget to KVCR. vLLM's cache still stages every block that moves between the GPU and KVCR, and receives blocks fetched from peers, so it cannot be zero. For example, with 200 GiB of host memory per worker for Qwen3.8-27B-FP8, use 25 GiB for `cpu_bytes_to_use` and 175 GiB for KVCR: `secondary_g2_slots: 3584` (50 MiB blocks), or `--pool-sizes-gb 175` with Guard.

## Add Guard

The Guard service (`kvcr.service.server`) owns the pool. After a worker crash, the restarted worker reattaches to its blocks, and other workers can fetch them in the meantime. The [KV state agent](kvcr.md#the-kv-state-agent) (`dynamo.kv_state_agent`) keeps the router pointing at a crashed worker's blocks.

Run one Guard service per worker process: several worker processes cannot share one Guard service yet. Each data-parallel rank uses the Guard with its rank's index, so `--guard-count` must be at least the worker's data-parallel size.

Stop the worker from [Start a Worker](#start-a-worker) first: the Guard worker below uses the same GPU and ports.

1. Start the Guard service:

   ```bash
   mkdir -p /run/kvcr /dev/shm/kvcr
   python3 -m kvcr.service.server \
     --socket-path /run/kvcr/memory.sock \
     --pool-dir /dev/shm/kvcr \
     --guard-count 1 \
     --pool-sizes-gb 32 \
     --compatibility-digest qwen3-0.6b-v1 \
     --health-port 9092
   ```

   `curl localhost:9092/ready` returns `200` once the pool is ready. Registering a large pool can take tens of seconds; if the service times out at startup, raise `--startup-timeout-seconds` (default `60`). The pool lives in `/dev/shm`, and each Guard adds a 100 MiB journal to it. `--pool-sizes-gb` is the pool size in GB per Guard; size it as in [Size the Tiers](#size-the-tiers).

   > [!WARNING]
   > `--compatibility-digest` must differ whenever the weights, the KV dtype, or the KV layout differ. If two such groups of workers have the same digest, a worker can load blocks computed with other weights and return wrong output. Dynamo does not check this: it does not compare the indexer domains (the first part of `cache_owner_ids`) of workers at one endpoint. Two groups without a digest count as equal. A [capacity-only Guard](#hint-blocks-held-by-a-capacity-only-guard) compares the digest of each offer until it accepts the first one; for later offers, the offering worker compares them.

2. Start one state agent. All workers in the Dynamo namespace share it, and `--max-slots` is the number of cache owners it tracks, one per rank across those workers:

   ```bash
   DYN_SYSTEM_PORT=9091 python3 -m dynamo.kv_state_agent --max-slots 2
   ```

3. Start the worker with a Guard attachment and a `dynamo_state_agent` block:

   - `raw_advertise_host` is the address the state agent uses to read this worker's KV events. Replace `<host-ip>` with this host's IP address (`hostname -i` shows it). Dynamo rejects loopback addresses here, even on one host; `control_advertise_host` can stay `127.0.0.1`.
   - `cache_owner_ids` names this worker's cache so the router can find it after a crash. It must be unique per worker and stay the same across restarts: copy the example value and change only the last segment for each worker.

   ```bash
   export KV_TRANSFER_CONFIG='{
     "kv_connector": "OffloadingConnector",
     "kv_role": "kv_both",
     "kv_connector_extra_config": {
       "spec_name": "TieringOffloadingSpec",
       "cpu_bytes_to_use": 2147483648,
       "self_describing_kv_events": true,
       "dynamo_state_agent": {
         "raw_advertise_host": "<host-ip>",
         "cache_owner_ids": {"0": "01010101010101010101010101010101:02020202020202020202020202020202/0303030303030303/00000000000000000000000000000000"}
       },
       "secondary_tiers": [{
         "type": "kvcr",
         "kvcr_service_socket_path": "/run/kvcr/memory.sock",
         "compatibility_digest": "qwen3-0.6b-v1",
         "router_capabilities": ["router_hint"],
         "control_ports": [23280],
         "control_advertise_host": "127.0.0.1",
         "enable_telemetry": true
       }]
     }
   }'

   CUDA_VISIBLE_DEVICES=0 DYN_SYSTEM_PORT=8081 python3 -m dynamo.vllm \
     --model Qwen/Qwen3-0.6B \
     --block-size 64 \
     --enable-prefix-caching \
     --kv-transfer-config "$KV_TRANSFER_CONFIG" \
     --kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:20081","enable_kv_cache_events":true}'
   ```

   For a second worker on the same host, repeat steps 1 and 3 with its own values:

   | Setting | Worker A | Worker B |
   |---|---|---|
   | `--socket-path`, `kvcr_service_socket_path` | `/run/kvcr/memory.sock` | `/run/kvcrB/memory.sock` |
   | `--pool-dir` | `/dev/shm/kvcr` | `/dev/shm/kvcrB` |
   | `--health-port` | `9092` | `9093` |
   | `CUDA_VISIBLE_DEVICES` | `0` | `1` |
   | `control_ports` | `[23280]` | `[23281]` |
   | KV-events endpoint | `tcp://*:20081` | `tcp://*:20082` |
   | `DYN_SYSTEM_PORT` | `8081` | `8082` |
   | `cache_owner_ids` last segment | `...0000` | `...0001` |

## Hint Blocks Held by a Capacity-Only Guard

> [!NOTE]
> **Experimental.** Needs a KVCR build whose Guard service has the `--residency-port` option.

A [capacity-only Guard](https://github.com/ai-dynamo/kvcr/blob/main/docs/dev-guide.md) has no worker, so no engine reports its blocks. Instead, it sends the list of its blocks to a port once a second. The frontend listens there and publishes the blocks as a cache owner of their own, so routers can name the Guard in fetch hints. They never route requests to the Guard.

Dynamo does not fill the Guard. Whatever sends it blocks (KVCR `kv.prefetch` or `kv.move`) must be configured with the address set by the Guard's `--control-advertise-host` and `--control-port`. Do not wait for that address in the list: the Guard sends nothing until it accepts its first blocks.

> [!WARNING]
> **Weight changes.** Block keys do not include the model weights, so a worker can load old blocks after a change of weights and return wrong output. Restarting only the workers is not enough: a worker's own Guard service that keeps running with the same digest gives the old blocks back to it. A capacity-only Guard also keeps its blocks, and neither a prefix cache reset nor `kv.invalidate` clears it. Change all workers together, not one after another:
>
> 1. Stop traffic, and then stop all workers.
> 2. Stop every Guard service: the ones of the workers and the capacity-only one. A Guard service always starts with a new, empty pool.
> 3. Start the Guard services with a new `--compatibility-digest`.
> 4. Start the workers with the new weights and the same new `compatibility_digest`. Then resume traffic.
>
> **LoRA adapters.** Block keys contain an adapter's name and path, not its content, so an adapter that you replace under the same name and path needs the same procedure. If workers download the adapter, also delete its cached copy before you start them: a worker reuses a downloaded copy even if the source changed.
>
> **Media.** Block keys contain a media identifier, not the content, so never reuse an identifier, such as an image `uuid`, for other media. If the frontend uses [exact image routing](../../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md) without `--frontend-decoding`, and a request names no `uuid`, the identifier comes from the image's URL: do not change the image behind a URL, but use a new URL.

Before you start:

- Upgrade every router first. An older router ignores the Guard, and briefly drops its other cache owners each time a Guard starts or stops. It does the same when a frontend withdraws the Guard's blocks and publishes them again, after 3 seconds without a list or a failed publish.
- Run aggregated workers that use the [KV state agent](kvcr.md#the-kv-state-agent). The Dynamo operator does not start a state agent, so add it to your deployment. The router sends hints only between workers of the same type, and the Guard counts as aggregated.
- Set the same compatibility digest on the Guard and on every worker that may use its blocks. It is the only protection against [mixing incompatible blocks](#add-guard).

1. Start a separate Guard service for it, with its own `--socket-path` and `--pool-dir`. Do not add these options to the service that your workers use, because it would then refuse the workers:

   ```bash
   mkdir -p /run/kvcr-capacity /dev/shm/kvcr-capacity
   python3 -m kvcr.service.server \
     --socket-path /run/kvcr-capacity/memory.sock \
     --pool-dir /dev/shm/kvcr-capacity \
     --guard-count 1 \
     --pool-sizes-gb 32 \
     --compatibility-digest qwen3-0.6b-v1 \
     --control-port 23290 \
     --control-advertise-host 10.0.0.5 \
     --residency-port 7001 \
     --vllm-group-count 1
   ```

2. Start the frontend with the address of the Guard, before the workers fill their caches. It can start before the Guard and before the workers:

   ```bash
   DYN_ROUTER_WORKER_SELECTION_POLICY=kvcr python3 -m dynamo.frontend \
     --router-mode kv \
     --http-port 8000 \
     --kv-cache-block-size 64 \
     --kvcr-guard-address 10.0.0.5:7001 \
     --kvcr-guard-worker-endpoint dynamo/backend/generate
   ```

   | Option | Meaning |
   |---|---|
   | `--kv-cache-block-size` | The workers' `--block-size`. |
   | `--kvcr-guard-address` | The Guard's IP address, with the `--residency-port` from step 1, and no scheme. A hostname works too. |
   | `--kvcr-guard-worker-endpoint` | The workers' endpoint, as `NAMESPACE/COMPONENT/ENDPOINT`. Workers with `DYN_NAMESPACE_WORKER_SUFFIX` add it to their namespace: use the full `<base>-<suffix>`. |

   The two `--kvcr-guard-*` options require each other and `--kv-cache-block-size`. They cannot be combined with `--direct`. The frontend needs the endpoint because it does not learn it from discovery yet. After a rollout that changes the workers' namespace, restart the frontend with the new endpoint; until then, the new workers get no hints for the Guard.

With several frontends, give each one the same options. Each publishes, under a cache owner ID of its own with a random last segment, the listed blocks whose contents it has learned. So a router keeps up to one copy of a block per frontend, and hints for the block continue while one frontend is down if another one has learned it.

A restarted frontend knows none of the Guard's blocks at first. It learns a block when a worker stores it again. Learning a block from another frontend is best effort: a running frontend does not repeat what it has already published, and one that starts late can miss the first events when the other publishes again. Hints for a block continue as long as a running frontend knows it. After a restart of the last one that does, they come back only when a worker stores the block again. A rolling restart of all frontends can do this to all of the Guard's blocks.

An error while publishing does not stop the frontend. It logs how many blocks the Guard listed, how many of them it published, and how many it does not know, whenever these numbers change. It also warns `No worker at this endpoint has described a block of the KVCR Guard` when it knows none of them. That is normal for a moment after a start. If `published` stays `0` although workers store blocks that the Guard holds, check:

- The endpoint: compare `kv_state_endpoint` in the warning with the endpoint that the router uses for the workers.
- The state agent: if it is missing, or restarted without a restart of the workers, the frontend does not learn their blocks.
- The descriptions of the blocks: the frontend does not publish a block that no worker has described since it started (counted as `unknown`), or that workers described in conflicting ways (listed, but neither published nor unknown).

Limits:

- A frontend serves one Guard.
- The Guard lists at most 16,384 blocks, the ones stored last. It still serves older blocks, but they get no hints. Neither does a listed block that follows an unlisted one in the prompt.
- The frontend publishes blocks from all workers at the endpoint, whatever their `cache_owner_ids`. Only the [compatibility digest](#add-guard) keeps workers with other weights or another KV layout from loading them.
- The Guard's address is fixed. If its IP address changes, restart the frontend with the new one.
- The frontend learns what a block contains from the KV events of workers, and of other frontends that publish a Guard. It keeps this only in memory and cannot replay the events. A block that it does not know gets no hints from this frontend's list until a worker stores it again or, as best effort, another frontend publishes it again. It does not know a block that:
  - was stored before the frontend started. So a restart of the frontend loses what it learned, although the Guard still holds the blocks.
  - reaches the Guard only after workers have stored many other blocks since: 32,768 to 65,536 if the Guard is empty, and only 16,384 to 32,768 if it holds 16,384 blocks.
  - was stored while the frontend had no subscription to the KV events. When the subscription fails, the frontend withdraws the Guard's blocks and subscribes again after 1 second. A failed connection to the Guard does not interrupt the subscription.
- A restart of the state agent or of a worker does not change the Guard's published blocks. Workers do not reconnect to a restarted state agent: restart every worker that was connected to it. Until then, the router does not see their cached blocks, and new blocks in the Guard get no hints.
- After 3 seconds without a valid list, for example while the Guard restarts, the frontend withdraws all of the Guard's blocks, and publishes them again when the next list arrives. If that list arrives while a publication is still running, the frontend can miss the silence and keep the blocks; the list then corrects them.
- The frontend sends one event per block, also when it publishes all blocks again. If the list changes during a long publication, the old one is still sent to the end, and the workers' KV events wait. Only a silent or restarted Guard stops it early.
- The frontend rejects a message frame over 1 MiB. This bounds the Guard's list, which is one frame, but not a message of many frames, so set `--kvcr-guard-address` only to an address that you trust.
- A worker can start to serve before the router has loaded the list of the Guard's blocks. Requests that arrive before that get no hint for these blocks, and the worker computes them.
- If the router misses the last change to the Guard's blocks, it notices after about 6 seconds and then needs a new snapshot. It retries until it gets one, so the total time has no upper bound.
- The withdrawal at shutdown is best effort. It starts at once, while running HTTP requests finish within a limit of their own, `DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS`. After they have ended, or that limit has passed, the frontend waits at most 5 more seconds for the withdrawal; this limits only that wait, not the whole shutdown. If discovery hangs, it then logs `Exiting before the KVCR Guard blocks are withdrawn` and exits, and its record stays behind, as after a kill. With `etcd`, it expires with the frontend's lease, after 30 seconds (`ETCD_LEASE_TTL`). With `file`, it expires after 10 seconds, and another Dynamo process that uses the directory deletes it. With `kubernetes`, it does not expire, but counts only until the Pod is no longer ready.
- While the Guard is silent, while an old list is still being sent, after a missed change, and after the frontend is killed, a hint can name a block that is gone; the worker then computes it.
- The Guard has no topology domain. A worker whose `kv_transfer_domain` is required gets no hints for it.

## Configuration Reference

Fields of the KVCR entry in `secondary_tiers`:

| Field | Required | Default | Meaning |
|---|---|---|---|
| `router_capabilities` | Yes | - | Must include `router_hint`; the worker does not start without it. |
| `control_ports` | Yes | - | One port per local data-parallel rank, in rank order. |
| `control_advertise_host` | On more than one host | Hostname | Address peers use to reach this worker. Loopback works only on one host. |
| `control_host` | No | `0.0.0.0` | Bind address for the control port. |
| `secondary_g2_slots` | No | `0` | KVCR pool size, in KV blocks. Ignored when Guard is configured. |
| `kvcr_service_socket_path`, `compatibility_digest` | With Guard, together | - | Attach to a Guard service. The digest must match the service's and change when the model, weights, dtype, or block layout changes. |
| `operation_timeout_ms` | No | `1000` | Deadline for one KVCR operation. |
| `abandon_timeout_ms` | No | `5000` | At least twice `operation_timeout_ms`. |
| `enable_telemetry` | No | `false` | Exposes `vllm:kvcr_*` metrics on the worker's `DYN_SYSTEM_PORT`. |

Fields of `kv_connector_extra_config` that KVCR depends on:

| Field | Required | Default | Meaning |
|---|---|---|---|
| `cpu_bytes_to_use` | Yes | - | Size of vLLM's own CPU cache per rank, in `/dev/shm`. Not a KVCR pool. |
| `self_describing_kv_events` | With a pool, Guard, or disk tier | `false` | Set to `true` in every configuration; the router needs it to index KVCR's tiers. The worker does not start without it when a pool, Guard, or disk tier is configured. |
| `dynamo_state_agent.raw_advertise_host` | With the state agent | - | Non-loopback address where the state agent reads this worker's KV events. |
| `dynamo_state_agent.cache_owner_ids` | With the state agent | - | Stable, unique ID of this worker's cache, keyed by global data-parallel rank (for example `"0"`). |

## Related Topics

- [Verify and Monitor KVCR](kvcr-testing-monitoring-vllm.md)
- [Deploy KVCR with vLLM](kvcr-kubernetes-vllm.md)
- [Deploy KVCR Guard with vLLM](kvcr-guard-kubernetes-vllm.md)
- [KV Cache Runner (KVCR)](kvcr.md)
