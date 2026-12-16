// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DRAM Guard proof of concept: feed the `dram_guard` hint policy from the Guard registrar.
//!
//! The registrar (`components/src/dynamo/dram_guard/registrar.py`) publishes on the event plane
//! of the endpoint `<namespace>.dram_guard.inventory`, reusing the multimodal embedding cache's
//! delta event: `added_keys` and `removed_keys` hold decimal engine block hashes and one
//! `endpoint=<Guard KV control endpoint>` key. This task applies every event to the
//! [`GuardInventory`](dynamo_kv_router::plugins::experimental::dram_guard::GuardInventory)
//! of the router's own namespace and routing partition: the router's hint policies are scoped
//! to the same namespace (`KvRouter::new`), so routers of two namespaces serving one model
//! never see or use each other's Guard.
//! Events lost while it reconnects are not replayed.

use std::time::Duration;

use dynamo_kv_router::plugins::experimental::dram_guard::guard_inventory;
use dynamo_router_protocol::identity::RoutingPartitionRef;
use dynamo_runtime::CancellationToken;
use dynamo_runtime::component::Component;
use dynamo_runtime::protocols::EndpointId;
use dynamo_runtime::traits::DistributedRuntimeProvider;
use dynamo_runtime::transports::event_plane::EventSubscriber;
use dynamo_state_sync::indexer::{
    MULTIMODAL_EMBEDDING_CACHE_SUBJECT, MultimodalEmbeddingCacheEvent,
};

/// The registrar's component and endpoint, in the router's namespace.
pub const DRAM_GUARD_COMPONENT: &str = "dram_guard";
pub const DRAM_GUARD_ENDPOINT: &str = "inventory";

const RECONNECT_BACKOFF: Duration = Duration::from_secs(5);

/// Subscribe to the registrar in `component`'s namespace until `cancel` fires.
pub(crate) fn start_subscriber(
    component: &Component,
    partition: RoutingPartitionRef<'_>,
    cancel: CancellationToken,
) {
    let drt = component.drt().clone();
    let endpoint = EndpointId {
        namespace: component.namespace().name(),
        component: DRAM_GUARD_COMPONENT.to_string(),
        name: DRAM_GUARD_ENDPOINT.to_string(),
    };
    let inventory = guard_inventory(&endpoint.namespace, partition);
    tokio::spawn(async move {
        loop {
            match EventSubscriber::for_endpoint_id(
                &drt,
                &endpoint,
                MULTIMODAL_EMBEDDING_CACHE_SUBJECT,
            )
            .await
            {
                Ok(subscriber) => {
                    tracing::info!(%endpoint, "Subscribed to the DRAM Guard registrar");
                    let mut subscriber = subscriber.typed::<MultimodalEmbeddingCacheEvent>();
                    loop {
                        tokio::select! {
                            _ = cancel.cancelled() => return,
                            event = subscriber.next() => match event {
                                Some(Ok((_, event))) => inventory
                                    .apply_keys(&event.update.added_keys, &event.update.removed_keys),
                                Some(Err(error)) => {
                                    tracing::warn!(%error, "DRAM Guard registrar event failed; reconnecting");
                                    break;
                                }
                                None => break,
                            },
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(%error, "Cannot subscribe to the DRAM Guard registrar; retrying");
                }
            }
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(RECONNECT_BACKOFF) => {}
            }
        }
    });
}
