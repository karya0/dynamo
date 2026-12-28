// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Event sources that do not run Dynamo and so cannot register themselves.
//!
//! A ready Pod with the label [`TOPIC`] is published as an event source of that topic. Its
//! annotations name the endpoint it belongs to and its ports.

use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hash, Hasher},
    net::{IpAddr, SocketAddr},
    sync::Arc,
};

use anyhow::{Context, Result};
use futures::{Stream, StreamExt};
use k8s_openapi::api::core::v1::Pod;
use kube::{
    Api, Client, ResourceExt,
    runtime::{WatchStreamExt, reflector, watcher},
};
use tokio::sync::mpsc;

use super::super::utils::INSTANCE_ID_MASK;
use crate::{
    discovery::{DiscoveryInstance, DiscoveryMetadata, EventScope},
    protocols::EndpointId,
};

const TOPIC: &str = "nvidia.com/dynamo-event-source";
const ENDPOINT: &str = "nvidia.com/dynamo-event-source-endpoint";
const FEED_PORT: &str = "nvidia.com/dynamo-event-source-feed-port";
const CONTROL_PORT: &str = "nvidia.com/dynamo-event-source-control-port";

/// Each source's metadata by its publisher ID.
pub(super) type PodSources = HashMap<u64, Arc<DiscoveryMetadata>>;

/// Sends the sources whenever a labelled Pod changes. The daemon does not wait for the first list,
/// because not every role that runs Dynamo may watch Pods.
pub(super) fn watch(client: Client, namespace: &str) -> mpsc::Receiver<PodSources> {
    let config = watcher::Config::default().labels(TOPIC);
    follow(watcher(Api::namespaced(client, namespace), config).default_backoff())
}

fn follow(
    events: impl Stream<Item = watcher::Result<watcher::Event<Pod>>> + Send + 'static,
) -> mpsc::Receiver<PodSources> {
    let (sources_tx, sources_rx) = mpsc::channel(1);
    let (pods, writer) = reflector::store();
    tokio::spawn(async move {
        let mut events = std::pin::pin!(reflector(writer, events));
        while let Some(event) = events.next().await {
            match event {
                Ok(watcher::Event::Init | watcher::Event::InitApply(_)) => {}
                Ok(_) => {
                    let pods = pods.state();
                    let sources = pods.iter().filter_map(|pod| {
                        event_source(pod).unwrap_or_else(|error| {
                            let pod = pod.name_any();
                            tracing::warn!(pod, "Ignoring an event source: {error:#}");
                            None
                        })
                    });
                    if sources_tx.send(sources.collect()).await.is_err() {
                        break;
                    }
                }
                Err(error) => tracing::warn!(%error, "Cannot watch the Pods of event sources"),
            }
        }
    });
    sources_rx
}

/// The event source that `pod` runs, while it is ready.
fn event_source(pod: &Pod) -> Result<Option<(u64, Arc<DiscoveryMetadata>)>> {
    let (Some(topic), Some(status)) = (pod.labels().get(TOPIC), &pod.status) else {
        return Ok(None);
    };
    let mut conditions = status.conditions.iter().flatten();
    if !conditions.any(|condition| condition.type_ == "Ready" && condition.status == "True") {
        return Ok(None);
    }
    let annotation = |key| pod.annotations().get(key).context(key);
    let ip: IpAddr = status.pod_ip.as_ref().context("no Pod IP")?.parse()?;
    let address = |key| {
        let port = annotation(key)?.parse().context(key)?;
        anyhow::Ok(format!("tcp://{}", SocketAddr::new(ip, port)))
    };
    let descriptor = serde_json::json!({
        "feed_address": address(FEED_PORT)?,
        "control_address": address(CONTROL_PORT)?,
    });

    // A source cannot change its descriptor, so new addresses make a new source.
    let mut hasher = DefaultHasher::new();
    (pod.uid(), descriptor.to_string()).hash(&mut hasher);
    let publisher_id = hasher.finish() & INSTANCE_ID_MASK;
    let mut metadata = DiscoveryMetadata::new();
    metadata.register_event_source(DiscoveryInstance::EventSource {
        scope: EventScope::Endpoint {
            endpoint: EndpointId::from(annotation(ENDPOINT)?.as_str()),
        },
        topic: topic.clone(),
        publisher_id,
        metadata: descriptor,
    })?;
    Ok(Some((publisher_id, Arc::new(metadata))))
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use crate::discovery::DiscoveryInstanceId;
    use std::time::Duration;

    /// A Pod with two containers, as Kubernetes reports it.
    fn pod(name: &str, ip: &str, ready: bool) -> Pod {
        serde_json::from_value(serde_json::json!({
            "metadata": {
                "name": name,
                "namespace": "default",
                "uid": format!("uid-of-{name}"),
                "labels": {"app": "guard", TOPIC: "kvcr-guards-v1"},
                "annotations": {
                    ENDPOINT: "ns.workers.generate", FEED_PORT: "23281", CONTROL_PORT: "23280",
                },
            },
            "status": {
                "podIP": ip,
                "conditions": [
                    {"type": "PodScheduled", "status": "True"},
                    {"type": "Ready", "status": if ready { "True" } else { "False" }},
                ],
            },
        }))
        .unwrap()
    }

    /// A daemon that knows of no workers, and the Pod events it gets.
    struct Daemon {
        pods: mpsc::UnboundedSender<watcher::Result<watcher::Event<Pod>>>,
        list_state: ListState,
        events: broadcast::Receiver<DiscoveryEvent>,
        _readiness_tx: mpsc::Sender<ReadinessEvent>,
        _cr_tx: mpsc::Sender<CrEvent>,
        _task: tokio_util::task::AbortOnDropHandle<Result<()>>,
    }

    impl Daemon {
        async fn start() -> Self {
            let (pods, pod_events) = mpsc::unbounded_channel();
            let sources = follow(tokio_stream::wrappers::UnboundedReceiverStream::new(
                pod_events,
            ));
            let (readiness_tx, readiness_rx) = mpsc::channel(1);
            let (cr_tx, cr_rx) = mpsc::channel(1);
            let (event_tx, events) = broadcast::channel(16);
            let (state_tx, mut state) = watch::channel(DaemonState::Pending);
            let list_state = ListState::default();
            let outputs = DaemonOutputs {
                list_state: list_state.clone(),
                event_tx,
                state_tx,
            };
            let task = tokio::spawn(async move {
                event_loop(
                    DiscoverySource::Pod(reflector::store().0),
                    reflector::store().0,
                    readiness_rx,
                    cr_rx,
                    sources,
                    watch::channel(false).1,
                    &outputs,
                    &CancellationToken::new(),
                )
                .await
            });
            // The daemon is ready although it has not heard of the labelled Pods.
            readiness_tx.send(ReadinessEvent::Rebuild).await.unwrap();
            cr_tx.send(CrEvent::Rebuild).await.unwrap();
            state
                .wait_for(|state| *state == DaemonState::Ready)
                .await
                .unwrap();
            Self {
                pods,
                list_state,
                events,
                _readiness_tx: readiness_tx,
                _cr_tx: cr_tx,
                _task: tokio_util::task::AbortOnDropHandle::new(task),
            }
        }

        fn apply(&self, pod: Pod) {
            self.pods.send(Ok(watcher::Event::Apply(pod))).unwrap();
        }

        async fn event(&mut self) -> DiscoveryEvent {
            let event = tokio::time::timeout(Duration::from_secs(5), self.events.recv());
            event.await.expect("an event must come").unwrap()
        }

        /// Expects a new source and returns its ID and feed address.
        async fn added(&mut self) -> (DiscoveryInstanceId, String) {
            let event = self.event().await;
            let DiscoveryEvent::Added(instance) = event else {
                panic!("expected a new source, got {event:?}");
            };
            let DiscoveryInstance::EventSource { metadata, .. } = &instance else {
                panic!("not an event source: {instance:?}");
            };
            let address = metadata["feed_address"].as_str().unwrap().to_string();
            (instance.id(), address)
        }

        async fn listed(&self) -> usize {
            self.list_state.read().await.len()
        }
    }

    #[test]
    fn a_ready_pod_with_the_label_is_an_event_source() {
        let (publisher_id, metadata) = event_source(&pod("a", "fd00::1", true)).unwrap().unwrap();
        assert!(publisher_id <= crate::discovery::MAX_JSON_SAFE_PUBLISHER_ID);
        assert_eq!(
            metadata.get_all(),
            [DiscoveryInstance::EventSource {
                scope: EventScope::Endpoint {
                    endpoint: EndpointId::from("ns.workers.generate"),
                },
                topic: "kvcr-guards-v1".into(),
                publisher_id,
                metadata: serde_json::json!({
                    "feed_address": "tcp://[fd00::1]:23281",
                    "control_address": "tcp://[fd00::1]:23280",
                }),
            }]
        );

        let mut incomplete = pod("a", "10.0.0.1", true);
        incomplete.annotations_mut().remove(FEED_PORT);
        let error = event_source(&incomplete).unwrap_err();
        assert!(error.to_string().contains(FEED_PORT), "{error:#}");
    }

    #[tokio::test]
    async fn sources_come_and_go_with_their_pods() {
        let mut daemon = Daemon::start().await;
        // Neither an ordinary Pod, nor one that is not ready, nor an invalid one is a source.
        let mut ordinary = pod("ordinary", "10.0.0.8", true);
        ordinary.labels_mut().remove(TOPIC);
        let mut invalid = pod("invalid", "10.0.0.9", true);
        invalid.annotations_mut().clear();
        for ignored in [ordinary, invalid, pod("a", "10.0.0.1", false)] {
            daemon.apply(ignored);
        }
        daemon.apply(pod("a", "10.0.0.1", true));
        let (a, address) = daemon.added().await;
        assert_eq!(address, "tcp://10.0.0.1:23281");
        assert_eq!(daemon.listed().await, 1);

        // A second one beside it.
        daemon.apply(pod("b", "10.0.0.2", true));
        let (b, address) = daemon.added().await;
        assert_eq!(address, "tcp://10.0.0.2:23281");
        assert_eq!(daemon.listed().await, 2);

        // The first one is no longer ready.
        daemon.apply(pod("a", "10.0.0.1", false));
        assert_eq!(daemon.event().await, DiscoveryEvent::Removed(a.clone()));
        // It is ready again, but its sandbox was made anew with another address.
        daemon.apply(pod("a", "10.0.0.3", true));
        let (moved, address) = daemon.added().await;
        assert_eq!(address, "tcp://10.0.0.3:23281");
        assert_ne!(moved, a);
        // The same without a moment in which it was seen not ready.
        daemon.apply(pod("a", "10.0.0.4", true));
        let mut events = [daemon.event().await, daemon.event().await];
        events.sort_by_key(|event| matches!(event, DiscoveryEvent::Added(_)));
        assert_eq!(events[0], DiscoveryEvent::Removed(moved));
        assert!(matches!(events[1], DiscoveryEvent::Added(_)));

        // Another Pod replaces it while the watch is interrupted.
        let restarted = [
            watcher::Event::Init,
            watcher::Event::InitApply(pod("b", "10.0.0.2", true)),
            watcher::Event::InitDone,
        ];
        for event in restarted {
            daemon.pods.send(Ok(event)).unwrap();
        }
        assert!(matches!(daemon.event().await, DiscoveryEvent::Removed(_)));
        assert_eq!(daemon.listed().await, 1);
        let deleted = watcher::Event::Delete(pod("b", "10.0.0.2", true));
        daemon.pods.send(Ok(deleted)).unwrap();
        assert_eq!(daemon.event().await, DiscoveryEvent::Removed(b));
        assert_eq!(daemon.listed().await, 0);
        assert!(daemon.events.is_empty());
    }
}
