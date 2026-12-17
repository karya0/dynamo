// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime},
};

use anyhow::{Context, Result, ensure};
use dynamo_kv_events::residency::ResidencyOwner;
use dynamo_kv_indexer::{ResidencyOwnerKeyExt, RouterHintSourceMetadata};
use dynamo_kv_state_agent::{
    KvStateAgentSlotConfig, StandaloneCacheOwner, StandaloneCacheOwnerConfig,
};
use dynamo_router_protocol::{identity::CacheOwnerId, worker_type::WorkerType};
use dynamo_runtime::{CancellationToken, component::Endpoint, protocols::EndpointId};
use dynamo_state_sync::{
    indexer::{GuardResidencySnapshot, RuntimeIngress},
    membership::kv_state_agent::RouterHintAdvertisement,
};
use serde::Deserialize;
use tokio::{
    fs::File,
    io::AsyncReadExt,
    time::{Instant, MissedTickBehavior},
};

const CONFIG_ENV: &str = "DYN_GUARD_RESIDENCY_CONFIG";
const POLL_INTERVAL: Duration = Duration::from_millis(500);
const MAX_CUT_AGE: Duration = Duration::from_secs(2);
const MAX_CUT_BYTES: u64 = 4 * 1024 * 1024;

/// Opt-in configuration for one Guard and aggregated router sharing a private
/// volume. Only the Guard may write the snapshot directory. The router mount
/// should be read-only. A writer publishes cuts with same-directory rename.
///
/// All eligible workers must run the paired KVCR build that enforces
/// `source_incarnation` on `kv.fetch`. Older workers can ignore that field,
/// so mixed-version operation is unsupported when this option is enabled.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuardResidencyConfig {
    pub endpoint: String,
    pub model_name: String,
    pub block_size: u32,
    /// A canonical Dynamo CacheOwnerId in the producer's indexer domain.
    pub owner_id: String,
    pub control_endpoint: String,
    pub snapshot_path: PathBuf,
    #[serde(default)]
    pub topology_domains: HashMap<String, String>,
}

impl GuardResidencyConfig {
    pub(crate) async fn from_env(
        endpoint: &Endpoint,
        model_name: Option<&str>,
    ) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os(CONFIG_ENV) else {
            return Ok(None);
        };
        let path = PathBuf::from(path);
        ensure!(
            path.is_absolute(),
            "{CONFIG_ENV} must name an absolute path"
        );
        let file = File::open(&path)
            .await
            .with_context(|| format!("opening {CONFIG_ENV}"))?;
        let config: Self = serde_json::from_slice(&read_limited(file, 16 * 1024).await?)
            .with_context(|| format!("reading {CONFIG_ENV}"))?;
        Ok((config.endpoint == endpoint.id().to_string()
            && Some(config.model_name.as_str()) == model_name)
            .then_some(config))
    }

    pub(crate) fn validate(&self) -> Result<CacheOwnerId> {
        ensure!(
            self.snapshot_path.is_absolute() && !self.control_endpoint.is_empty(),
            "Guard requires an absolute snapshot path and a control endpoint"
        );
        self.owner_id
            .parse()
            .context("invalid Guard cache owner ID")
    }
}

pub(crate) fn start(
    config: GuardResidencyConfig,
    owner_id: CacheOwnerId,
    endpoint: Endpoint,
    state_endpoint: EndpointId,
    ingress: Arc<RuntimeIngress>,
    cancel: CancellationToken,
) {
    let started = SystemTime::now();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(POLL_INTERVAL);
        interval.set_missed_tick_behavior(MissedTickBehavior::Skip);
        let mut candidate = None;
        let mut owner = None;
        let mut applied_sequence = 0;
        let mut last_error = None;
        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                _ = interval.tick() => {},
            }
            let result: Result<()> = async {
                let Some((mut cut, fresh_until)) = read_cut(&config.snapshot_path, started).await?
                else {
                    return Ok(());
                };
                if owner.is_none() {
                    if !observe_startup_cut(&mut candidate, &cut) {
                        return Ok(());
                    }
                    let source = StandaloneCacheOwner::start(StandaloneCacheOwnerConfig {
                        endpoint: endpoint.clone(),
                        kv_state_endpoint: state_endpoint.clone(),
                        slot: KvStateAgentSlotConfig {
                            cache_owner_id: owner_id,
                            global_dp_rank: 0,
                            router_hint_source: RouterHintAdvertisement::new(
                                Some(RouterHintSourceMetadata {
                                    source_control_endpoint: config.control_endpoint.clone(),
                                    source_incarnation: Some(cut.guard_incarnation.clone()),
                                    worker_type: WorkerType::Aggregated.to_string(),
                                    topology_domains: config.topology_domains.clone(),
                                }),
                                true,
                            ),
                        },
                        kv_block_size: config.block_size,
                    })
                    .await?;
                    let publisher = source.status().identity.publisher_id.to_string();
                    let key = ResidencyOwner::cache_owner(owner_id).compact_key();
                    tracing::info!(
                        %owner_id,
                        cache_owner_key = %format_args!("{:032x}", u128::from_be_bytes(key.digest())),
                        %publisher,
                        source_control_endpoint = %config.control_endpoint,
                        source_incarnation = %cut.guard_incarnation,
                        "Started detached Guard cache owner"
                    );
                    owner = Some((source, cut.guard_incarnation.clone(), publisher));
                    // A slow advertisement may outlive the cut. Let the next
                    // poll check the file's freshness again before admission.
                    return Ok(());
                }
                let (_, incarnation, publisher) = owner.as_ref().expect("bound Guard");
                ensure!(
                    cut.guard_incarnation == *incarnation,
                    "Guard incarnation changed; restart the configured router to rebind"
                );
                if cut.sequence > applied_sequence {
                    cut.guard_incarnation.clone_from(publisher);
                    let sequence = cut.sequence;
                    ingress
                        .apply_fresh_guard_residency_snapshot(owner_id, cut, fresh_until)
                        .await?;
                    applied_sequence = sequence;
                }
                Ok(())
            }
            .await;
            if let Err(error) = result {
                let message = error.to_string();
                if last_error.as_ref() != Some(&message) {
                    tracing::warn!(%owner_id, %error, "Rejected Guard residency cut");
                    last_error = Some(message);
                }
            } else {
                last_error = None;
            }
        }
        if let Some((source, _, _)) = owner
            && let Err(error) = source.shutdown().await
        {
            tracing::warn!(%owner_id, %error, "Failed to shut down detached Guard cache owner");
        }
    });
}

fn observe_startup_cut(
    candidate: &mut Option<(String, u64)>,
    cut: &GuardResidencySnapshot,
) -> bool {
    // Require a live writer before registering. A single leftover file may
    // look current if containers restart while preserving the shared volume.
    if let Some((incarnation, sequence)) = candidate.as_ref()
        && incarnation == &cut.guard_incarnation
    {
        return cut.sequence > *sequence;
    }
    *candidate = Some((cut.guard_incarnation.clone(), cut.sequence));
    false
}

async fn read_limited(file: File, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes).await?;
    ensure!(
        bytes.len() as u64 <= limit,
        "Guard input exceeds {limit} bytes"
    );
    Ok(bytes)
}

async fn read_cut(
    path: &Path,
    started: SystemTime,
) -> Result<Option<(GuardResidencySnapshot, Instant)>> {
    match tokio::fs::symlink_metadata(path).await {
        Ok(metadata) => ensure!(metadata.is_file(), "Guard snapshot must be a regular file"),
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    let file = File::open(path).await?;
    // Stat the opened file so atomic replacement cannot mix one cut's bytes
    // with a different cut's modification time.
    let metadata = file.metadata().await?;
    ensure!(metadata.is_file(), "Guard snapshot must be a regular file");
    let modified = metadata.modified()?;
    let observed = Instant::now();
    let Some(remaining) = MAX_CUT_AGE.checked_sub(modified.elapsed()?) else {
        return Ok(None);
    };
    let fresh_until = observed + remaining;
    if modified <= started || fresh_until <= Instant::now() {
        return Ok(None);
    }
    ensure!(
        metadata.len() <= MAX_CUT_BYTES,
        "Guard snapshot is too large"
    );
    let cut: GuardResidencySnapshot =
        serde_json::from_slice(&read_limited(file, MAX_CUT_BYTES).await?)
            .context("invalid Guard snapshot JSON")?;
    ensure!(
        cut.sequence > 0
            && !cut.guard_incarnation.is_empty()
            && cut.guard_incarnation.len() <= 128
            && cut
                .guard_incarnation
                .bytes()
                .all(|byte| { byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_' }),
        "invalid physical Guard identity or sequence"
    );
    Ok((fresh_until > Instant::now()).then_some((cut, fresh_until)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn accepts_only_fresh_complete_bounded_cuts() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("snapshot.json");
        let next = directory.path().join("next.json");
        tokio::fs::write(
            &path,
            br#"{"guard_incarnation":"old","sequence":10,"sources":[]}"#,
        )
        .await?;
        let now = SystemTime::now();
        assert!(read_cut(&path, now).await?.is_none());
        assert!(
            read_cut(&path, now - Duration::from_secs(20))
                .await?
                .is_some()
        );
        std::fs::File::options()
            .write(true)
            .open(&path)?
            .set_modified(now - Duration::from_secs(10))?;
        assert!(
            read_cut(&path, now - Duration::from_secs(20))
                .await?
                .is_none()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
        tokio::fs::write(
            &next,
            br#"{"guard_incarnation":"current","sequence":1,"sources":[]}"#,
        )
        .await?;
        tokio::fs::rename(&next, &path).await?;
        let (cut, _) = read_cut(&path, now).await?.context("fresh cut missing")?;
        assert_eq!(cut.guard_incarnation, "current");
        assert_eq!(cut.sequence, 1);
        let mut candidate = None;
        assert!(!observe_startup_cut(&mut candidate, &cut));
        assert!(!observe_startup_cut(&mut candidate, &cut));
        let mut cut = cut;
        cut.guard_incarnation = "replacement".into();
        assert!(!observe_startup_cut(&mut candidate, &cut));
        cut.sequence += 1;
        assert!(observe_startup_cut(&mut candidate, &cut));
        let oversized = File::create(&next).await?;
        oversized.set_len(MAX_CUT_BYTES + 1).await?;
        tokio::fs::rename(&next, &path).await?;
        assert!(read_cut(&path, now).await.is_err());
        Ok(())
    }
}
