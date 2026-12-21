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
use dynamo_kv_state_agent::{KvStateAgentSlotConfig, StandaloneCacheOwner};
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::{CancellationToken, component::Endpoint};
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
struct GuardResidencyConfig {
    endpoint: String,
    model_name: String,
    block_size: u32,
    /// A canonical Dynamo CacheOwnerId in the producer's indexer domain.
    owner_id: String,
    control_endpoint: String,
    snapshot_path: PathBuf,
    #[serde(default)]
    topology_domains: HashMap<String, String>,
}

pub(super) async fn start_if_configured(
    endpoint: &Endpoint,
    model_name: Option<&str>,
    worker_type: WorkerType,
    block_size: u32,
    ingress: Option<&Arc<RuntimeIngress>>,
    cancel: CancellationToken,
) -> Result<()> {
    let Some(path) = std::env::var_os(CONFIG_ENV).map(PathBuf::from) else {
        return Ok(());
    };
    ensure!(
        path.is_absolute(),
        "{CONFIG_ENV} must name an absolute path"
    );
    let file = File::open(&path).await.context("opening Guard config")?;
    let config: GuardResidencyConfig =
        serde_json::from_slice(&read_limited(file, 16 * 1024).await?)
            .context("invalid Guard config")?;
    if config.endpoint != endpoint.id().to_string()
        || Some(config.model_name.as_str()) != model_name
    {
        return Ok(());
    }
    ensure!(
        worker_type == WorkerType::Aggregated
            && config.block_size == block_size
            && !config.model_name.is_empty(),
        "Guard configuration requires the matching aggregated endpoint, model and block size"
    );
    ensure!(
        config.snapshot_path.is_absolute() && !config.control_endpoint.is_empty(),
        "Guard requires an absolute snapshot path and a control endpoint"
    );
    let owner_id = config
        .owner_id
        .parse()
        .context("invalid Guard cache owner ID")?;
    let ingress = ingress
        .and_then(|runtime| runtime.guard_residency_ingress())
        .context("Guard snapshots require local V2 KV event ingress")?;
    let state_endpoint = ingress.endpoint().clone();
    let endpoint = endpoint.clone();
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
                let Some((cut, fresh_until)) = read_cut(&config.snapshot_path, started).await?
                else {
                    return Ok(());
                };
                let Some((_, incarnation, publisher)) = &owner else {
                    if !observe_startup_cut(&mut candidate, &cut) {
                        return Ok(());
                    }
                    let source = StandaloneCacheOwner::start(
                        endpoint.clone(),
                        state_endpoint.clone(),
                        KvStateAgentSlotConfig {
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
                        config.block_size,
                    )
                    .await?;
                    let publisher = source.status().identity.publisher_id;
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
                };
                ensure!(
                    cut.guard_incarnation == *incarnation,
                    "Guard incarnation changed; restart the configured router to rebind"
                );
                if cut.sequence > applied_sequence {
                    let sequence = cut.sequence;
                    ingress
                        .submit(owner_id, *publisher, cut, Some(fresh_until))
                        .await?;
                    applied_sequence = sequence;
                }
                Ok(())
            }
            .await;
            let message = result.err().map(|error| error.to_string());
            if message != last_error
                && let Some(error) = &message
            {
                tracing::warn!(%owner_id, %error, "Rejected Guard residency cut");
            }
            last_error = message;
        }
        if let Some((source, _, _)) = owner
            && let Err(error) = source.shutdown().await
        {
            tracing::warn!(%owner_id, %error, "Failed to shut down detached Guard cache owner");
        }
    });
    Ok(())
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
        let now = SystemTime::now() - Duration::from_millis(100);
        tokio::fs::write(
            &path,
            br#"{"guard_incarnation":"current","sequence":1,"sources":[]}"#,
        )
        .await?;
        let (mut cut, _) = read_cut(&path, now).await?.context("fresh cut missing")?;
        assert!(read_cut(&path, SystemTime::now()).await?.is_none());
        let mut candidate = None;
        assert!(!observe_startup_cut(&mut candidate, &cut));
        assert!(!observe_startup_cut(&mut candidate, &cut));
        cut.guard_incarnation = "replacement".into();
        assert!(!observe_startup_cut(&mut candidate, &cut));
        cut.sequence += 1;
        assert!(observe_startup_cut(&mut candidate, &cut));
        let file = std::fs::File::options().write(true).open(&path)?;
        file.set_modified(now - MAX_CUT_AGE)?;
        assert!(read_cut(&path, now - MAX_CUT_AGE).await?.is_none());
        file.set_len(MAX_CUT_BYTES + 1)?;
        file.set_modified(SystemTime::now())?;
        assert!(read_cut(&path, now).await.is_err());
        Ok(())
    }
}
