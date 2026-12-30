//! Tokio bounded-queue backpressure, Semaphore concurrency control, and calibrated `Jev`
//! auto-resampling director scheduler.

use std::sync::Arc;

use kinesis_candle::CandleKinesisEngine;
use kinesis_core::{KinesisError, KinesisFixture, KinesisResult};
use serde::Serialize;
use tokio::sync::{Semaphore, mpsc, oneshot};

#[derive(Debug, Clone)]
pub struct DirectorJob {
  pub job_id: String,
  pub z_primary: Vec<f32>,
  pub z_fallback_clean: Option<Vec<f32>>,
  pub t_raw: f32,
  pub t_cond: Vec<f32>,
  pub lora_scale: f32,
}

#[derive(Debug, Clone)]
pub enum DirectorOutcome {
  Accepted { job_id: String, attempts: u32, jev_score: f32 },
  GuardrailRejected { job_id: String, attempts: u32, jev_score: f32 },
  BackpressureDropped { job_id: String },
}

struct DirectorTicket {
  job: DirectorJob,
  reply_tx: oneshot::Sender<KinesisResult<DirectorOutcome>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokioDirectorReport {
  pub clean_clip_accepted_attempts: u32,
  pub clean_clip_jev_score: f32,
  pub flicker_clip_retried_attempts: u32,
  pub flicker_clip_recovered_jev_score: f32,
  pub unrecoverable_clip_rejected: bool,
  pub backpressure_dropped_when_full: bool,
}

pub struct KinesisAsyncDirector {
  tx: mpsc::Sender<DirectorTicket>,
}

impl KinesisAsyncDirector {
  pub fn spawn(
    engine: Arc<CandleKinesisEngine>,
    queue_capacity: usize,
    max_concurrency: usize,
  ) -> Self {
    let (tx, mut rx) = mpsc::channel::<DirectorTicket>(queue_capacity.max(1));
    let sem = Arc::new(Semaphore::new(max_concurrency.max(1)));

    tokio::spawn(async move {
      while let Some(ticket) = rx.recv().await {
        let permit_res = Arc::clone(&sem).acquire_owned().await;
        let eng = Arc::clone(&engine);
        tokio::spawn(async move {
          let _permit = match permit_res {
            Ok(p) => p,
            Err(e) => {
              let _ =
                ticket.reply_tx.send(Err(KinesisError::Engine(format!("semaphore closed: {e}"))));
              return;
            }
          };
          let job = ticket.job;
          let res = tokio::task::spawn_blocking(move || -> KinesisResult<DirectorOutcome> {
            let tau = eng.config().guardrail_min_jev_score;
            let score_1 = eng.evaluate_single_clip_jev(
              &job.z_primary,
              job.t_raw,
              &job.t_cond,
              job.lora_scale,
            )?;
            if score_1 >= tau {
              return Ok(DirectorOutcome::Accepted {
                job_id: job.job_id,
                attempts: 1,
                jev_score: score_1,
              });
            }
            if let Some(fallback) = &job.z_fallback_clean {
              let score_2 =
                eng.evaluate_single_clip_jev(fallback, job.t_raw, &job.t_cond, job.lora_scale)?;
              if score_2 >= tau {
                return Ok(DirectorOutcome::Accepted {
                  job_id: job.job_id,
                  attempts: 2,
                  jev_score: score_2,
                });
              }
              return Ok(DirectorOutcome::GuardrailRejected {
                job_id: job.job_id,
                attempts: 2,
                jev_score: score_2,
              });
            }
            Ok(DirectorOutcome::GuardrailRejected {
              job_id: job.job_id,
              attempts: 1,
              jev_score: score_1,
            })
          })
          .await;

          let final_res = match res {
            Ok(inner) => inner,
            Err(join_err) => Err(KinesisError::Engine(format!("worker join error: {join_err}"))),
          };
          let _ = ticket.reply_tx.send(final_res);
        });
      }
    });

    Self { tx }
  }

  pub fn try_submit(
    &self,
    job: DirectorJob,
  ) -> Result<oneshot::Receiver<KinesisResult<DirectorOutcome>>, DirectorOutcome> {
    let (reply_tx, reply_rx) = oneshot::channel();
    let job_id = job.job_id.clone();
    match self.tx.try_send(DirectorTicket { job, reply_tx }) {
      Ok(()) => Ok(reply_rx),
      Err(_) => Err(DirectorOutcome::BackpressureDropped { job_id }),
    }
  }
}

pub async fn run_tokio_director_audit(
  engine: Arc<CandleKinesisEngine>,
  fixture: &KinesisFixture,
) -> KinesisResult<TokioDirectorReport> {
  let clip_elems = fixture.config.in_channels
    * fixture.config.latent_t
    * fixture.config.latent_h
    * fixture.config.latent_w;
  let d = fixture.config.d_model;

  let z_clean = fixture
    .test_inputs
    .z_noisy_bcthw
    .get(0..clip_elems)
    .ok_or_else(|| KinesisError::InvalidInput("missing sample 0 slice".to_string()))?
    .to_vec();
  let z_flicker = fixture
    .test_inputs
    .z_noisy_bcthw
    .get(2 * clip_elems..3 * clip_elems)
    .ok_or_else(|| KinesisError::InvalidInput("missing sample 2 slice".to_string()))?
    .to_vec();

  let tc_clean = fixture
    .test_inputs
    .t_cond
    .get(0..d)
    .ok_or_else(|| KinesisError::InvalidInput("missing tc 0".to_string()))?
    .to_vec();
  let tc_flicker = fixture
    .test_inputs
    .t_cond
    .get(2 * d..3 * d)
    .ok_or_else(|| KinesisError::InvalidInput("missing tc 2".to_string()))?
    .to_vec();
  let tr_0 = fixture
    .test_inputs
    .t_raw
    .first()
    .copied()
    .ok_or_else(|| KinesisError::InvalidInput("missing tr 0".to_string()))?;
  let tr_2 = fixture
    .test_inputs
    .t_raw
    .get(2)
    .copied()
    .ok_or_else(|| KinesisError::InvalidInput("missing tr 2".to_string()))?;

  let director = KinesisAsyncDirector::spawn(Arc::clone(&engine), 4, 2);

  let rx_ok = director
    .try_submit(DirectorJob {
      job_id: "shot-clean-01".to_string(),
      z_primary: z_clean.clone(),
      z_fallback_clean: None,
      t_raw: tr_0,
      t_cond: tc_clean.clone(),
      lora_scale: 1.0,
    })
    .map_err(|e| KinesisError::InvariantViolation(format!("unexpected drop: {e:?}")))?;

  let rx_retry = director
    .try_submit(DirectorJob {
      job_id: "shot-flicker-recover-02".to_string(),
      z_primary: z_flicker.clone(),
      z_fallback_clean: Some(z_clean.clone()),
      t_raw: tr_2,
      t_cond: tc_clean,
      lora_scale: 1.0,
    })
    .map_err(|e| KinesisError::InvariantViolation(format!("unexpected drop: {e:?}")))?;

  let rx_reject = director
    .try_submit(DirectorJob {
      job_id: "shot-flicker-reject-03".to_string(),
      z_primary: z_flicker,
      z_fallback_clean: None,
      t_raw: tr_2,
      t_cond: tc_flicker,
      lora_scale: 1.0,
    })
    .map_err(|e| KinesisError::InvariantViolation(format!("unexpected drop: {e:?}")))?;

  let out_ok = rx_ok.await.map_err(|e| KinesisError::Engine(format!("oneshot recv: {e}")))??;
  let out_retry =
    rx_retry.await.map_err(|e| KinesisError::Engine(format!("oneshot recv: {e}")))??;
  let out_reject =
    rx_reject.await.map_err(|e| KinesisError::Engine(format!("oneshot recv: {e}")))??;

  let (clean_attempts, clean_score) = match out_ok {
    DirectorOutcome::Accepted { job_id, attempts, jev_score } if job_id == "shot-clean-01" => {
      (attempts, jev_score)
    }
    other => {
      return Err(KinesisError::InvariantViolation(format!(
        "expected Accepted for clean clip, got {other:?}"
      )));
    }
  };
  let (retry_attempts, rec_score) = match out_retry {
    DirectorOutcome::Accepted { job_id, attempts, jev_score }
      if job_id == "shot-flicker-recover-02" =>
    {
      (attempts, jev_score)
    }
    other => {
      return Err(KinesisError::InvariantViolation(format!(
        "expected Accepted after retry, got {other:?}"
      )));
    }
  };
  let rejected_ok = match out_reject {
    DirectorOutcome::GuardrailRejected { job_id, attempts, jev_score } => {
      job_id == "shot-flicker-reject-03"
        && attempts == 1
        && jev_score < fixture.config.guardrail_min_jev_score
    }
    _ => false,
  };

  // Bounded-channel backpressure check: capacity-1 unconsumed channel drops the 2nd submission.
  let (bp_tx, _bp_rx) = mpsc::channel::<DirectorTicket>(1);
  let bp_dir = KinesisAsyncDirector { tx: bp_tx };
  let dummy_job = |id: &str| DirectorJob {
    job_id: id.to_string(),
    z_primary: z_clean.clone(),
    z_fallback_clean: None,
    t_raw: tr_0,
    t_cond: vec![0.0; d],
    lora_scale: 1.0,
  };
  let _ = bp_dir.try_submit(dummy_job("fill-1"));
  let bp_second = bp_dir.try_submit(dummy_job("overflow-2"));
  let bp_dropped = matches!(
    bp_second,
    Err(DirectorOutcome::BackpressureDropped { ref job_id }) if job_id == "overflow-2"
  );

  Ok(TokioDirectorReport {
    clean_clip_accepted_attempts: clean_attempts,
    clean_clip_jev_score: (clean_score * 10_000.0).round() / 10_000.0,
    flicker_clip_retried_attempts: retry_attempts,
    flicker_clip_recovered_jev_score: (rec_score * 10_000.0).round() / 10_000.0,
    unrecoverable_clip_rejected: rejected_ok,
    backpressure_dropped_when_full: bp_dropped,
  })
}
