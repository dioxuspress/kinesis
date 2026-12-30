//! Minimal verification entrypoint for `kinesis` v1.0.0 (Task 133.1).

use kinesis::execute_full_verification;
use kinesis_core::KinesisResult;

fn main() -> KinesisResult<()> {
  let summary = execute_full_verification(None)?;
  println!("{}", serde_json::to_string_pretty(&summary)?);
  Ok(())
}
