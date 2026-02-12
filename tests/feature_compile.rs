//! Integration test for vector experimental feature compile wiring.

use std::process::Command;

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn vector_crate_builds_with_experimental_feature() -> TestResult {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| String::from("cargo"));
    let output = Command::new(cargo)
        .arg("check")
        .arg("-p")
        .arg("semantic-code-vector")
        .arg("--features")
        .arg("experimental")
        .arg("--quiet")
        .output()?;

    if output.status.success() {
        return Ok(());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let error = format!(
        "cargo check -p semantic-code-vector --features experimental failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    Err(error.into())
}
