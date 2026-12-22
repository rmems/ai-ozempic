#![cfg(feature = "cli")]

use std::process::Command;

#[test]
fn cli_uses_renamed_binary() {
    let help = Command::new(env!("CARGO_BIN_EXE_ai-ozempic"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("Usage: ai-ozempic"));
}

#[test]
fn manifest_precedence_matches_output_protection() {
    // Only the child process sees these paths. No weights or output files are needed.
    for (new, expected) in [
        ("Cargo.toml/primary.json", "Cargo.toml/primary.json"),
        ("", "Cargo.toml/legacy.json"),
    ] {
        for (output, error, diagnostic_path) in [
            (expected, "collides with classification manifest", expected),
            (
                "Cargo.toml/legacy.json",
                "collides with classification manifest",
                "Cargo.toml/legacy.json",
            ),
            ("Cargo.toml/unused.goz1", "manifest I/O error", expected),
        ] {
            let result = Command::new(env!("CARGO_BIN_EXE_ai-ozempic"))
                .env("AI_OZEMPIC_MANIFEST", new)
                .env("GROK_OZEMPIC_MANIFEST", "Cargo.toml/legacy.json")
                .args(["quantize-goz1", "--input-dir", "src", "--output", output])
                .output()
                .unwrap();
            let message = String::from_utf8_lossy(&result.stderr);
            assert!(!result.status.success());
            assert!(
                message.contains(error) && message.contains(diagnostic_path),
                "{message}"
            );
        }
    }
}
