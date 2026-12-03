// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The environment name is process-wide, so this test has its own process.

mod support;

use chws::{Accelerator, Backend, OpenOptions};

#[test]
fn the_name_can_be_set_before_the_first_open_and_not_after() {
    cnnx::set_environment_name("cmbd").unwrap();
    cnnx::set_environment_name("cmbd").unwrap(); // the same name again is fine
    assert!(
        cnnx::set_environment_name("other")
            .unwrap_err()
            .contains("already named")
    );
    let p = support::write_model("envname");
    cnnx::Cnnx::new()
        .open(&p, Accelerator::Cpu, &OpenOptions::default())
        .unwrap();
    let e = cnnx::set_environment_name("late").unwrap_err();
    assert!(e.contains("already exists"), "{e}");
}
