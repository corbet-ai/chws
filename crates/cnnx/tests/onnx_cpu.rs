// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The ONNX back end against a model written by the test itself: no download,
//! no model file in the repository.

mod support;

use chws::conformance::{Tolerance, run_suite, verifier};
use chws::{
    Accelerator, Backend, DType, DeviceRequest, OpenOptions, Platform, Session, named_refs, select,
};
use cnnx::Cnnx;
use support::*;

fn open_cpu(tag: &str) -> Box<dyn Session> {
    let p = write_model(tag);
    Cnnx::new()
        .open(&p, Accelerator::Cpu, &OpenOptions::default())
        .unwrap()
}

#[test]
fn the_cpu_computes_what_the_graph_says() {
    let s = open_cpu("cpu");
    let ids = vec![vec![1i64, 2, 3], vec![4, 5, 6]];
    let out = s
        .run(&named_refs(&input(&ids, 1.0)), &["embedding"])
        .unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].0, "embedding");
    assert_eq!(out[0].1.shape, vec![2, WIDTH]);
    assert_eq!(out[0].1.as_f32().unwrap(), reference(&ids, 1.0).as_slice());
    // All outputs when none is named, in the model's order, with an integer one.
    let all = s.run(&named_refs(&input(&ids, 2.0)), &[]).unwrap();
    let names: Vec<_> = all.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["embedding", "ids_echo"]);
    assert_eq!(all[1].1.as_i64().unwrap(), &[1, 2, 3, 4, 5, 6]);
    assert_eq!(all[0].1.as_f32().unwrap(), reference(&ids, 2.0).as_slice());
}

#[test]
fn the_session_describes_its_inputs_and_outputs() {
    let s = open_cpu("info");
    let ins = s.inputs();
    let names: Vec<_> = ins.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(names, ["input_ids", "scale"]);
    assert_eq!(ins[0].dtype, Some(DType::I64));
    assert_eq!(
        ins[0].shape,
        vec![None, None],
        "both dimensions are dynamic"
    );
    assert_eq!(ins[1].shape, vec![Some(1)]);
    let outs = s.outputs();
    assert_eq!(outs[0].name, "embedding");
    assert_eq!(outs[0].dtype, Some(DType::F32));
    assert_eq!(outs[0].shape, vec![None, Some(WIDTH)]);
}

#[test]
fn bad_calls_are_errors_that_name_the_problem() {
    let s = open_cpu("bad");
    let ids = vec![vec![1i64, 2]];
    let good = input(&ids, 1.0);

    let e = s
        .run(&[("tokens", &good[0].1), ("scale", &good[1].1)], &[])
        .unwrap_err();
    assert!(e.contains("no input \"tokens\""), "{e}");

    let e = s.run(&[("input_ids", &good[0].1)], &[]).unwrap_err();
    assert!(e.contains("\"scale\" is missing"), "{e}");

    let e = s.run(&named_refs(&good), &["nope"]).unwrap_err();
    assert!(e.contains("no output \"nope\""), "{e}");

    // The wrong element type reaches the runtime, which refuses it.
    let wrong = chws::Tensor::f32(vec![1, 2], vec![1.0, 2.0]).unwrap();
    let e = s
        .run(&[("input_ids", &wrong), ("scale", &good[1].1)], &[])
        .unwrap_err();
    assert!(!e.is_empty());

    // An id outside the table is the runtime's error, not a crash here.
    let oob = input(&[vec![99i64]], 1.0);
    assert!(s.run(&named_refs(&oob), &[]).is_err());
}

#[test]
fn a_file_that_is_not_a_model_is_an_open_error() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("garbage");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("not-a-model.onnx");
    std::fs::write(&p, b"this is not protobuf").unwrap();
    let e = Cnnx::new()
        .open(&p, Accelerator::Cpu, &OpenOptions::default())
        .err()
        .unwrap();
    assert!(e.contains("not-a-model.onnx"), "{e}");
    let e = Cnnx::new()
        .open(
            &dir.join("missing.onnx"),
            Accelerator::Cpu,
            &OpenOptions::default(),
        )
        .err()
        .unwrap();
    assert!(e.contains("missing.onnx"), "{e}");
}

#[test]
fn an_accelerator_that_is_not_built_says_which_feature() {
    let b = Cnnx::new();
    let a = Accelerator::Cpu;
    assert!(b.available(a).is_ok());
    #[cfg(not(feature = "cuda"))]
    assert!(
        b.available(Accelerator::Cuda)
            .unwrap_err()
            .contains("`cuda` feature")
    );
    assert!(
        b.available(Accelerator::Metal)
            .unwrap_err()
            .contains("not an ONNX Runtime provider")
    );
    let p = write_model("nofeature");
    #[cfg(not(feature = "cuda"))]
    assert!(
        b.open(&p, Accelerator::Cuda, &OpenOptions::default())
            .err()
            .unwrap()
            .contains("cuda")
    );
    assert!(!b.accelerators().contains(&Accelerator::Metal));
}

#[test]
fn select_takes_the_cpu_and_the_canary_checks_real_numbers() {
    let p = write_model("select");
    let cs = cases();
    let v = verifier(&cs, Tolerance::SAME_WEIGHTS);
    let (session, sel) = select(
        DeviceRequest::Auto,
        Platform::current(),
        &Cnnx::new(),
        &p,
        &OpenOptions::default(),
        &v,
    )
    .map_err(|s| s.why())
    .unwrap();
    println!("{}", sel.why());
    // With the default build only the CPU is compiled in.
    #[cfg(not(any(
        feature = "webgpu",
        feature = "cuda",
        feature = "openvino",
        feature = "migraphx"
    )))]
    {
        assert_eq!(sel.chosen, Some(Accelerator::Cpu));
        assert!(sel.why().contains(
            "cuda: not available in this build: cnnx was built without the `cuda` feature"
        ));
    }
    assert!(sel.chosen.is_some());
    assert!(
        session
            .run(&named_refs(&input(&[vec![1, 2]], 1.0)), &[])
            .is_ok()
    );
}

#[test]
fn a_wrong_canary_refuses_the_only_device_there_is() {
    let p = write_model("badcanary");
    let mut cs = cases();
    // Wrong expectation: the canary must refuse, and a strict request fails.
    cs[0].expected[0].1 = chws::Tensor::f32(vec![2, WIDTH], vec![1.0; 2 * WIDTH]).unwrap();
    let v = verifier(&cs, Tolerance::SAME_WEIGHTS);
    let sel = select(
        DeviceRequest::Only(Accelerator::Cpu),
        Platform::current(),
        &Cnnx::new(),
        &p,
        &OpenOptions::default(),
        &v,
    )
    .err()
    .unwrap();
    assert_eq!(sel.chosen, None);
    assert!(
        sel.why().contains("cpu: refused, wrong output"),
        "{}",
        sel.why()
    );
}

#[test]
fn the_conformance_suite_passes_on_every_device_this_build_has() {
    let p = write_model("suite");
    let report = run_suite(
        &Cnnx::new(),
        Platform::current(),
        &p,
        &OpenOptions::default(),
        &cases(),
        Tolerance::SAME_WEIGHTS,
    );
    println!("{report}");
    report.assert_ok();
    assert!(report.to_string().contains("opens on the cpu"));
}

#[test]
fn several_sessions_run_from_several_threads() {
    let s = open_cpu("threads");
    std::thread::scope(|sc| {
        for t in 0..4i64 {
            let s = s.as_ref();
            sc.spawn(move || {
                for i in 0..20i64 {
                    let ids = vec![vec![(t + i) % 16, (t * 3 + i) % 16]];
                    let out = s
                        .run(&named_refs(&input(&ids, 1.0)), &["embedding"])
                        .unwrap();
                    assert_eq!(out[0].1.as_f32().unwrap(), reference(&ids, 1.0).as_slice());
                }
            });
        }
    });
}

#[test]
fn run_owned_gives_the_same_answer_as_run_and_checks_names_the_same_way() {
    let s = open_cpu("owned");
    let ids = vec![vec![3i64, 4, 5]];
    let a = s.run(&named_refs(&input(&ids, 1.5)), &[]).unwrap();
    let b = s.run_owned(input(&ids, 1.5), &[]).unwrap();
    assert_eq!(a, b);
    let mut bad = input(&ids, 1.0);
    bad[0].0 = "tokens".into();
    assert!(
        s.run_owned(bad, &[])
            .unwrap_err()
            .contains("no input \"tokens\"")
    );
    assert!(s.run_owned(vec![], &[]).unwrap_err().contains("missing"));
}

#[test]
fn a_model_set_is_selected_as_one_unit_with_the_verifier_told_the_device() {
    use chws::{AutoPolicy, SelectOptions, select_set};
    let p = write_model("set");
    let q = write_identity("set");
    let files = [("embedder", p.as_path()), ("identity", q.as_path())];
    let seen = std::cell::RefCell::new(vec![]);
    let (set, sel) = select_set(
        DeviceRequest::Auto,
        Platform::current(),
        &Cnnx::new(),
        &files,
        &OpenOptions::default(),
        &SelectOptions {
            auto: AutoPolicy::CpuOnly,
        },
        &|set, a| {
            seen.borrow_mut().push(a);
            // The chain: embedder output goes through the identity model.
            let e = set.run(
                "embedder",
                &named_refs(&input(&[vec![1, 2, 3]], 1.0)),
                &["embedding"],
            )?;
            let flat = chws::Tensor::f32(
                vec![e[0].1.shape.iter().product()],
                e[0].1.as_f32().unwrap().to_vec(),
            )
            .unwrap();
            let y = set.run("identity", &[("x", &flat)], &[])?;
            if y[0].1.as_f32() == e[0].1.as_f32() {
                Ok(format!("chain ok on {a}"))
            } else {
                Err("chain differs".into())
            }
        },
    )
    .map_err(|s| s.why())
    .unwrap();
    assert_eq!(*seen.borrow(), vec![Accelerator::Cpu]);
    assert_eq!(sel.chosen, Some(Accelerator::Cpu));
    assert!(
        sel.why().contains("request auto (policy: cpu only)"),
        "{}",
        sel.why()
    );
    assert_eq!(set.names(), ["embedder", "identity"]);

    // A part that is not a model refuses the set and names the part.
    let junk = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("garbage/not-a-model.onnx");
    std::fs::create_dir_all(junk.parent().unwrap()).unwrap();
    std::fs::write(&junk, b"nope").unwrap();
    let files = [("embedder", p.as_path()), ("broken", junk.as_path())];
    let e = select_set(
        DeviceRequest::Only(Accelerator::Cpu),
        Platform::current(),
        &Cnnx::new(),
        &files,
        &OpenOptions::default(),
        &SelectOptions::default(),
        &|_, _| Ok("unreached".into()),
    )
    .err()
    .unwrap();
    assert!(e.why().contains("failed to open: broken:"), "{}", e.why());
}
