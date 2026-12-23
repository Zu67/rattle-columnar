#![cfg_attr(
    feature = "nightly-avx512",
    feature(stdarch_x86_avx512, avx512_target_feature)
)]

mod avx2;
mod avx512;
mod dataset;
mod inflate;
mod kernels;

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn vmhwm_kb() -> i64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return -1;
    };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(-1);
        }
    }
    -1
}

fn write_result(path: &Path, count: u64, extra: u64, payload: &[u8]) -> std::io::Result<()> {
    let mut f = File::create(path)?;
    f.write_all(&count.to_le_bytes())?;
    f.write_all(&extra.to_le_bytes())?;
    f.write_all(payload)?;
    Ok(())
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let workload = arg(&args, "--workload").expect("--workload");
    let dataset = arg(&args, "--dataset").expect("--dataset");
    let output = arg(&args, "--output").expect("--output");
    let warmup: i32 = arg(&args, "--warmup").and_then(|s| s.parse().ok()).unwrap_or(3);
    let trials: i32 = arg(&args, "--trials").and_then(|s| s.parse().ok()).unwrap_or(15);
    let isa_req = arg(&args, "--isa").unwrap_or_else(|| "auto".into());
    let mut inflater = arg(&args, "--inflater").unwrap_or_else(|| "auto".into());

    let isa = match kernels::parse_isa(&isa_req) {
        Ok(i) => i,
        Err(e) => {
            println!(
                "{{\"status\":\"SKIPPED\",\"reason\":\"{}\",\"isa\":\"{}\",\"timing_scope\":\"kernel_only\",\"decompressor\":\"none\"}}",
                e, isa_req
            );
            return;
        }
    };
    if inflater == "auto" {
        inflater = inflate::auto_name().to_string();
    }
    if workload == "W6_compressed" && !inflate::has(&inflater) {
        println!(
            "{{\"status\":\"SKIPPED\",\"reason\":\"decompressor {} not available\",\"isa\":\"{:?}\",\"timing_scope\":\"kernel_only\",\"decompressor\":\"{}\"}}",
            inflater, isa, inflater
        );
        return;
    }

    let ds = dataset::load(Path::new(&dataset)).expect("load dataset");
    let mut scratch = kernels::Scratch::new(&ds);
    let mut samples = Vec::with_capacity(trials as usize);
    for r in 0..(warmup + trials) {
        let t0 = Instant::now();
        kernels::run(&workload, &ds, isa, &inflater, &mut scratch).expect("kernel");
        let ns = t0.elapsed().as_nanos() as f64;
        if r >= warmup {
            samples.push(ns);
        }
    }
    write_result(
        Path::new(&output),
        scratch.count,
        scratch.extra,
        scratch.payload_bytes(),
    )
    .unwrap();
    let decomp = if workload == "W6_compressed" {
        inflater.as_str()
    } else {
        "none"
    };
    print!(
        "{{\"status\":\"ok\",\"isa\":\"{:?}\",\"inflater\":\"{}\",\"decompressor\":\"{}\",\"timing_scope\":\"kernel_only\",\"count\":{},\"extra\":{},\"vmhwm_kb\":{},\"ru_maxrss_kb\":-1,\"ns\":[",
        isa,
        inflater,
        decomp,
        scratch.count,
        scratch.extra,
        vmhwm_kb()
    );
    for (i, s) in samples.iter().enumerate() {
        if i > 0 {
            print!(",");
        }
        print!("{:.1}", s);
    }
    println!("]}}");
}
