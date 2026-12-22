//! C interface to the CPU Tetraleaf FMM for Bempp's quadrature-point evaluator.
//! MPI must already be initialised by the caller. Each session uses MPI_COMM_SELF.
use mpi::{ffi, topology::SimpleCommunicator};
use std::{
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr, slice,
    sync::{Mutex, OnceLock},
};
use tetraleaf_exec::{
    fmm::{Fmm, FmmBuilder, OutputMany, SourceType, Sources},
    helmholtz::{
        Charges, Degrees, Dipoles, HelmholtzFmm, HelmholtzFmmBuilder, HelmholtzSources, Output,
        Wavenumber,
    },
};

static MPI_LOCK: Mutex<()> = Mutex::new(());
static COMM: OnceLock<usize> = OnceLock::new();

// The predefined self communicator lives for the process's MPI lifetime. All
// calls using it are serialized, and the caller owns MPI initialization/finalization.
fn communicator() -> Result<&'static SimpleCommunicator, String> {
    let (mut initialized, mut finalized, mut threading, mut main) = (0, 0, 0, 0);
    unsafe {
        ffi::MPI_Initialized(&mut initialized);
        ffi::MPI_Finalized(&mut finalized);
        if initialized == 0 || finalized != 0 {
            return Err("Tetraleaf requires an active MPI runtime".into());
        }
        ffi::MPI_Query_thread(&mut threading);
        ffi::MPI_Is_thread_main(&mut main);
        if threading < ffi::RSMPI_THREAD_SERIALIZED && main == 0 {
            return Err("This MPI thread level requires FMM calls on the MPI main thread".into());
        }
    }
    let addr =
        *COMM.get_or_init(|| Box::into_raw(Box::new(SimpleCommunicator::self_comm())) as usize);
    Ok(unsafe { &*(addr as *const SimpleCommunicator) })
}

enum Evaluator {
    Laplace32(Fmm<'static, f32>, Option<OutputMany<f32>>),
    Laplace64(Fmm<'static, f64>, Option<OutputMany<f64>>),
    Helmholtz32(HelmholtzFmm<'static, f32>, Option<Output<f32>>),
    Helmholtz64(HelmholtzFmm<'static, f64>, Option<Output<f64>>),
}

struct Session {
    evaluator: Evaluator,
    ns: usize,
    nt: usize,
    vectors: usize,
    gradients: bool,
    conjugate: bool,
    dipoles: bool,
}

fn guarded<T>(fallback: T, f: impl FnOnce() -> Result<T, String>) -> T {
    let _lock = MPI_LOCK.lock().unwrap_or_else(|err| err.into_inner());
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            eprintln!("Tetraleaf: {error}");
            fallback
        }
        Err(_) => {
            eprintln!("Tetraleaf: native evaluation panicked");
            fallback
        }
    }
}

/// Build a single-rank session. Coordinates are interleaved f64 xyz triples.
/// Mode 0 is Laplace, 1 Helmholtz, 2 modified Helmholtz.
/// Negative real parts of Helmholtz wavenumbers are evaluated by conjugation.
/// # Safety
/// The source and target pointers must span ns and nt triples respectively.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bempp_tetraleaf_create(
    mode: i32,
    k: f64,
    damping: f64,
    tolerance: f64,
    degree: usize,
    leaf: usize,
    threads: usize,
    precision: i32,
    gradients: bool,
    dipoles: bool,
    vectors: usize,
    source: *const [f64; 3],
    ns: usize,
    target: *const [f64; 3],
    nt: usize,
) -> *mut c_void {
    guarded(ptr::null_mut(), || {
        let comm = communicator()?;
        if source.is_null()
            || target.is_null()
            || ns == 0
            || nt == 0
            || vectors == 0
            || threads == 0
            || !k.is_finite()
            || !damping.is_finite()
            || (dipoles && vectors != 1)
        {
            return Err("invalid FMM dimensions or settings".into());
        }
        let source = unsafe { slice::from_raw_parts(source, ns) };
        let target = unsafe { slice::from_raw_parts(target, nt) };
        let source_type = if dipoles {
            SourceType::Dipoles
        } else {
            SourceType::Charges
        };
        let evaluator = match (mode, precision) {
            (0, 32) => {
                let mut builder = FmmBuilder::<f32>::new(degree)
                    .threads(threads)
                    .vectors(vectors)
                    .gradients(gradients)
                    .sources(source_type);
                if leaf != 0 {
                    builder = builder.max_points_per_leaf(leaf);
                }
                Evaluator::Laplace32(
                    builder
                        .build(source, target, comm)
                        .map_err(|e| e.to_string())?,
                    None,
                )
            }
            (0, 64) => {
                let mut builder = FmmBuilder::<f64>::new(degree)
                    .threads(threads)
                    .vectors(vectors)
                    .gradients(gradients)
                    .sources(source_type);
                if leaf != 0 {
                    builder = builder.max_points_per_leaf(leaf);
                }
                Evaluator::Laplace64(
                    builder
                        .build(source, target, comm)
                        .map_err(|e| e.to_string())?,
                    None,
                )
            }
            (1 | 2, 32 | 64) => {
                let wave = if mode == 1 {
                    Wavenumber::new(k.abs(), damping)
                } else {
                    Wavenumber::new(0., k)
                }
                .map_err(|e| e.to_string())?;
                let mut builder = HelmholtzFmmBuilder::new(wave, Degrees::Tolerance(tolerance))
                    .threads(threads)
                    .vectors(vectors)
                    .gradients(gradients)
                    .sources(source_type);
                if leaf != 0 {
                    builder = builder.max_points_per_leaf(leaf);
                }
                if precision == 32 {
                    Evaluator::Helmholtz32(
                        builder
                            .build::<f32, _>(source, target, comm)
                            .map_err(|e| e.to_string())?,
                        None,
                    )
                } else {
                    Evaluator::Helmholtz64(
                        builder
                            .build::<f64, _>(source, target, comm)
                            .map_err(|e| e.to_string())?,
                        None,
                    )
                }
            }
            _ => return Err("unknown kernel or precision".into()),
        };
        Ok(Box::into_raw(Box::new(Session {
            evaluator,
            ns,
            nt,
            vectors,
            gradients,
            conjugate: mode == 1 && k < 0.0,
            dipoles,
        })) as *mut c_void)
    })
}

// Scalar values are contiguous within each RHS. Gradients are interleaved per
// target in Bempp's (potential, dx, dy, dz) order.
macro_rules! laplace {
    ($fmm:expr, $cached:expr, $t:ty, $input:expr, $output:expr, $ns:expr, $nt:expr, $vectors:expr, $stride:expr) => {{
        let charges = unsafe { slice::from_raw_parts($input.cast::<$t>(), $ns * $vectors) };
        let output =
            unsafe { slice::from_raw_parts_mut($output.cast::<$t>(), $nt * $vectors * $stride) };
        let charges: Vec<_> = charges.chunks_exact($ns).collect();
        if let Some(cached) = $cached.as_mut() {
            $fmm.evaluate_many_into(&charges, cached)
                .map_err(|e| e.to_string())?;
        } else {
            *$cached = Some($fmm.evaluate_many(&charges).map_err(|e| e.to_string())?);
        }
        let data = $cached.as_ref().unwrap();
        for (v, dst) in output.chunks_exact_mut($nt * $stride).enumerate() {
            if $stride == 1 {
                dst.copy_from_slice(data.potential_of(v));
            } else {
                let grad = data.gradient_of(v).unwrap();
                for (i, entry) in dst.chunks_exact_mut(4).enumerate() {
                    entry[0] = data.potential_of(v)[i];
                    entry[1..].copy_from_slice(&grad[i]);
                }
            }
        }
    }};
}

macro_rules! helmholtz {
    ($fmm:expr, $cached:expr, $t:ty, $input:expr, $output:expr, $ns:expr, $nt:expr, $vectors:expr, $stride:expr, $conjugate:expr) => {{
        let charges = unsafe { slice::from_raw_parts($input.cast::<[$t; 2]>(), $ns * $vectors) };
        let output = unsafe {
            slice::from_raw_parts_mut($output.cast::<[$t; 2]>(), $nt * $vectors * $stride)
        };
        let sign: $t = if $conjugate { -1. } else { 1. };
        let re: Vec<_> = charges.iter().map(|q| q[0]).collect();
        let im: Vec<_> = charges.iter().map(|q| sign * q[1]).collect();
        let charges: Vec<_> = re
            .chunks_exact($ns)
            .zip(im.chunks_exact($ns))
            .map(|(re, im)| Charges::Complex { re, im })
            .collect();
        if let Some(cached) = $cached.as_mut() {
            $fmm.evaluate_into(&charges, cached)
                .map_err(|e| e.to_string())?;
        } else {
            *$cached = Some($fmm.evaluate(&charges).map_err(|e| e.to_string())?);
        }
        let data = $cached.as_ref().unwrap();
        for (v, dst) in output.chunks_exact_mut($nt * $stride).enumerate() {
            let pot = data.potential_of(v);
            let grad = data.gradient_of(v);
            for (i, entry) in dst.chunks_exact_mut($stride).enumerate() {
                entry[0] = [pot.re[i], sign * pot.im.unwrap()[i]];
                if $stride == 4 {
                    let grad = grad.as_ref().unwrap();
                    for d in 0..3 {
                        entry[d + 1] = [grad.re[i][d], sign * grad.im.unwrap()[i][d]];
                    }
                }
            }
        }
    }};
}

/// Evaluate the configured number of RHS, using the selected output stride.
/// # Safety
/// The handle must be live, buffers aligned, correctly sized and non-overlapping.
/// Counts are in real or complex scalar units, according to the kernel.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bempp_tetraleaf_apply(
    handle: *mut c_void,
    charges: *const c_void,
    ncharges: usize,
    values_only: bool,
    output: *mut c_void,
    noutput: usize,
) -> bool {
    guarded(false, || {
        communicator()?;
        let session = unsafe { handle.cast::<Session>().as_mut() }.ok_or("null session")?;
        let Session {
            evaluator,
            ns,
            nt,
            vectors,
            gradients,
            conjugate,
            dipoles,
        } = session;
        let (ns, nt, vectors) = (*ns, *nt, *vectors);
        let stride = if values_only { 1 } else { 4 };
        if *dipoles
            || charges.is_null()
            || output.is_null()
            || ns.checked_mul(vectors) != Some(ncharges)
            || nt.checked_mul(vectors).and_then(|n| n.checked_mul(stride)) != Some(noutput)
            || (!values_only && !*gradients)
        {
            return Err("invalid FMM application buffers".into());
        }
        match evaluator {
            Evaluator::Laplace32(fmm, cached) => {
                laplace!(fmm, cached, f32, charges, output, ns, nt, vectors, stride)
            }
            Evaluator::Laplace64(fmm, cached) => {
                laplace!(fmm, cached, f64, charges, output, ns, nt, vectors, stride)
            }
            Evaluator::Helmholtz32(fmm, cached) => helmholtz!(
                fmm, cached, f32, charges, output, ns, nt, vectors, stride, *conjugate
            ),
            Evaluator::Helmholtz64(fmm, cached) => helmholtz!(
                fmm, cached, f64, charges, output, ns, nt, vectors, stride, *conjugate
            ),
        }
        Ok(true)
    })
}

macro_rules! laplace_dipoles {
    ($fmm:expr, $t:ty, $input:expr, $output:expr, $ns:expr, $nt:expr) => {{
        let moments = unsafe { slice::from_raw_parts($input.cast::<[$t; 3]>(), $ns) };
        let output = unsafe { slice::from_raw_parts_mut($output.cast::<$t>(), $nt) };
        let data = $fmm
            .evaluate_sources(&Sources::dipoles(moments))
            .map_err(|e| e.to_string())?;
        output.copy_from_slice(&data.potential);
    }};
}

macro_rules! helmholtz_dipoles {
    ($fmm:expr, $cached:expr, $t:ty, $input:expr, $output:expr, $ns:expr, $nt:expr, $conjugate:expr) => {{
        let moments = unsafe { slice::from_raw_parts($input.cast::<[[$t; 2]; 3]>(), $ns) };
        let output = unsafe { slice::from_raw_parts_mut($output.cast::<[$t; 2]>(), $nt) };
        let sign: $t = if $conjugate { -1. } else { 1. };
        let re: Vec<_> = moments.iter().map(|m| m.map(|d| d[0])).collect();
        let im: Vec<_> = moments.iter().map(|m| m.map(|d| sign * d[1])).collect();
        let sources = HelmholtzSources::dipoles(Dipoles::Complex { re: &re, im: &im });
        if let Some(cached) = $cached.as_mut() {
            $fmm.evaluate_sources_into(&sources, cached)
                .map_err(|e| e.to_string())?;
        } else {
            *$cached = Some($fmm.evaluate_sources(&sources).map_err(|e| e.to_string())?);
        }
        let pot = $cached.as_ref().unwrap().potential_of(0);
        for (i, dst) in output.iter_mut().enumerate() {
            *dst = [pot.re[i], sign * pot.im.unwrap()[i]];
        }
    }};
}

/// Evaluate a single vector of dipole moments (xyz per source) into potentials.
/// # Safety
/// The handle and input/output buffers must be live and non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bempp_tetraleaf_dipoles(
    handle: *mut c_void,
    moments: *const c_void,
    nmoments: usize,
    output: *mut c_void,
    noutput: usize,
) -> bool {
    guarded(false, || {
        communicator()?;
        let Session {
            evaluator,
            ns,
            nt,
            conjugate,
            dipoles,
            ..
        } = unsafe { handle.cast::<Session>().as_mut() }.ok_or("null session")?;
        if !*dipoles
            || moments.is_null()
            || output.is_null()
            || ns.checked_mul(3) != Some(nmoments)
            || *nt != noutput
        {
            return Err("invalid dipole application buffers".into());
        }
        match evaluator {
            Evaluator::Laplace32(fmm, _) => laplace_dipoles!(fmm, f32, moments, output, *ns, *nt),
            Evaluator::Laplace64(fmm, _) => laplace_dipoles!(fmm, f64, moments, output, *ns, *nt),
            Evaluator::Helmholtz32(fmm, cached) => {
                helmholtz_dipoles!(fmm, cached, f32, moments, output, *ns, *nt, *conjugate)
            }
            Evaluator::Helmholtz64(fmm, cached) => {
                helmholtz_dipoles!(fmm, cached, f64, moments, output, *ns, *nt, *conjugate)
            }
        }
        Ok(true)
    })
}

/// # Safety
/// The session must be live, exclusive and freed exactly once before MPI finalization.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bempp_tetraleaf_destroy(handle: *mut c_void) {
    guarded((), || {
        communicator()?;
        if !handle.is_null() {
            unsafe {
                drop(Box::from_raw(handle.cast::<Session>()));
            }
        }
        Ok(())
    })
}
