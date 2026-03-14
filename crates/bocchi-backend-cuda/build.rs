fn main() {
    // Declare the custom cfg so rustc doesn't warn about it
    println!("cargo::rustc-check-cfg=cfg(has_cudnn_frontend)");

    // cuDNN frontend SDPA (flash attention) C++ wrapper
    //
    // Only build if the cudnn_frontend headers are available.
    // The compiled static library is linked automatically by the `cc` crate.
    // At runtime, libcudnn.so must be on LD_LIBRARY_PATH (already required by cudarc).
    let frontend_include =
        "/home/chino/miniforge3/lib/python3.13/site-packages/include";
    let cudnn_include =
        "/home/chino/miniforge3/lib/python3.13/site-packages/nvidia/cudnn/include";
    let cuda_include = "/home/chino/cuda-12.8/include";

    let frontend_header = format!("{frontend_include}/cudnn_frontend.h");
    if !std::path::Path::new(&frontend_header).exists() {
        // Headers not available; skip building the C++ wrapper.
        // The Rust code will use `#[cfg(has_cudnn_frontend)]` to gate the module.
        return;
    }

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("csrc/sdpa_wrapper.cpp")
        .include(frontend_include)
        .include(cudnn_include)
        .include(cuda_include)
        // cudnn_frontend is header-only and triggers some warnings
        .flag("-Wno-deprecated-declarations")
        .flag("-Wno-unused-parameter")
        .flag("-Wno-unused-function")
        .flag("-Wno-sign-compare")
        // nlohmann json can trigger this
        .flag("-Wno-class-memaccess")
        .compile("sdpa_wrapper");

    // Tell Cargo to re-run if the C++ source changes
    println!("cargo:rerun-if-changed=csrc/sdpa_wrapper.cpp");
    println!("cargo:rerun-if-changed=csrc/sdpa_wrapper.h");

    // Link against CUDA and cuDNN libraries required by cudnn_frontend.
    // The frontend header-only library calls:
    //   - cuDNN backend API (cudnnBackendCreate, cudnnBackendExecute, etc.)
    //   - CUDA driver API (cuLaunchKernel, cuModuleLoadData, etc.)
    //   - CUDA runtime API (cudaGetLastError, etc.)
    //   - NVRTC (nvrtcCreateProgram, etc.) for the experimental OSS engine
    let cuda_lib = "/home/chino/cuda-12.8/lib64";
    let cuda_stub = "/home/chino/cuda-12.8/lib64/stubs";
    let cudnn_lib =
        "/home/chino/miniforge3/lib/python3.13/site-packages/nvidia/cudnn/lib";
    println!("cargo:rustc-link-search=native={cuda_lib}");
    println!("cargo:rustc-link-search=native={cuda_stub}");
    println!("cargo:rustc-link-search=native={cudnn_lib}");
    println!("cargo:rustc-link-lib=dylib=cudnn");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=nvrtc");

    // Set cfg flag so Rust code can conditionally compile the module
    println!("cargo:rustc-cfg=has_cudnn_frontend");
}
