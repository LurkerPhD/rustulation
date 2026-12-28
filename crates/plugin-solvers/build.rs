fn main() {
    #[cfg(feature = "backend-mumps")]
    {
        println!("cargo:rerun-if-changed=src/mumps_bridge.c");
        println!("cargo:rerun-if-env-changed=MUMPS_INCLUDE_DIR");
        println!("cargo:rerun-if-env-changed=MUMPS_LIB_DIR");
        let mut build = cc::Build::new();
        if let Some(include) = std::env::var_os("MUMPS_INCLUDE_DIR") {
            build.include(include);
        }
        if let Ok(lib) = std::env::var("MUMPS_LIB_DIR") {
            println!("cargo:rustc-link-search=native={lib}");
        }
        build.file("src/mumps_bridge.c").compile("rustulation_dmumps");
        println!("cargo:rustc-link-lib=dmumps_seq");
    }
    #[cfg(feature = "backend-superlu")]
    {
        println!("cargo:rerun-if-changed=src/superlu_bridge.c");
        println!("cargo:rerun-if-env-changed=SUPERLU_INCLUDE_DIR");
        println!("cargo:rerun-if-env-changed=SUPERLU_LIB_DIR");
        let mut build = cc::Build::new();
        if let Some(include) = std::env::var_os("SUPERLU_INCLUDE_DIR") {
            build.include(include);
        }
        if let Ok(lib) = std::env::var("SUPERLU_LIB_DIR") {
            println!("cargo:rustc-link-search=native={lib}");
        }
        build
            .file("src/superlu_bridge.c")
            .compile("rustulation_superlu");
        println!("cargo:rustc-link-lib=superlu");
    }
}
