//! Minimal PTX/CUBIN loading test.

#[cfg(feature = "cuda")]
mod tests {
    #[test]
    fn test_minimal_cubin_load() {
        let bridge = pesti_runner::kernel::cuda_bridge::get_bridge();
        eprintln!("DEBUG: Got bridge context");
        
        // Try loading from pre-compiled cubin
        let cubin_path = std::path::Path::new("/tmp/test_vecadd.cubin");
        if !cubin_path.exists() {
            eprintln!("SKIP: /tmp/test_vecadd.cubin not found, compile with ptxas first");
            return;
        }
        
        eprintln!("DEBUG: Loading CUBIN from {}", cubin_path.display());
        let result = pesti_runner::cuda_shim::CudaModule::load_from_cubin(bridge.context(), cubin_path);
        match &result {
            Ok(module) => {
                eprintln!("DEBUG: CUBIN module loaded successfully!");
                let func = module.load_function("vec_add_f16");
                match &func {
                    Ok(f) => eprintln!("DEBUG: Function 'vec_add_f16' found!"),
                    Err(e) => eprintln!("DEBUG: Function lookup failed: {:?}", e),
                }
            }
            Err(e) => eprintln!("DEBUG: CUBIN load failed: {:?}", e),
        }
        
        result.expect("CUBIN module load failed");
    }
    
    #[test]
    fn test_minimal_ptx_load() {
        let bridge = pesti_runner::kernel::cuda_bridge::get_bridge();
        eprintln!("DEBUG: Got bridge context");
        
        let ptx = include_str!("../src/kernel/ptx/vec_add_f16.ptx");
        eprintln!("DEBUG: PTX length = {}", ptx.len());
        
        let result = pesti_runner::cuda_shim::CudaModule::load_from_ptx(bridge.context(), ptx);
        match &result {
            Ok(module) => {
                eprintln!("DEBUG: PTX module loaded successfully!");
                let func = module.load_function("vec_add_f16");
                match &func {
                    Ok(f) => eprintln!("DEBUG: Function 'vec_add_f16' found!"),
                    Err(e) => eprintln!("DEBUG: Function lookup failed: {:?}", e),
                }
            }
            Err(e) => eprintln!("DEBUG: PTX load failed: {:?}", e),
        }
        
        result.expect("PTX module load failed");
    }
}

#[cfg(not(feature = "cuda"))]
mod tests {
    #[test]
    fn skip_no_cuda() {
        eprintln!("Skipping: cuda feature not enabled");
    }
}
