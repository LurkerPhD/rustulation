//! Zero-dependency Vulkan Compute GPU linear solver backend (`solver.vulkan_pcg`).
//!
//! Runtime-loads `libvulkan.so.1` via [`crate::dynlib::DynLib`] (Apache-2.0 clean, zero build-time
//! Vulkan SDK or shader-compiler dependency) and emits native IEEE-754 `f64` and `f32` SPIR-V 1.0
//! compute kernels directly in pure Rust:
//! - `csr_spmv_{f32,f64}`: GPU-resident CSR sparse matrix-vector product (`y = A * x`)
//! - `dot_stride_{f32,f64}`: Wavefront-coalesced strided inner product (`partial[gid] = sum a[i]*b[i]`)
//! - `pcg_xrz_{f32,f64}`: Fused Jacobi update `x += alpha*p; r -= alpha*Ap; z = inv_d*r`
//! - `pcg_xr_{f32,f64}`: Fused `x += alpha*p; r -= alpha*Ap` (for polynomial preconditioning)
//! - `pcg_p_{f32,f64}`: `p = z + beta*p`
//! - `cheby_init_{f32,f64}` & `cheby_step_{f32,f64}`: On-GPU SPD Chebyshev polynomial preconditioner
//!
//! Supports both native FP64 GPU PCG and Mixed-Precision Iterative Refinement (VRAM-resident FP32
//! GPU inner PCG + FP64 residual defect correction to `< 1e-12` FP64 accuracy). All matrix arrays
//! and Krylov vectors reside in `DEVICE_LOCAL` GPU VRAM, reading back only `<= 16 KiB` of partial
//! dot-product scalars per iteration.

use std::collections::BTreeSet;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, Mutex};

use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::plugin::{
    CommSideEffect, ExpectedDefiniteness, PluginDescriptor, PluginLifecycle, PrecondRequirement,
    SolverCapability, Symmetry, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::profiler::ProfileScope;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::algebra::{IterativeLinearSolver, IterativeSolveStats, LinearOperator, Preconditioner};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use serde::{Deserialize, Serialize};

use crate::dynlib::DynLib;

/// Canonical plugin ID for the Vulkan Compute FP64 GPU Preconditioned Conjugate Gradient solver.
pub const SOLVER_VULKAN_PCG_ID: &str = "solver.vulkan_pcg";

const REDUCTION_WORKGROUPS: u32 = 32;
const LOCAL_SIZE_X: u32 = 64;
const REDUCTION_LANES: usize = (REDUCTION_WORKGROUPS * LOCAL_SIZE_X) as usize; // 2048

/// Hardware metadata reported by [`probe_vulkan_gpus`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanDeviceInfo {
    pub index: usize,
    pub name: String,
    /// `2` = Discrete GPU, `1` = Integrated GPU, `4` = CPU/Software, `3` = Virtual.
    pub device_type: u32,
    pub shader_float64: bool,
    pub device_local_vram_bytes: u64,
    pub compute_queue_family: u32,
}

/// On-GPU preconditioner applied inside [`VulkanPcgSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuPrecondKind {
    /// Diagonal Jacobi preconditioner (`z = D^{-1} r`).
    Jacobi,
    /// SPD-preserving Chebyshev matrix polynomial preconditioner of degree `degree`
    /// evaluated entirely on-GPU (`degree == 0` reduces to Jacobi; `degree >= 1` executes
    /// `degree` GPU SpMV Chebyshev smoothing steps per PCG iteration inside one command buffer).
    Polynomial { degree: usize },
}

impl Default for GpuPrecondKind {
    fn default() -> Self {
        Self::Jacobi
    }
}

/// Floating-point precision mode for [`VulkanPcgSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuPrecisionMode {
    /// Native IEEE-754 FP64 GPU PCG throughout (`shaderFloat64` required).
    Fp64,
    /// Mixed-precision iterative refinement: FP32 VRAM-resident GPU inner PCG paired with
    /// FP64 residual defect correction (`r = b - A x`) until FP64 tolerance is satisfied.
    MixedFp32Fp64,
}

impl Default for GpuPrecisionMode {
    fn default() -> Self {
        Self::Fp64
    }
}

/// Configuration for [`VulkanPcgSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VulkanPcgConfig {
    /// On-GPU preconditioner (`Jacobi` or `Polynomial { degree }`).
    pub precond: GpuPrecondKind,
    /// Floating-point precision mode (`Fp64` or `MixedFp32Fp64`).
    pub precision: GpuPrecisionMode,
    /// Inner FP32 relative residual target for `MixedFp32Fp64` (default `1e-5`).
    pub mixed_inner_tol: f64,
    /// Maximum FP64 defect-correction outer iterations for `MixedFp32Fp64` (default `12`).
    pub max_refinement_iters: usize,
    /// Lower-to-upper eigenvalue ratio `a / b` used by the Chebyshev polynomial preconditioner
    /// (default `0.05`, valid in `(0, 1)`).
    pub poly_eig_ratio: f64,
}

impl Default for VulkanPcgConfig {
    fn default() -> Self {
        Self {
            precond: GpuPrecondKind::Jacobi,
            precision: GpuPrecisionMode::Fp64,
            mixed_inner_tol: 1e-5,
            max_refinement_iters: 12,
            poly_eig_ratio: 0.05,
        }
    }
}

impl VulkanPcgConfig {
    /// Validates configuration parameters.
    pub fn validate(&self) -> KernelResult<()> {
        if !self.mixed_inner_tol.is_finite()
            || self.mixed_inner_tol <= 0.0
            || self.mixed_inner_tol >= 1.0
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "VulkanPcgConfig mixed_inner_tol must be in (0, 1), got {}",
                    self.mixed_inner_tol
                ),
            ));
        }
        if self.max_refinement_iters == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "VulkanPcgConfig max_refinement_iters must be >= 1",
            ));
        }
        if !self.poly_eig_ratio.is_finite()
            || self.poly_eig_ratio <= 0.0
            || self.poly_eig_ratio >= 1.0
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "VulkanPcgConfig poly_eig_ratio must be in (0, 1), got {}",
                    self.poly_eig_ratio
                ),
            ));
        }
        if let GpuPrecondKind::Polynomial { degree } = self.precond {
            if degree > 32 {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("VulkanPcgConfig Polynomial degree must be <= 32, got {degree}"),
                ));
            }
        }
        Ok(())
    }
}

/// Complete telemetry & convergence summary returned by [`VulkanPcgSolver::solve_csc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VulkanGpuSolveReport {
    pub device: VulkanDeviceInfo,
    pub dim: usize,
    pub nnz: usize,
    pub stats: IterativeSolveStats,
    pub backward_error: f64,
    pub upload_ms: f64,
    pub solve_ms: f64,
    pub precond: GpuPrecondKind,
    pub precision: GpuPrecisionMode,
    pub refinement_iters: usize,
}

/// Static `PluginDescriptor` for `solver.vulkan_pcg`.
pub fn vulkan_pcg_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_VULKAN_PCG_ID,
        "linear_solver",
        env!("CARGO_PKG_VERSION"),
        "Vulkan Compute native FP64 GPU Jacobi-PCG solver (runtime dlopen libvulkan.so.1; VRAM-resident CSR SpMV)",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.provides = vec![
        "linear_solver".to_string(),
        SOLVER_VULKAN_PCG_ID.to_string(),
        "gpu_solver".to_string(),
    ];
    desc.deterministic = false;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::from(["system_solution".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc.solver_capability = Some(SolverCapability {
        supported_symmetries: vec![Symmetry::Symmetric],
        supported_definiteness: vec![ExpectedDefiniteness::PositiveDefinite],
        supports_partial_pivoting: false,
        supports_block_2x2_pivoting: false,
        required_precond: PrecondRequirement::SymmetricPositiveDefinite,
        supported_storages: vec![
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ],
        supported_devices: vec![DeviceKind::Cpu, DeviceKind::Wgpu(0)],
        is_iterative: true,
    });
    desc
}

// ============================================================================
// Minimal Vulkan 1.0–1.3 C-ABI Structs & Function Pointers (Zero Crate Deps)
// ============================================================================

type VkResult = i32;
type VkBool32 = u32;
type VkFlags = u32;
type VkDeviceSize = u64;
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandPool = u64;
type VkCommandBuffer = *mut c_void;
type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkShaderModule = u64;
type VkDescriptorSetLayout = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkFence = u64;

const VK_SUCCESS: VkResult = 0;
const VK_WHOLE_SIZE: VkDeviceSize = u64::MAX;

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;

const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;

const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryType {
    property_flags: VkFlags,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const VkBool32,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: VkDeviceSize,
    memory_type_index: u32,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: VkFlags,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: VkFlags,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkFlags,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkBufferCopy {
    src_offset: VkDeviceSize,
    dst_offset: VkDeviceSize,
    size: VkDeviceSize,
}

#[repr(C)]
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: VkFlags,
    dst_access_mask: VkFlags,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const VkFlags,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
}

struct VkApi {
    _lib: Arc<DynLib>,
    create_instance: unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult,
    destroy_instance: unsafe extern "C" fn(VkInstance, *const c_void),
    enumerate_physical_devices: unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult,
    get_physical_device_properties: unsafe extern "C" fn(VkPhysicalDevice, *mut u8),
    get_physical_device_features: unsafe extern "C" fn(VkPhysicalDevice, *mut VkBool32),
    get_physical_device_memory_properties: unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
    get_physical_device_queue_family_properties: unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
    create_device: unsafe extern "C" fn(VkPhysicalDevice, *const VkDeviceCreateInfo, *const c_void, *mut VkDevice) -> VkResult,
    destroy_device: unsafe extern "C" fn(VkDevice, *const c_void),
    get_device_queue: unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue),
    create_buffer: unsafe extern "C" fn(VkDevice, *const VkBufferCreateInfo, *const c_void, *mut VkBuffer) -> VkResult,
    destroy_buffer: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
    get_buffer_memory_requirements: unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
    allocate_memory: unsafe extern "C" fn(VkDevice, *const VkMemoryAllocateInfo, *const c_void, *mut VkDeviceMemory) -> VkResult,
    free_memory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
    bind_buffer_memory: unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult,
    map_memory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, *mut *mut c_void) -> VkResult,
    unmap_memory: unsafe extern "C" fn(VkDevice, VkDeviceMemory),
    create_shader_module: unsafe extern "C" fn(VkDevice, *const VkShaderModuleCreateInfo, *const c_void, *mut VkShaderModule) -> VkResult,
    destroy_shader_module: unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void),
    create_descriptor_set_layout: unsafe extern "C" fn(VkDevice, *const VkDescriptorSetLayoutCreateInfo, *const c_void, *mut VkDescriptorSetLayout) -> VkResult,
    destroy_descriptor_set_layout: unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
    create_pipeline_layout: unsafe extern "C" fn(VkDevice, *const VkPipelineLayoutCreateInfo, *const c_void, *mut VkPipelineLayout) -> VkResult,
    destroy_pipeline_layout: unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void),
    create_compute_pipelines: unsafe extern "C" fn(VkDevice, u64, u32, *const VkComputePipelineCreateInfo, *const c_void, *mut VkPipeline) -> VkResult,
    destroy_pipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void),
    create_descriptor_pool: unsafe extern "C" fn(VkDevice, *const VkDescriptorPoolCreateInfo, *const c_void, *mut VkDescriptorPool) -> VkResult,
    destroy_descriptor_pool: unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void),
    allocate_descriptor_sets: unsafe extern "C" fn(VkDevice, *const VkDescriptorSetAllocateInfo, *mut VkDescriptorSet) -> VkResult,
    update_descriptor_sets: unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
    create_command_pool: unsafe extern "C" fn(VkDevice, *const VkCommandPoolCreateInfo, *const c_void, *mut VkCommandPool) -> VkResult,
    destroy_command_pool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void),
    allocate_command_buffers: unsafe extern "C" fn(VkDevice, *const VkCommandBufferAllocateInfo, *mut VkCommandBuffer) -> VkResult,
    reset_command_buffer: unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult,
    begin_command_buffer: unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult,
    end_command_buffer: unsafe extern "C" fn(VkCommandBuffer) -> VkResult,
    cmd_bind_pipeline: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline),
    cmd_bind_descriptor_sets: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipelineLayout, u32, u32, *const VkDescriptorSet, u32, *const u32),
    cmd_push_constants: unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void),
    cmd_dispatch: unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32),
    cmd_copy_buffer: unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy),
    cmd_pipeline_barrier: unsafe extern "C" fn(VkCommandBuffer, VkFlags, VkFlags, VkFlags, u32, *const VkMemoryBarrier, u32, *const c_void, u32, *const c_void),
    queue_submit: unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult,
    create_fence: unsafe extern "C" fn(VkDevice, *const VkFenceCreateInfo, *const c_void, *mut VkFence) -> VkResult,
    destroy_fence: unsafe extern "C" fn(VkDevice, VkFence, *const c_void),
    wait_for_fences: unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult,
    reset_fences: unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult,
}

macro_rules! load_vk_sym {
    ($lib:expr, $name:literal) => {{
        let raw = $lib.symbol_raw($name)?;
        unsafe { std::mem::transmute(raw) }
    }};
}

impl VkApi {
    fn load() -> KernelResult<Self> {
        let lib = DynLib::open_candidates(
            "VULKAN_LIB_PATH",
            &["libvulkan.so.1", "libvulkan.so", "libvulkan.1.dylib"],
            &[],
            false,
        )?;
        Ok(Self {
            create_instance: load_vk_sym!(lib, "vkCreateInstance"),
            destroy_instance: load_vk_sym!(lib, "vkDestroyInstance"),
            enumerate_physical_devices: load_vk_sym!(lib, "vkEnumeratePhysicalDevices"),
            get_physical_device_properties: load_vk_sym!(lib, "vkGetPhysicalDeviceProperties"),
            get_physical_device_features: load_vk_sym!(lib, "vkGetPhysicalDeviceFeatures"),
            get_physical_device_memory_properties: load_vk_sym!(lib, "vkGetPhysicalDeviceMemoryProperties"),
            get_physical_device_queue_family_properties: load_vk_sym!(lib, "vkGetPhysicalDeviceQueueFamilyProperties"),
            create_device: load_vk_sym!(lib, "vkCreateDevice"),
            destroy_device: load_vk_sym!(lib, "vkDestroyDevice"),
            get_device_queue: load_vk_sym!(lib, "vkGetDeviceQueue"),
            create_buffer: load_vk_sym!(lib, "vkCreateBuffer"),
            destroy_buffer: load_vk_sym!(lib, "vkDestroyBuffer"),
            get_buffer_memory_requirements: load_vk_sym!(lib, "vkGetBufferMemoryRequirements"),
            allocate_memory: load_vk_sym!(lib, "vkAllocateMemory"),
            free_memory: load_vk_sym!(lib, "vkFreeMemory"),
            bind_buffer_memory: load_vk_sym!(lib, "vkBindBufferMemory"),
            map_memory: load_vk_sym!(lib, "vkMapMemory"),
            unmap_memory: load_vk_sym!(lib, "vkUnmapMemory"),
            create_shader_module: load_vk_sym!(lib, "vkCreateShaderModule"),
            destroy_shader_module: load_vk_sym!(lib, "vkDestroyShaderModule"),
            create_descriptor_set_layout: load_vk_sym!(lib, "vkCreateDescriptorSetLayout"),
            destroy_descriptor_set_layout: load_vk_sym!(lib, "vkDestroyDescriptorSetLayout"),
            create_pipeline_layout: load_vk_sym!(lib, "vkCreatePipelineLayout"),
            destroy_pipeline_layout: load_vk_sym!(lib, "vkDestroyPipelineLayout"),
            create_compute_pipelines: load_vk_sym!(lib, "vkCreateComputePipelines"),
            destroy_pipeline: load_vk_sym!(lib, "vkDestroyPipeline"),
            create_descriptor_pool: load_vk_sym!(lib, "vkCreateDescriptorPool"),
            destroy_descriptor_pool: load_vk_sym!(lib, "vkDestroyDescriptorPool"),
            allocate_descriptor_sets: load_vk_sym!(lib, "vkAllocateDescriptorSets"),
            update_descriptor_sets: load_vk_sym!(lib, "vkUpdateDescriptorSets"),
            create_command_pool: load_vk_sym!(lib, "vkCreateCommandPool"),
            destroy_command_pool: load_vk_sym!(lib, "vkDestroyCommandPool"),
            allocate_command_buffers: load_vk_sym!(lib, "vkAllocateCommandBuffers"),
            reset_command_buffer: load_vk_sym!(lib, "vkResetCommandBuffer"),
            begin_command_buffer: load_vk_sym!(lib, "vkBeginCommandBuffer"),
            end_command_buffer: load_vk_sym!(lib, "vkEndCommandBuffer"),
            cmd_bind_pipeline: load_vk_sym!(lib, "vkCmdBindPipeline"),
            cmd_bind_descriptor_sets: load_vk_sym!(lib, "vkCmdBindDescriptorSets"),
            cmd_push_constants: load_vk_sym!(lib, "vkCmdPushConstants"),
            cmd_dispatch: load_vk_sym!(lib, "vkCmdDispatch"),
            cmd_copy_buffer: load_vk_sym!(lib, "vkCmdCopyBuffer"),
            cmd_pipeline_barrier: load_vk_sym!(lib, "vkCmdPipelineBarrier"),
            queue_submit: load_vk_sym!(lib, "vkQueueSubmit"),
            create_fence: load_vk_sym!(lib, "vkCreateFence"),
            destroy_fence: load_vk_sym!(lib, "vkDestroyFence"),
            wait_for_fences: load_vk_sym!(lib, "vkWaitForFences"),
            reset_fences: load_vk_sym!(lib, "vkResetFences"),
            _lib: lib,
        })
    }
}

fn vk_err(op: &str, rc: VkResult) -> DiagnosticError {
    DiagnosticError::new(
        ErrorDomain::PLUGIN,
        ErrorCode::NUMERICAL_FAILURE,
        format!("Vulkan '{op}' failed with VkResult = {rc}"),
    )
}

fn vk_check(op: &str, rc: VkResult) -> KernelResult<()> {
    if rc == VK_SUCCESS {
        Ok(())
    } else {
        Err(vk_err(op, rc))
    }
}

// ============================================================================
// Minimal Pure-Rust SPIR-V 1.0 Compute Shader Assembler (Native IEEE-754 f64)
// ============================================================================

struct SpvBuilder {
    next_id: u32,
    caps: Vec<u32>,
    entry_points: Vec<u32>,
    exec_modes: Vec<u32>,
    decorations: Vec<u32>,
    types_and_globals: Vec<u32>,
    funcs: Vec<u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            entry_points: Vec::new(),
            exec_modes: Vec::new(),
            decorations: Vec::new(),
            types_and_globals: Vec::new(),
            funcs: Vec::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn push_inst(buf: &mut Vec<u32>, op: u16, words: &[u32]) {
        let count = (1 + words.len()) as u32;
        buf.push((count << 16) | (op as u32));
        buf.extend_from_slice(words);
    }

    fn push_str(words: &mut Vec<u32>, s: &str) {
        let bytes = s.as_bytes();
        let mut i = 0;
        while i <= bytes.len() {
            let mut w = 0u32;
            for b in 0..4 {
                let ch = if i + b < bytes.len() { bytes[i + b] } else { 0 };
                w |= (ch as u32) << (8 * b);
            }
            words.push(w);
            if i + 4 > bytes.len() {
                break;
            }
            i += 4;
        }
    }

    fn finish(self) -> Vec<u32> {
        let mut out = vec![0x0723_0203, 0x0001_0000, 0, self.next_id, 0];
        out.extend_from_slice(&self.caps);
        // OpMemoryModel Logical(0) GLSL450(1)
        Self::push_inst(&mut out, 14, &[0, 1]);
        out.extend_from_slice(&self.entry_points);
        out.extend_from_slice(&self.exec_modes);
        out.extend_from_slice(&self.decorations);
        out.extend_from_slice(&self.types_and_globals);
        out.extend_from_slice(&self.funcs);
        out
    }

    fn add_base_compute(&mut self, main_id: u32, gl_gid_var: u32, local_x: u32, needs_f64: bool) {
        // OpCapability Shader(1), and Float64(10) when emitting FP64 kernels
        Self::push_inst(&mut self.caps, 17, &[1]);
        if needs_f64 {
            Self::push_inst(&mut self.caps, 17, &[10]);
        }

        // OpEntryPoint GLCompute(5) %main "main" %gl_gid
        let mut ep = vec![5, main_id];
        Self::push_str(&mut ep, "main");
        ep.push(gl_gid_var);
        Self::push_inst(&mut self.entry_points, 15, &ep);

        // OpExecutionMode %main LocalSize(17) local_x 1 1
        Self::push_inst(&mut self.exec_modes, 16, &[main_id, 17, local_x, 1, 1]);
    }

    fn declare_storage_array(&mut self, elem_ty: u32, stride: u32, binding: u32) -> (u32, u32) {
        let arr_ty = self.id();
        Self::push_inst(&mut self.types_and_globals, 29, &[arr_ty, elem_ty]); // OpTypeRuntimeArray
        Self::push_inst(&mut self.decorations, 71, &[arr_ty, 6, stride]); // ArrayStride

        let struct_ty = self.id();
        Self::push_inst(&mut self.types_and_globals, 30, &[struct_ty, arr_ty]); // OpTypeStruct
        Self::push_inst(&mut self.decorations, 71, &[struct_ty, 3]); // BufferBlock
        Self::push_inst(&mut self.decorations, 72, &[struct_ty, 0, 35, 0]); // MemberOffset 0

        let ptr_struct = self.id();
        Self::push_inst(&mut self.types_and_globals, 32, &[ptr_struct, 2, struct_ty]); // Uniform(2)

        let var = self.id();
        Self::push_inst(&mut self.types_and_globals, 59, &[ptr_struct, var, 2]); // OpVariable Uniform
        Self::push_inst(&mut self.decorations, 71, &[var, 34, 0]); // DescriptorSet 0
        Self::push_inst(&mut self.decorations, 71, &[var, 33, binding]); // Binding
        (var, elem_ty)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatWidth {
    F32,
    F64,
}

impl FloatWidth {
    #[inline]
    fn bits(self) -> u32 {
        match self {
            Self::F32 => 32,
            Self::F64 => 64,
        }
    }

    #[inline]
    fn bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    #[inline]
    fn needs_f64(self) -> bool {
        matches!(self, Self::F64)
    }

    fn push_zero_const(self, b: &mut SpvBuilder, ty_f: u32) -> u32 {
        let id = b.id();
        match self {
            Self::F32 => SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_f, id, 0]),
            Self::F64 => SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_f, id, 0, 0]),
        }
        id
    }
}

/// Emits SPIR-V 1.0 CSR SpMV shader (`f32` or `f64`):
/// `binding 0: row_ptr (u32[])`, `1: col_idx (u32[])`, `2: vals (f[])`,
/// `3: x (f[])`, `4: y (f[])`, `push_constant { n: u32 }`.
fn build_spv_csr_spmv(w: FloatWidth) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let ty_void = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 19, &[ty_void]);
    let ty_fn = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 33, &[ty_fn, ty_void]);
    let ty_bool = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 20, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 21, &[ty_u32, 32, 0]);
    let ty_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 22, &[ty_f, w.bits()]);
    let ty_v3u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 23, &[ty_v3u32, ty_u32, 3]);

    let ty_ptr_in_v3 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_v3, 1, ty_v3u32]); // Input(1)
    let ty_ptr_in_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_u32, 1, ty_u32]);
    let ty_ptr_unif_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_unif_u32, 2, ty_u32]); // Uniform(2)
    let ty_ptr_unif_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_unif_f, 2, ty_f]);

    let gl_gid = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_in_v3, gl_gid, 1]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[gl_gid, 11, 28]); // BuiltIn GlobalInvocationId

    let c_u32_0 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_0, 0]);
    let c_u32_1 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_1, 1]);
    let c_f_0 = w.push_zero_const(&mut b, ty_f);

    // Push constant { n: u32 }
    let ty_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 30, &[ty_pc, ty_u32]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_pc, 2]); // Block
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 0, 35, 0]);
    let ty_ptr_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc, 9, ty_pc]); // PushConstant(9)
    let ty_ptr_pc_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_u32, 9, ty_u32]);
    let pc_var = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_pc, pc_var, 9]);

    let (v_row_ptr, _) = b.declare_storage_array(ty_u32, 4, 0);
    let (v_col_idx, _) = b.declare_storage_array(ty_u32, 4, 1);
    let (v_vals, _) = b.declare_storage_array(ty_f, w.bytes(), 2);
    let (v_x, _) = b.declare_storage_array(ty_f, w.bytes(), 3);
    let (v_y, _) = b.declare_storage_array(ty_f, w.bytes(), 4);

    let main_id = b.id();
    b.add_base_compute(main_id, gl_gid, LOCAL_SIZE_X, w.needs_f64());

    let l_entry = b.id();
    let l_body_start = b.id();
    let l_loop_hdr = b.id();
    let l_loop_body = b.id();
    let l_loop_cont = b.id();
    let l_loop_merge = b.id();
    let l_ret = b.id();

    SpvBuilder::push_inst(&mut b.funcs, 54, &[ty_void, main_id, 0, ty_fn]); // OpFunction
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_entry]); // OpLabel

    // row = gl_GlobalInvocationID.x
    let p_row = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_in_u32, p_row, gl_gid, c_u32_0]);
    let row = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, row, p_row]);

    // n = pc.n
    let p_n = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_u32, p_n, pc_var, c_u32_0]);
    let n_val = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, n_val, p_n]);

    // if (row < n) goto l_body_start else l_ret
    let cond_in = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 176, &[ty_bool, cond_in, row, n_val]); // OpULessThan
    SpvBuilder::push_inst(&mut b.funcs, 247, &[l_ret, 0]); // OpSelectionMerge
    SpvBuilder::push_inst(&mut b.funcs, 250, &[cond_in, l_body_start, l_ret]);

    // l_body_start
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_body_start]);
    let p_start = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_u32, p_start, v_row_ptr, c_u32_0, row]);
    let k_start = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, k_start, p_start]);
    let row_p1 = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 128, &[ty_u32, row_p1, row, c_u32_1]); // OpIAdd
    let p_end = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_u32, p_end, v_row_ptr, c_u32_0, row_p1]);
    let k_end = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, k_end, p_end]);
    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_loop_hdr]);

    // l_loop_hdr: phi k, phi sum
    let k_phi = b.id();
    let sum_phi = b.id();
    let k_next = b.id();
    let sum_next = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_loop_hdr]);
    SpvBuilder::push_inst(&mut b.funcs, 245, &[ty_u32, k_phi, k_start, l_body_start, k_next, l_loop_cont]);
    SpvBuilder::push_inst(&mut b.funcs, 245, &[ty_f, sum_phi, c_f_0, l_body_start, sum_next, l_loop_cont]);
    let cond_loop = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 176, &[ty_bool, cond_loop, k_phi, k_end]);
    SpvBuilder::push_inst(&mut b.funcs, 246, &[l_loop_merge, l_loop_cont, 0]); // OpLoopMerge
    SpvBuilder::push_inst(&mut b.funcs, 250, &[cond_loop, l_loop_body, l_loop_merge]);

    // l_loop_body: sum_next = sum_phi + vals[k] * x[col_idx[k]]
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_loop_body]);
    let p_col = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_u32, p_col, v_col_idx, c_u32_0, k_phi]);
    let col = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, col, p_col]);
    let p_v = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, p_v, v_vals, c_u32_0, k_phi]);
    let a_val = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, a_val, p_v]);
    let p_x = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, p_x, v_x, c_u32_0, col]);
    let x_val = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, x_val, p_x]);
    let prod = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, prod, a_val, x_val]); // OpFMul
    SpvBuilder::push_inst(&mut b.funcs, 129, &[ty_f, sum_next, sum_phi, prod]); // OpFAdd
    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_loop_cont]);

    // l_loop_cont
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_loop_cont]);
    SpvBuilder::push_inst(&mut b.funcs, 128, &[ty_u32, k_next, k_phi, c_u32_1]);
    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_loop_hdr]);

    // l_loop_merge: y[row] = sum_phi
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_loop_merge]);
    let p_y = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, p_y, v_y, c_u32_0, row]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[p_y, sum_phi]); // OpStore
    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_ret]);

    // l_ret
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 253, &[]); // OpReturn
    SpvBuilder::push_inst(&mut b.funcs, 56, &[]); // OpFunctionEnd
    b.finish()
}

/// Emits SPIR-V 1.0 wavefront-coalesced strided inner product (`f32` or `f64`):
/// `binding 0: a (f[])`, `1: b (f[])`, `2: out (f[REDUCTION_LANES])`,
/// `push_constant { n: u32, stride: u32 }`.
fn build_spv_dot_stride(w: FloatWidth) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let ty_void = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 19, &[ty_void]);
    let ty_fn = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 33, &[ty_fn, ty_void]);
    let ty_bool = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 20, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 21, &[ty_u32, 32, 0]);
    let ty_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 22, &[ty_f, w.bits()]);
    let ty_v3u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 23, &[ty_v3u32, ty_u32, 3]);

    let ty_ptr_in_v3 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_v3, 1, ty_v3u32]);
    let ty_ptr_in_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_u32, 1, ty_u32]);
    let ty_ptr_unif_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_unif_f, 2, ty_f]);

    let gl_gid = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_in_v3, gl_gid, 1]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[gl_gid, 11, 28]);

    let c_u32_0 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_0, 0]);
    let c_u32_1 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_1, 1]);
    let c_f_0 = w.push_zero_const(&mut b, ty_f);

    // Push constant { n: u32, stride: u32 }
    let ty_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 30, &[ty_pc, ty_u32, ty_u32]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_pc, 2]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 1, 35, 4]);
    let ty_ptr_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc, 9, ty_pc]);
    let ty_ptr_pc_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_u32, 9, ty_u32]);
    let pc_var = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_pc, pc_var, 9]);

    let (v_a, _) = b.declare_storage_array(ty_f, w.bytes(), 0);
    let (v_b, _) = b.declare_storage_array(ty_f, w.bytes(), 1);
    let (v_out, _) = b.declare_storage_array(ty_f, w.bytes(), 2);

    let main_id = b.id();
    b.add_base_compute(main_id, gl_gid, LOCAL_SIZE_X, w.needs_f64());

    let l_entry = b.id();
    let l_loop_hdr = b.id();
    let l_loop_body = b.id();
    let l_loop_cont = b.id();
    let l_loop_merge = b.id();

    SpvBuilder::push_inst(&mut b.funcs, 54, &[ty_void, main_id, 0, ty_fn]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_entry]);

    let p_gid = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_in_u32, p_gid, gl_gid, c_u32_0]);
    let gid = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, gid, p_gid]);

    let p_n = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_u32, p_n, pc_var, c_u32_0]);
    let n_val = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, n_val, p_n]);

    let p_st = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_u32, p_st, pc_var, c_u32_1]);
    let stride = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, stride, p_st]);
    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_loop_hdr]);

    let i_phi = b.id();
    let sum_phi = b.id();
    let i_next = b.id();
    let sum_next = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_loop_hdr]);
    SpvBuilder::push_inst(&mut b.funcs, 245, &[ty_u32, i_phi, gid, l_entry, i_next, l_loop_cont]);
    SpvBuilder::push_inst(&mut b.funcs, 245, &[ty_f, sum_phi, c_f_0, l_entry, sum_next, l_loop_cont]);
    let cond = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 176, &[ty_bool, cond, i_phi, n_val]);
    SpvBuilder::push_inst(&mut b.funcs, 246, &[l_loop_merge, l_loop_cont, 0]);
    SpvBuilder::push_inst(&mut b.funcs, 250, &[cond, l_loop_body, l_loop_merge]);

    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_loop_body]);
    let pa = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pa, v_a, c_u32_0, i_phi]);
    let va = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, va, pa]);
    let pb = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pb, v_b, c_u32_0, i_phi]);
    let vb = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vb, pb]);
    let prod = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, prod, va, vb]);
    SpvBuilder::push_inst(&mut b.funcs, 129, &[ty_f, sum_next, sum_phi, prod]);
    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_loop_cont]);

    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_loop_cont]);
    SpvBuilder::push_inst(&mut b.funcs, 128, &[ty_u32, i_next, i_phi, stride]);
    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_loop_hdr]);

    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_loop_merge]);
    let pout = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pout, v_out, c_u32_0, gid]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[pout, sum_phi]);
    SpvBuilder::push_inst(&mut b.funcs, 253, &[]);
    SpvBuilder::push_inst(&mut b.funcs, 56, &[]);
    b.finish()
}

/// Emits SPIR-V 1.0 fused Jacobi PCG update (`f32` or `f64`):
/// `x[i] += alpha * p[i]; r[i] -= alpha * ap[i]; z[i] = inv_d[i] * r[i];`
/// Bindings: `0: x, 1: r, 2: z, 3: p, 4: ap, 5: inv_d`.
/// PushConstant `{ alpha: f @ offset 0, n: u32 @ offset w.bytes() }`.
fn build_spv_pcg_xrz(w: FloatWidth) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let ty_void = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 19, &[ty_void]);
    let ty_fn = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 33, &[ty_fn, ty_void]);
    let ty_bool = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 20, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 21, &[ty_u32, 32, 0]);
    let ty_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 22, &[ty_f, w.bits()]);
    let ty_v3u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 23, &[ty_v3u32, ty_u32, 3]);

    let ty_ptr_in_v3 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_v3, 1, ty_v3u32]);
    let ty_ptr_in_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_u32, 1, ty_u32]);
    let ty_ptr_unif_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_unif_f, 2, ty_f]);

    let gl_gid = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_in_v3, gl_gid, 1]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[gl_gid, 11, 28]);

    let c_u32_0 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_0, 0]);
    let c_u32_1 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_1, 1]);

    // PushConstant { alpha: f @ 0, n: u32 @ w.bytes() }
    let ty_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 30, &[ty_pc, ty_f, ty_u32]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_pc, 2]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 1, 35, w.bytes()]);
    let ty_ptr_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc, 9, ty_pc]);
    let ty_ptr_pc_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_f, 9, ty_f]);
    let ty_ptr_pc_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_u32, 9, ty_u32]);
    let pc_var = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_pc, pc_var, 9]);

    let (v_x, _) = b.declare_storage_array(ty_f, w.bytes(), 0);
    let (v_r, _) = b.declare_storage_array(ty_f, w.bytes(), 1);
    let (v_z, _) = b.declare_storage_array(ty_f, w.bytes(), 2);
    let (v_p, _) = b.declare_storage_array(ty_f, w.bytes(), 3);
    let (v_ap, _) = b.declare_storage_array(ty_f, w.bytes(), 4);
    let (v_invd, _) = b.declare_storage_array(ty_f, w.bytes(), 5);

    let main_id = b.id();
    b.add_base_compute(main_id, gl_gid, LOCAL_SIZE_X, w.needs_f64());
    let l_entry = b.id();
    let l_body = b.id();
    let l_ret = b.id();

    SpvBuilder::push_inst(&mut b.funcs, 54, &[ty_void, main_id, 0, ty_fn]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_entry]);

    let p_i = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_in_u32, p_i, gl_gid, c_u32_0]);
    let idx = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, idx, p_i]);

    let p_n = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_u32, p_n, pc_var, c_u32_1]);
    let n_val = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, n_val, p_n]);

    let cond = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 176, &[ty_bool, cond, idx, n_val]);
    SpvBuilder::push_inst(&mut b.funcs, 247, &[l_ret, 0]);
    SpvBuilder::push_inst(&mut b.funcs, 250, &[cond, l_body, l_ret]);

    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_body]);
    let p_alpha = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_f, p_alpha, pc_var, c_u32_0]);
    let alpha = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, alpha, p_alpha]);

    let px = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, px, v_x, c_u32_0, idx]);
    let vx = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vx, px]);
    let pp = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pp, v_p, c_u32_0, idx]);
    let vp = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vp, pp]);
    let ap_term = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, ap_term, alpha, vp]);
    let x_new = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 129, &[ty_f, x_new, vx, ap_term]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[px, x_new]);

    let pr = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pr, v_r, c_u32_0, idx]);
    let vr = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vr, pr]);
    let pap = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pap, v_ap, c_u32_0, idx]);
    let vap = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vap, pap]);
    let aap = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, aap, alpha, vap]);
    let r_new = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 131, &[ty_f, r_new, vr, aap]); // OpFSub
    SpvBuilder::push_inst(&mut b.funcs, 62, &[pr, r_new]);

    let pd = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pd, v_invd, c_u32_0, idx]);
    let vd = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vd, pd]);
    let z_new = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, z_new, vd, r_new]);
    let pz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pz, v_z, c_u32_0, idx]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[pz, z_new]);

    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 253, &[]);
    SpvBuilder::push_inst(&mut b.funcs, 56, &[]);
    b.finish()
}

/// Emits SPIR-V 1.0 fused `(x, r)` PCG update (`f32` or `f64`):
/// `x[i] += alpha * p[i]; r[i] -= alpha * ap[i];`
/// Bindings: `0: x, 1: r, 2: p, 3: ap`.
/// PushConstant `{ alpha: f @ offset 0, n: u32 @ offset w.bytes() }`.
fn build_spv_pcg_xr(w: FloatWidth) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let ty_void = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 19, &[ty_void]);
    let ty_fn = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 33, &[ty_fn, ty_void]);
    let ty_bool = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 20, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 21, &[ty_u32, 32, 0]);
    let ty_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 22, &[ty_f, w.bits()]);
    let ty_v3u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 23, &[ty_v3u32, ty_u32, 3]);

    let ty_ptr_in_v3 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_v3, 1, ty_v3u32]);
    let ty_ptr_in_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_u32, 1, ty_u32]);
    let ty_ptr_unif_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_unif_f, 2, ty_f]);

    let gl_gid = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_in_v3, gl_gid, 1]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[gl_gid, 11, 28]);

    let c_u32_0 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_0, 0]);
    let c_u32_1 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_1, 1]);

    let ty_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 30, &[ty_pc, ty_f, ty_u32]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_pc, 2]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 1, 35, w.bytes()]);
    let ty_ptr_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc, 9, ty_pc]);
    let ty_ptr_pc_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_f, 9, ty_f]);
    let ty_ptr_pc_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_u32, 9, ty_u32]);
    let pc_var = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_pc, pc_var, 9]);

    let (v_x, _) = b.declare_storage_array(ty_f, w.bytes(), 0);
    let (v_r, _) = b.declare_storage_array(ty_f, w.bytes(), 1);
    let (v_p, _) = b.declare_storage_array(ty_f, w.bytes(), 2);
    let (v_ap, _) = b.declare_storage_array(ty_f, w.bytes(), 3);

    let main_id = b.id();
    b.add_base_compute(main_id, gl_gid, LOCAL_SIZE_X, w.needs_f64());
    let l_entry = b.id();
    let l_body = b.id();
    let l_ret = b.id();

    SpvBuilder::push_inst(&mut b.funcs, 54, &[ty_void, main_id, 0, ty_fn]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_entry]);

    let p_i = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_in_u32, p_i, gl_gid, c_u32_0]);
    let idx = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, idx, p_i]);

    let p_n = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_u32, p_n, pc_var, c_u32_1]);
    let n_val = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, n_val, p_n]);

    let cond = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 176, &[ty_bool, cond, idx, n_val]);
    SpvBuilder::push_inst(&mut b.funcs, 247, &[l_ret, 0]);
    SpvBuilder::push_inst(&mut b.funcs, 250, &[cond, l_body, l_ret]);

    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_body]);
    let p_alpha = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_f, p_alpha, pc_var, c_u32_0]);
    let alpha = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, alpha, p_alpha]);

    let px = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, px, v_x, c_u32_0, idx]);
    let vx = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vx, px]);
    let pp = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pp, v_p, c_u32_0, idx]);
    let vp = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vp, pp]);
    let ap_term = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, ap_term, alpha, vp]);
    let x_new = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 129, &[ty_f, x_new, vx, ap_term]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[px, x_new]);

    let pr = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pr, v_r, c_u32_0, idx]);
    let vr = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vr, pr]);
    let pap = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pap, v_ap, c_u32_0, idx]);
    let vap = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vap, pap]);
    let aap = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, aap, alpha, vap]);
    let r_new = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 131, &[ty_f, r_new, vr, aap]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[pr, r_new]);

    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 253, &[]);
    SpvBuilder::push_inst(&mut b.funcs, 56, &[]);
    b.finish()
}

/// Emits SPIR-V 1.0 search-direction update `p[i] = z[i] + beta * p[i]` (`f32` or `f64`).
/// Bindings: `0: p`, `1: z`. PushConstant `{ beta: f @ 0, n: u32 @ w.bytes() }`.
fn build_spv_pcg_p(w: FloatWidth) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let ty_void = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 19, &[ty_void]);
    let ty_fn = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 33, &[ty_fn, ty_void]);
    let ty_bool = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 20, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 21, &[ty_u32, 32, 0]);
    let ty_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 22, &[ty_f, w.bits()]);
    let ty_v3u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 23, &[ty_v3u32, ty_u32, 3]);

    let ty_ptr_in_v3 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_v3, 1, ty_v3u32]);
    let ty_ptr_in_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_u32, 1, ty_u32]);
    let ty_ptr_unif_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_unif_f, 2, ty_f]);

    let gl_gid = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_in_v3, gl_gid, 1]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[gl_gid, 11, 28]);

    let c_u32_0 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_0, 0]);
    let c_u32_1 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_1, 1]);

    let ty_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 30, &[ty_pc, ty_f, ty_u32]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_pc, 2]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 1, 35, w.bytes()]);
    let ty_ptr_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc, 9, ty_pc]);
    let ty_ptr_pc_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_f, 9, ty_f]);
    let ty_ptr_pc_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_u32, 9, ty_u32]);
    let pc_var = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_pc, pc_var, 9]);

    let (v_p, _) = b.declare_storage_array(ty_f, w.bytes(), 0);
    let (v_z, _) = b.declare_storage_array(ty_f, w.bytes(), 1);

    let main_id = b.id();
    b.add_base_compute(main_id, gl_gid, LOCAL_SIZE_X, w.needs_f64());
    let l_entry = b.id();
    let l_body = b.id();
    let l_ret = b.id();

    SpvBuilder::push_inst(&mut b.funcs, 54, &[ty_void, main_id, 0, ty_fn]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_entry]);

    let p_i = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_in_u32, p_i, gl_gid, c_u32_0]);
    let idx = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, idx, p_i]);

    let p_n = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_u32, p_n, pc_var, c_u32_1]);
    let n_val = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, n_val, p_n]);

    let cond = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 176, &[ty_bool, cond, idx, n_val]);
    SpvBuilder::push_inst(&mut b.funcs, 247, &[l_ret, 0]);
    SpvBuilder::push_inst(&mut b.funcs, 250, &[cond, l_body, l_ret]);

    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_body]);
    let p_beta = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_f, p_beta, pc_var, c_u32_0]);
    let beta = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, beta, p_beta]);

    let pp = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pp, v_p, c_u32_0, idx]);
    let vp = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vp, pp]);
    let pz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pz, v_z, c_u32_0, idx]);
    let vz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vz, pz]);
    let bp = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, bp, beta, vp]);
    let p_new = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 129, &[ty_f, p_new, vz, bp]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[pp, p_new]);

    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 253, &[]);
    SpvBuilder::push_inst(&mut b.funcs, 56, &[]);
    b.finish()
}

/// Emits SPIR-V 1.0 Chebyshev polynomial preconditioner initializer (`f32` or `f64`):
/// `v = alpha0 * inv_d[i] * r[i]; z[i] = v; dz[i] = v;`
/// Bindings: `0: z, 1: dz, 2: r, 3: inv_d`.
/// PushConstant `{ alpha0: f @ 0, n: u32 @ w.bytes() }`.
fn build_spv_cheby_init(w: FloatWidth) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let ty_void = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 19, &[ty_void]);
    let ty_fn = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 33, &[ty_fn, ty_void]);
    let ty_bool = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 20, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 21, &[ty_u32, 32, 0]);
    let ty_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 22, &[ty_f, w.bits()]);
    let ty_v3u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 23, &[ty_v3u32, ty_u32, 3]);

    let ty_ptr_in_v3 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_v3, 1, ty_v3u32]);
    let ty_ptr_in_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_u32, 1, ty_u32]);
    let ty_ptr_unif_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_unif_f, 2, ty_f]);

    let gl_gid = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_in_v3, gl_gid, 1]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[gl_gid, 11, 28]);

    let c_u32_0 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_0, 0]);
    let c_u32_1 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_1, 1]);

    let ty_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 30, &[ty_pc, ty_f, ty_u32]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_pc, 2]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 1, 35, w.bytes()]);
    let ty_ptr_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc, 9, ty_pc]);
    let ty_ptr_pc_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_f, 9, ty_f]);
    let ty_ptr_pc_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_u32, 9, ty_u32]);
    let pc_var = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_pc, pc_var, 9]);

    let (v_z, _) = b.declare_storage_array(ty_f, w.bytes(), 0);
    let (v_dz, _) = b.declare_storage_array(ty_f, w.bytes(), 1);
    let (v_r, _) = b.declare_storage_array(ty_f, w.bytes(), 2);
    let (v_invd, _) = b.declare_storage_array(ty_f, w.bytes(), 3);

    let main_id = b.id();
    b.add_base_compute(main_id, gl_gid, LOCAL_SIZE_X, w.needs_f64());
    let l_entry = b.id();
    let l_body = b.id();
    let l_ret = b.id();

    SpvBuilder::push_inst(&mut b.funcs, 54, &[ty_void, main_id, 0, ty_fn]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_entry]);

    let p_i = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_in_u32, p_i, gl_gid, c_u32_0]);
    let idx = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, idx, p_i]);

    let p_n = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_u32, p_n, pc_var, c_u32_1]);
    let n_val = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, n_val, p_n]);

    let cond = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 176, &[ty_bool, cond, idx, n_val]);
    SpvBuilder::push_inst(&mut b.funcs, 247, &[l_ret, 0]);
    SpvBuilder::push_inst(&mut b.funcs, 250, &[cond, l_body, l_ret]);

    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_body]);
    let p_a0 = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_f, p_a0, pc_var, c_u32_0]);
    let a0 = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, a0, p_a0]);

    let pr = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pr, v_r, c_u32_0, idx]);
    let vr = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vr, pr]);

    let pd = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pd, v_invd, c_u32_0, idx]);
    let vd = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vd, pd]);

    let dr = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, dr, vd, vr]);
    let v = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, v, a0, dr]);

    let pz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pz, v_z, c_u32_0, idx]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[pz, v]);

    let pdz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pdz, v_dz, c_u32_0, idx]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[pdz, v]);

    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 253, &[]);
    SpvBuilder::push_inst(&mut b.funcs, 56, &[]);
    b.finish()
}

/// Emits SPIR-V 1.0 Chebyshev polynomial preconditioner recurrence step (`f32` or `f64`):
/// `dz[i] = beta * dz[i] + alpha * inv_d[i] * (r[i] - az[i]); z[i] += dz[i];`
/// Bindings: `0: z, 1: dz, 2: r, 3: az, 4: inv_d`.
/// PushConstant `{ alpha: f @ 0, beta: f @ w.bytes(), n: u32 @ 2*w.bytes() }`.
fn build_spv_cheby_step(w: FloatWidth) -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let ty_void = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 19, &[ty_void]);
    let ty_fn = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 33, &[ty_fn, ty_void]);
    let ty_bool = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 20, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 21, &[ty_u32, 32, 0]);
    let ty_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 22, &[ty_f, w.bits()]);
    let ty_v3u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 23, &[ty_v3u32, ty_u32, 3]);

    let ty_ptr_in_v3 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_v3, 1, ty_v3u32]);
    let ty_ptr_in_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_in_u32, 1, ty_u32]);
    let ty_ptr_unif_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_unif_f, 2, ty_f]);

    let gl_gid = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_in_v3, gl_gid, 1]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[gl_gid, 11, 28]);

    let c_u32_0 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_0, 0]);
    let c_u32_1 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_1, 1]);
    let c_u32_2 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 43, &[ty_u32, c_u32_2, 2]);

    let ty_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 30, &[ty_pc, ty_f, ty_f, ty_u32]);
    SpvBuilder::push_inst(&mut b.decorations, 71, &[ty_pc, 2]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 0, 35, 0]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 1, 35, w.bytes()]);
    SpvBuilder::push_inst(&mut b.decorations, 72, &[ty_pc, 2, 35, 2 * w.bytes()]);
    let ty_ptr_pc = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc, 9, ty_pc]);
    let ty_ptr_pc_f = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_f, 9, ty_f]);
    let ty_ptr_pc_u32 = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 32, &[ty_ptr_pc_u32, 9, ty_u32]);
    let pc_var = b.id();
    SpvBuilder::push_inst(&mut b.types_and_globals, 59, &[ty_ptr_pc, pc_var, 9]);

    let (v_z, _) = b.declare_storage_array(ty_f, w.bytes(), 0);
    let (v_dz, _) = b.declare_storage_array(ty_f, w.bytes(), 1);
    let (v_r, _) = b.declare_storage_array(ty_f, w.bytes(), 2);
    let (v_az, _) = b.declare_storage_array(ty_f, w.bytes(), 3);
    let (v_invd, _) = b.declare_storage_array(ty_f, w.bytes(), 4);

    let main_id = b.id();
    b.add_base_compute(main_id, gl_gid, LOCAL_SIZE_X, w.needs_f64());
    let l_entry = b.id();
    let l_body = b.id();
    let l_ret = b.id();

    SpvBuilder::push_inst(&mut b.funcs, 54, &[ty_void, main_id, 0, ty_fn]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_entry]);

    let p_i = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_in_u32, p_i, gl_gid, c_u32_0]);
    let idx = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, idx, p_i]);

    let p_n = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_u32, p_n, pc_var, c_u32_2]);
    let n_val = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_u32, n_val, p_n]);

    let cond = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 176, &[ty_bool, cond, idx, n_val]);
    SpvBuilder::push_inst(&mut b.funcs, 247, &[l_ret, 0]);
    SpvBuilder::push_inst(&mut b.funcs, 250, &[cond, l_body, l_ret]);

    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_body]);
    let p_alpha = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_f, p_alpha, pc_var, c_u32_0]);
    let alpha = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, alpha, p_alpha]);
    let p_beta = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_pc_f, p_beta, pc_var, c_u32_1]);
    let beta = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, beta, p_beta]);

    let pr = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pr, v_r, c_u32_0, idx]);
    let vr = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vr, pr]);

    let paz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, paz, v_az, c_u32_0, idx]);
    let vaz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vaz, paz]);

    let res = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 131, &[ty_f, res, vr, vaz]); // r - az

    let pd = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pd, v_invd, c_u32_0, idx]);
    let vd = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vd, pd]);

    let dr = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, dr, vd, res]);
    let t_alpha = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, t_alpha, alpha, dr]);

    let pdz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pdz, v_dz, c_u32_0, idx]);
    let vdz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vdz, pdz]);
    let t_beta = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 133, &[ty_f, t_beta, beta, vdz]);

    let dz_new = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 129, &[ty_f, dz_new, t_beta, t_alpha]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[pdz, dz_new]);

    let pz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 65, &[ty_ptr_unif_f, pz, v_z, c_u32_0, idx]);
    let vz = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 61, &[ty_f, vz, pz]);
    let z_new = b.id();
    SpvBuilder::push_inst(&mut b.funcs, 129, &[ty_f, z_new, vz, dz_new]);
    SpvBuilder::push_inst(&mut b.funcs, 62, &[pz, z_new]);

    SpvBuilder::push_inst(&mut b.funcs, 249, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 248, &[l_ret]);
    SpvBuilder::push_inst(&mut b.funcs, 253, &[]);
    SpvBuilder::push_inst(&mut b.funcs, 56, &[]);
    b.finish()
}

// ============================================================================
// Vulkan Device Enumeration, Buffer Allocation & Compute Pipeline Execution
// ============================================================================

/// Probes all Vulkan physical devices on this host without requiring any Vulkan SDK headers.
pub fn probe_vulkan_gpus() -> KernelResult<Vec<VulkanDeviceInfo>> {
    let api = VkApi::load()?;
    let app_name = CString::new("rustulation").unwrap();
    let app_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: ptr::null(),
        p_application_name: app_name.as_ptr(),
        application_version: 1,
        p_engine_name: app_name.as_ptr(),
        engine_version: 1,
        api_version: (1 << 22) | (3 << 12),
    };
    let inst_ci = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        p_application_info: &app_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: ptr::null(),
    };
    let mut inst: VkInstance = ptr::null_mut();
    vk_check("vkCreateInstance", unsafe {
        (api.create_instance)(&inst_ci, ptr::null(), &mut inst)
    })?;

    let mut count = 0u32;
    let enum_rc = unsafe { (api.enumerate_physical_devices)(inst, &mut count, ptr::null_mut()) };
    let mut out = Vec::new();
    if enum_rc == VK_SUCCESS && count > 0 {
        let mut devs = vec![ptr::null_mut(); count as usize];
        if unsafe { (api.enumerate_physical_devices)(inst, &mut count, devs.as_mut_ptr()) }
            == VK_SUCCESS
        {
            for (idx, &pd) in devs.iter().enumerate() {
                if let Some(info) = inspect_physical_device(&api, idx, pd) {
                    out.push(info);
                }
            }
        }
    }
    unsafe { (api.destroy_instance)(inst, ptr::null()) };
    Ok(out)
}

fn inspect_physical_device(
    api: &VkApi,
    index: usize,
    pd: VkPhysicalDevice,
) -> Option<VulkanDeviceInfo> {
    let mut props = [0u8; 1024];
    unsafe { (api.get_physical_device_properties)(pd, props.as_mut_ptr()) };
    let device_type = u32::from_ne_bytes(props[16..20].try_into().ok()?);
    let name_c = unsafe { CStr::from_ptr(props[20..276].as_ptr() as *const c_char) };
    let name = name_c.to_string_lossy().into_owned();

    let mut feats = [0u32; 55];
    unsafe { (api.get_physical_device_features)(pd, feats.as_mut_ptr()) };
    let shader_float64 = feats[41] != 0;

    let mut mem_props = VkPhysicalDeviceMemoryProperties {
        memory_type_count: 0,
        memory_types: [VkMemoryType { property_flags: 0, heap_index: 0 }; 32],
        memory_heap_count: 0,
        memory_heaps: [VkMemoryHeap { size: 0, flags: 0 }; 16],
    };
    unsafe { (api.get_physical_device_memory_properties)(pd, &mut mem_props) };
    let mut vram = 0u64;
    for i in 0..(mem_props.memory_heap_count as usize).min(16) {
        if (mem_props.memory_heaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0 {
            vram = vram.max(mem_props.memory_heaps[i].size);
        }
    }

    let mut q_cnt = 0u32;
    unsafe {
        (api.get_physical_device_queue_family_properties)(pd, &mut q_cnt, ptr::null_mut());
    }
    if q_cnt == 0 {
        return None;
    }
    let mut q_props: Vec<VkQueueFamilyProperties> = (0..q_cnt)
        .map(|_| VkQueueFamilyProperties {
            queue_flags: 0,
            queue_count: 0,
            timestamp_valid_bits: 0,
            min_image_transfer_granularity: [0; 3],
        })
        .collect();
    unsafe {
        (api.get_physical_device_queue_family_properties)(pd, &mut q_cnt, q_props.as_mut_ptr());
    }
    let compute_q = q_props
        .iter()
        .position(|q| q.queue_count > 0 && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)?
        as u32;

    Some(VulkanDeviceInfo {
        index,
        name,
        device_type,
        shader_float64,
        device_local_vram_bytes: vram,
        compute_queue_family: compute_q,
    })
}

struct GpuBuffer {
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    _size: VkDeviceSize,
}

struct ComputeKernel {
    module: VkShaderModule,
    ds_layout: VkDescriptorSetLayout,
    pipe_layout: VkPipelineLayout,
    pipeline: VkPipeline,
}

struct KernelSet {
    spmv: ComputeKernel,
    dot: ComputeKernel,
    xrz: ComputeKernel,
    xr: ComputeKernel,
    p: ComputeKernel,
    cheby_init: ComputeKernel,
    cheby_step: ComputeKernel,
}

impl KernelSet {
    fn build(api: &VkApi, device: VkDevice, w: FloatWidth) -> KernelResult<Self> {
        let scalar_n_bytes = w.bytes() + 4;
        let two_scalar_n_bytes = 2 * w.bytes() + 4;
        Ok(Self {
            spmv: build_compute_kernel(api, device, &build_spv_csr_spmv(w), 5, 4)?,
            dot: build_compute_kernel(api, device, &build_spv_dot_stride(w), 3, 8)?,
            xrz: build_compute_kernel(api, device, &build_spv_pcg_xrz(w), 6, scalar_n_bytes)?,
            xr: build_compute_kernel(api, device, &build_spv_pcg_xr(w), 4, scalar_n_bytes)?,
            p: build_compute_kernel(api, device, &build_spv_pcg_p(w), 2, scalar_n_bytes)?,
            cheby_init: build_compute_kernel(api, device, &build_spv_cheby_init(w), 4, scalar_n_bytes)?,
            cheby_step: build_compute_kernel(api, device, &build_spv_cheby_step(w), 5, two_scalar_n_bytes)?,
        })
    }

    unsafe fn destroy(&self, api: &VkApi, device: VkDevice) {
        for k in [
            &self.spmv,
            &self.dot,
            &self.xrz,
            &self.xr,
            &self.p,
            &self.cheby_init,
            &self.cheby_step,
        ] {
            (api.destroy_pipeline)(device, k.pipeline, ptr::null());
            (api.destroy_pipeline_layout)(device, k.pipe_layout, ptr::null());
            (api.destroy_descriptor_set_layout)(device, k.ds_layout, ptr::null());
            (api.destroy_shader_module)(device, k.module, ptr::null());
        }
    }
}

struct VulkanState {
    api: VkApi,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
    mem_props: VkPhysicalDeviceMemoryProperties,
    info: VulkanDeviceInfo,
    k32: KernelSet,
    k64: Option<KernelSet>,
}

unsafe impl Send for VulkanState {}

impl VulkanState {
    fn create(prefer_device_index: Option<usize>) -> KernelResult<Self> {
        let api = VkApi::load()?;
        let app_name = CString::new("rustulation").unwrap();
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: 1,
            p_engine_name: app_name.as_ptr(),
            engine_version: 1,
            api_version: (1 << 22) | (3 << 12),
        };
        let inst_ci = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut instance: VkInstance = ptr::null_mut();
        vk_check("vkCreateInstance", unsafe {
            (api.create_instance)(&inst_ci, ptr::null(), &mut instance)
        })?;

        let mut count = 0u32;
        vk_check("vkEnumeratePhysicalDevices(count)", unsafe {
            (api.enumerate_physical_devices)(instance, &mut count, ptr::null_mut())
        })?;
        if count == 0 {
            unsafe { (api.destroy_instance)(instance, ptr::null()) };
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                "No Vulkan physical devices detected",
            ));
        }
        let mut devs = vec![ptr::null_mut(); count as usize];
        vk_check("vkEnumeratePhysicalDevices", unsafe {
            (api.enumerate_physical_devices)(instance, &mut count, devs.as_mut_ptr())
        })?;

        let candidates: Vec<(VkPhysicalDevice, VulkanDeviceInfo)> = devs
            .into_iter()
            .enumerate()
            .filter_map(|(i, pd)| inspect_physical_device(&api, i, pd).map(|info| (pd, info)))
            .collect();

        let chosen = if let Some(idx) = prefer_device_index {
            candidates.into_iter().find(|(_, info)| info.index == idx)
        } else {
            // Prefer shaderFloat64-capable devices, then Discrete GPU (2) > Integrated (1) > Virtual (3) > CPU (4).
            candidates.into_iter().min_by_key(|(_, info)| {
                let f64_rank = if info.shader_float64 { 0 } else { 1 };
                let type_rank = match info.device_type {
                    2 => 0,
                    1 => 1,
                    3 => 2,
                    _ => 3,
                };
                (f64_rank, type_rank)
            })
        };

        let Some((phys_dev, info)) = chosen else {
            unsafe { (api.destroy_instance)(instance, ptr::null()) };
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                "No Vulkan compute-capable GPU found",
            ));
        };

        let mut mem_props = VkPhysicalDeviceMemoryProperties {
            memory_type_count: 0,
            memory_types: [VkMemoryType { property_flags: 0, heap_index: 0 }; 32],
            memory_heap_count: 0,
            memory_heaps: [VkMemoryHeap { size: 0, flags: 0 }; 16],
        };
        unsafe { (api.get_physical_device_memory_properties)(phys_dev, &mut mem_props) };

        let prio = 1.0f32;
        let q_ci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: info.compute_queue_family,
            queue_count: 1,
            p_queue_priorities: &prio,
        };
        let mut enabled_feats = [0u32; 55];
        if info.shader_float64 {
            enabled_feats[41] = 1; // shaderFloat64 = VK_TRUE
        }
        let dev_ci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &q_ci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: enabled_feats.as_ptr(),
        };
        let mut device: VkDevice = ptr::null_mut();
        vk_check("vkCreateDevice", unsafe {
            (api.create_device)(phys_dev, &dev_ci, ptr::null(), &mut device)
        })?;

        let mut queue: VkQueue = ptr::null_mut();
        unsafe { (api.get_device_queue)(device, info.compute_queue_family, 0, &mut queue) };

        let pool_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: info.compute_queue_family,
        };
        let mut cmd_pool = 0u64;
        vk_check("vkCreateCommandPool", unsafe {
            (api.create_command_pool)(device, &pool_ci, ptr::null(), &mut cmd_pool)
        })?;

        let cb_ai = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: cmd_pool,
            level: 0,
            command_buffer_count: 1,
        };
        let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
        vk_check("vkAllocateCommandBuffers", unsafe {
            (api.allocate_command_buffers)(device, &cb_ai, &mut cmd_buf)
        })?;

        let fence_ci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence = 0u64;
        vk_check("vkCreateFence", unsafe {
            (api.create_fence)(device, &fence_ci, ptr::null(), &mut fence)
        })?;

        let k32 = KernelSet::build(&api, device, FloatWidth::F32)?;
        let k64 = if info.shader_float64 {
            Some(KernelSet::build(&api, device, FloatWidth::F64)?)
        } else {
            None
        };

        Ok(Self {
            api,
            instance,
            device,
            queue,
            cmd_pool,
            cmd_buf,
            fence,
            mem_props,
            info,
            k32,
            k64,
        })
    }

    fn find_memory_type(&self, type_bits: u32, req_flags: VkFlags) -> KernelResult<u32> {
        for i in 0..(self.mem_props.memory_type_count.min(32)) {
            if (type_bits & (1u32 << i)) != 0
                && (self.mem_props.memory_types[i as usize].property_flags & req_flags)
                    == req_flags
            {
                return Ok(i);
            }
        }
        Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!("Vulkan memory type with flags 0x{req_flags:x} not available"),
        ))
    }

    fn alloc_buffer(&self, size: VkDeviceSize, usage: VkFlags, mem_flags: VkFlags) -> KernelResult<GpuBuffer> {
        let alloc_size = size.max(16);
        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: alloc_size,
            usage,
            sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer = 0u64;
        vk_check("vkCreateBuffer", unsafe {
            (self.api.create_buffer)(self.device, &bci, ptr::null(), &mut buffer)
        })?;
        let mut req = VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memory_type_bits: 0,
        };
        unsafe { (self.api.get_buffer_memory_requirements)(self.device, buffer, &mut req) };
        let mem_idx = self.find_memory_type(req.memory_type_bits, mem_flags)?;
        let mai = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: req.size,
            memory_type_index: mem_idx,
        };
        let mut memory = 0u64;
        vk_check("vkAllocateMemory", unsafe {
            (self.api.allocate_memory)(self.device, &mai, ptr::null(), &mut memory)
        })?;
        vk_check("vkBindBufferMemory", unsafe {
            (self.api.bind_buffer_memory)(self.device, buffer, memory, 0)
        })?;
        Ok(GpuBuffer {
            buffer,
            memory,
            _size: alloc_size,
        })
    }

    fn free_buffer(&self, buf: GpuBuffer) {
        unsafe {
            (self.api.destroy_buffer)(self.device, buf.buffer, ptr::null());
            (self.api.free_memory)(self.device, buf.memory, ptr::null());
        }
    }

    fn write_host_buffer<T: Copy>(&self, buf: &GpuBuffer, data: &[T]) -> KernelResult<()> {
        let bytes = std::mem::size_of_val(data) as VkDeviceSize;
        if bytes == 0 {
            return Ok(());
        }
        let mut mapped: *mut c_void = ptr::null_mut();
        vk_check("vkMapMemory", unsafe {
            (self.api.map_memory)(self.device, buf.memory, 0, bytes, 0, &mut mapped)
        })?;
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr() as *const u8, mapped as *mut u8, bytes as usize);
            (self.api.unmap_memory)(self.device, buf.memory);
        }
        Ok(())
    }

    fn read_host_buffer<T: Copy>(&self, buf: &GpuBuffer, out: &mut [T]) -> KernelResult<()> {
        let bytes = std::mem::size_of_val(out) as VkDeviceSize;
        if bytes == 0 {
            return Ok(());
        }
        let mut mapped: *mut c_void = ptr::null_mut();
        vk_check("vkMapMemory", unsafe {
            (self.api.map_memory)(self.device, buf.memory, 0, bytes, 0, &mut mapped)
        })?;
        unsafe {
            ptr::copy_nonoverlapping(mapped as *const u8, out.as_mut_ptr() as *mut u8, bytes as usize);
            (self.api.unmap_memory)(self.device, buf.memory);
        }
        Ok(())
    }

    fn upload_to_device_local<T: Copy>(&self, data: &[T], extra_usage: VkFlags) -> KernelResult<GpuBuffer> {
        let bytes = (std::mem::size_of_val(data) as VkDeviceSize).max(16);
        let staging = self.alloc_buffer(
            bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        self.write_host_buffer(&staging, data)?;
        let dev_buf = self.alloc_buffer(
            bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra_usage,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        self.run_single_cmd(|api, cb| unsafe {
            let copy = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: bytes,
            };
            (api.cmd_copy_buffer)(cb, staging.buffer, dev_buf.buffer, 1, &copy);
        })?;
        self.free_buffer(staging);
        Ok(dev_buf)
    }

    fn update_device_local<T: Copy>(
        &self,
        staging: &GpuBuffer,
        dev_buf: &GpuBuffer,
        data: &[T],
    ) -> KernelResult<()> {
        let bytes = std::mem::size_of_val(data) as VkDeviceSize;
        if bytes == 0 {
            return Ok(());
        }
        self.write_host_buffer(staging, data)?;
        self.run_single_cmd(|api, cb| unsafe {
            let copy = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: bytes,
            };
            (api.cmd_copy_buffer)(cb, staging.buffer, dev_buf.buffer, 1, &copy);
        })
    }

    fn download_from_device_local_with_staging<T: Copy>(
        &self,
        staging: &GpuBuffer,
        dev_buf: &GpuBuffer,
        out: &mut [T],
    ) -> KernelResult<()> {
        let bytes = std::mem::size_of_val(out) as VkDeviceSize;
        if bytes == 0 {
            return Ok(());
        }
        self.run_single_cmd(|api, cb| unsafe {
            let copy = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: bytes,
            };
            (api.cmd_copy_buffer)(cb, dev_buf.buffer, staging.buffer, 1, &copy);
        })?;
        self.read_host_buffer(staging, out)
    }

    fn run_single_cmd<F: FnOnce(&VkApi, VkCommandBuffer)>(&self, record: F) -> KernelResult<()> {
        vk_check("vkResetCommandBuffer", unsafe {
            (self.api.reset_command_buffer)(self.cmd_buf, 0)
        })?;
        let begin = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: ptr::null(),
        };
        vk_check("vkBeginCommandBuffer", unsafe {
            (self.api.begin_command_buffer)(self.cmd_buf, &begin)
        })?;
        record(&self.api, self.cmd_buf);
        vk_check("vkEndCommandBuffer", unsafe {
            (self.api.end_command_buffer)(self.cmd_buf)
        })?;
        vk_check("vkResetFences", unsafe {
            (self.api.reset_fences)(self.device, 1, &self.fence)
        })?;
        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &self.cmd_buf,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        vk_check("vkQueueSubmit", unsafe {
            (self.api.queue_submit)(self.queue, 1, &submit, self.fence)
        })?;
        vk_check("vkWaitForFences", unsafe {
            (self.api.wait_for_fences)(self.device, 1, &self.fence, 1, u64::MAX)
        })?;
        Ok(())
    }

    fn update_ds(&self, ds: VkDescriptorSet, bufs: &[&GpuBuffer]) {
        let infos: Vec<VkDescriptorBufferInfo> = bufs
            .iter()
            .map(|b| VkDescriptorBufferInfo {
                buffer: b.buffer,
                offset: 0,
                range: VK_WHOLE_SIZE,
            })
            .collect();
        let writes: Vec<VkWriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: ds,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: info,
                p_texel_buffer_view: ptr::null(),
            })
            .collect();
        unsafe {
            (self.api.update_descriptor_sets)(
                self.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
        }
    }
}

impl Drop for VulkanState {
    fn drop(&mut self) {
        unsafe {
            self.k32.destroy(&self.api, self.device);
            if let Some(ref k64) = self.k64 {
                k64.destroy(&self.api, self.device);
            }
            (self.api.destroy_fence)(self.device, self.fence, ptr::null());
            (self.api.destroy_command_pool)(self.device, self.cmd_pool, ptr::null());
            (self.api.destroy_device)(self.device, ptr::null());
            (self.api.destroy_instance)(self.instance, ptr::null());
        }
    }
}

fn build_compute_kernel(
    api: &VkApi,
    device: VkDevice,
    spv: &[u32],
    num_bindings: u32,
    push_bytes: u32,
) -> KernelResult<ComputeKernel> {
    let sm_ci = VkShaderModuleCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        code_size: std::mem::size_of_val(spv),
        p_code: spv.as_ptr(),
    };
    let mut module = 0u64;
    vk_check("vkCreateShaderModule", unsafe {
        (api.create_shader_module)(device, &sm_ci, ptr::null(), &mut module)
    })?;

    let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..num_bindings)
        .map(|i| VkDescriptorSetLayoutBinding {
            binding: i,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: ptr::null(),
        })
        .collect();
    let dsl_ci = VkDescriptorSetLayoutCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        binding_count: bindings.len() as u32,
        p_bindings: bindings.as_ptr(),
    };
    let mut ds_layout = 0u64;
    vk_check("vkCreateDescriptorSetLayout", unsafe {
        (api.create_descriptor_set_layout)(device, &dsl_ci, ptr::null(), &mut ds_layout)
    })?;

    let pc_range = VkPushConstantRange {
        stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: push_bytes,
    };
    let pl_ci = VkPipelineLayoutCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        set_layout_count: 1,
        p_set_layouts: &ds_layout,
        push_constant_range_count: if push_bytes > 0 { 1 } else { 0 },
        p_push_constant_ranges: if push_bytes > 0 { &pc_range } else { ptr::null() },
    };
    let mut pipe_layout = 0u64;
    vk_check("vkCreatePipelineLayout", unsafe {
        (api.create_pipeline_layout)(device, &pl_ci, ptr::null(), &mut pipe_layout)
    })?;

    let entry = CString::new("main").unwrap();
    let cp_ci = VkComputePipelineCreateInfo {
        s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            p_name: entry.as_ptr(),
            p_specialization_info: ptr::null(),
        },
        layout: pipe_layout,
        base_pipeline_handle: 0,
        base_pipeline_index: -1,
    };
    let mut pipeline = 0u64;
    vk_check("vkCreateComputePipelines", unsafe {
        (api.create_compute_pipelines)(device, 0, 1, &cp_ci, ptr::null(), &mut pipeline)
    })?;

    Ok(ComputeKernel {
        module,
        ds_layout,
        pipe_layout,
        pipeline,
    })
}

/// CSR representation extracted from a `CscMatrix` for GPU upload and FP64 defect correction.
struct HostCsrF64 {
    row_ptrs: Vec<u32>,
    col_idx: Vec<u32>,
    vals: Vec<f64>,
    inv_diag: Vec<f64>,
    max_diag: f64,
    gershgorin_max: f64,
}

impl HostCsrF64 {
    /// Computes exact FP64 residual `r_out = rhs - A * x` and returns `||r_out||_2`.
    fn residual_fp64(&self, rhs: &[f64], x: &[f64], r_out: &mut [f64]) -> f64 {
        let n = rhs.len();
        let mut r_sq = 0.0_f64;
        for row in 0..n {
            let start = self.row_ptrs[row] as usize;
            let end = self.row_ptrs[row + 1] as usize;
            let mut ax = 0.0_f64;
            for k in start..end {
                ax += self.vals[k] * x[self.col_idx[k] as usize];
            }
            let r = rhs[row] - ax;
            r_out[row] = r;
            r_sq += r * r;
        }
        r_sq.sqrt()
    }
}

/// Converts a symmetric or general `CscMatrix` to 0-based 32-bit CSR `(row_ptrs, col_indices, values)`,
/// extracts strictly positive diagonal inverse `inv_diag`, and computes the exact Gershgorin upper
/// bound `max_i (D_ii^{-1} sum_j |A_ij|)` on `lambda_max(D^{-1} A)`.
fn csc_to_general_csr_u32(matrix: &CscMatrix) -> KernelResult<HostCsrF64> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!("Vulkan GPU PCG requires square matrix, got {}x{}", n, matrix.ncols()),
        ));
    }
    let general = if matrix.storage() == MatrixStorage::General {
        None
    } else {
        Some(matrix.expand_to_general()?)
    };
    let a = general.as_ref().unwrap_or(matrix);
    let col_ptrs = a.col_ptrs();
    let row_indices = a.row_indices();
    let values = a.values();

    let mut row_counts = vec![0u32; n];
    let mut inv_diag = vec![0.0_f64; n];
    let mut row_abs_sum = vec![0.0_f64; n];
    let mut max_diag = 0.0_f64;
    for j in 0..n {
        for idx in col_ptrs[j]..col_ptrs[j + 1] {
            let r = row_indices[idx];
            let v = values[idx];
            if !v.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("Vulkan GPU PCG encountered non-finite entry at ({r},{j})"),
                ));
            }
            row_counts[r] += 1;
            row_abs_sum[r] += v.abs();
            if r == j {
                if v <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("Vulkan GPU PCG requires strictly positive diagonal, got {v} at ({r},{r})"),
                    ));
                }
                inv_diag[r] = 1.0 / v;
                max_diag = max_diag.max(v);
            }
        }
    }
    let mut gershgorin_max = 0.0_f64;
    for r in 0..n {
        let id = inv_diag[r];
        if id == 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("Vulkan GPU PCG missing diagonal entry at row {r}"),
            ));
        }
        gershgorin_max = gershgorin_max.max(row_abs_sum[r] * id);
    }

    let mut row_ptrs = vec![0u32; n + 1];
    for i in 0..n {
        row_ptrs[i + 1] = row_ptrs[i] + row_counts[i];
    }
    let nnz = row_ptrs[n] as usize;
    let mut col_idx = vec![0u32; nnz];
    let mut csr_vals = vec![0.0_f64; nnz];
    let mut cursor = row_ptrs[..n].to_vec();
    for j in 0..n {
        for idx in col_ptrs[j]..col_ptrs[j + 1] {
            let r = row_indices[idx];
            let dst = cursor[r] as usize;
            col_idx[dst] = j as u32;
            csr_vals[dst] = values[idx];
            cursor[r] += 1;
        }
    }
    Ok(HostCsrF64 {
        row_ptrs,
        col_idx,
        vals: csr_vals,
        inv_diag,
        max_diag,
        gershgorin_max: gershgorin_max.max(1.0),
    })
}

/// Computes SPD-preserving Chebyshev polynomial preconditioner coefficients
/// `(alpha0, Vec<(alpha_k, beta_k)>)` for `degree` GPU SpMV smoothing steps over `[a, b]`
/// where `b = 1.02 * gershgorin_max(D^{-1} A)` and `a = eig_ratio * b`.
///
/// Because `b >= lambda_max(D^{-1} A)` and `T_m(x)` is strictly increasing for `x >= 1`,
/// the resulting polynomial operator `P^{-1} = q_d(D^{-1} A) D^{-1}` is mathematically
/// guaranteed to be Symmetric Positive Definite for every SPD matrix `A`.
pub fn chebyshev_poly_coeffs(
    degree: usize,
    gershgorin_max: f64,
    eig_ratio: f64,
) -> (f64, Vec<(f64, f64)>) {
    let b = (1.02 * gershgorin_max).max(1e-12);
    let ratio = eig_ratio.clamp(1e-4, 0.95);
    let a = ratio * b;
    let d_mid = 0.5 * (b + a);
    let c_half = 0.5 * (b - a);
    let alpha0 = 1.0 / d_mid;
    if degree == 0 {
        return (alpha0, Vec::new());
    }
    let tau = d_mid / c_half;
    let mut t_prev = 1.0_f64;
    let mut t_curr = tau;
    let mut steps = Vec::with_capacity(degree);
    for _ in 1..=degree {
        let t_next = 2.0 * tau * t_curr - t_prev;
        let beta_k = t_prev / t_next;
        let alpha_k = (2.0 * t_curr) / (c_half * t_next);
        steps.push((alpha_k, beta_k));
        t_prev = t_curr;
        t_curr = t_next;
    }
    (alpha0, steps)
}

trait GpuFloat: Copy {
    fn zero() -> Self;
    fn to_f64(self) -> f64;
    fn push_scalar_n(scalar: f64, n: u32) -> ([u8; 16], u32);
    fn push_two_scalar_n(alpha: f64, beta: f64, n: u32) -> ([u8; 24], u32);
}

impl GpuFloat for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn push_scalar_n(scalar: f64, n: u32) -> ([u8; 16], u32) {
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&scalar.to_ne_bytes());
        buf[8..12].copy_from_slice(&n.to_ne_bytes());
        (buf, 12)
    }
    #[inline]
    fn push_two_scalar_n(alpha: f64, beta: f64, n: u32) -> ([u8; 24], u32) {
        let mut buf = [0u8; 24];
        buf[0..8].copy_from_slice(&alpha.to_ne_bytes());
        buf[8..16].copy_from_slice(&beta.to_ne_bytes());
        buf[16..20].copy_from_slice(&n.to_ne_bytes());
        (buf, 20)
    }
}

impl GpuFloat for f32 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn push_scalar_n(scalar: f64, n: u32) -> ([u8; 16], u32) {
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&(scalar as f32).to_ne_bytes());
        buf[4..8].copy_from_slice(&n.to_ne_bytes());
        (buf, 8)
    }
    #[inline]
    fn push_two_scalar_n(alpha: f64, beta: f64, n: u32) -> ([u8; 24], u32) {
        let mut buf = [0u8; 24];
        buf[0..4].copy_from_slice(&(alpha as f32).to_ne_bytes());
        buf[4..8].copy_from_slice(&(beta as f32).to_ne_bytes());
        buf[8..12].copy_from_slice(&n.to_ne_bytes());
        (buf, 12)
    }
}

struct ResidentPcgContext {
    b_row: GpuBuffer,
    b_col: GpuBuffer,
    b_val: GpuBuffer,
    b_invd: GpuBuffer,
    b_x: GpuBuffer,
    b_r: GpuBuffer,
    b_z: GpuBuffer,
    b_p: GpuBuffer,
    b_ap: GpuBuffer,
    b_dz: Option<GpuBuffer>,
    b_az: Option<GpuBuffer>,
    b_part1: GpuBuffer,
    b_part2: GpuBuffer,
    desc_pool: VkDescriptorPool,
    dsets: [VkDescriptorSet; 10],
    poly_degree: usize,
    cheby_alpha0: f64,
    cheby_steps: Vec<(f64, f64)>,
    n: usize,
}

impl ResidentPcgContext {
    fn create<T: GpuFloat>(
        st: &VulkanState,
        ks: &KernelSet,
        row_ptrs: &[u32],
        col_idx: &[u32],
        vals: &[T],
        inv_diag: &[T],
        precond: GpuPrecondKind,
        gershgorin_max: f64,
        poly_eig_ratio: f64,
    ) -> KernelResult<Self> {
        let n = inv_diag.len();
        let zeros = vec![T::zero(); n];
        let poly_degree = match precond {
            GpuPrecondKind::Jacobi => 0,
            GpuPrecondKind::Polynomial { degree } => degree,
        };
        let (cheby_alpha0, cheby_steps) = if poly_degree > 0 {
            chebyshev_poly_coeffs(poly_degree, gershgorin_max, poly_eig_ratio)
        } else {
            (1.0, Vec::new())
        };

        let b_row = st.upload_to_device_local(row_ptrs, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?;
        let b_col = st.upload_to_device_local(col_idx, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?;
        let b_val = st.upload_to_device_local(vals, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?;
        let b_invd = st.upload_to_device_local(inv_diag, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?;
        let b_x = st.upload_to_device_local(
            &zeros,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        )?;
        let b_r = st.upload_to_device_local(
            &zeros,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        )?;
        let b_z = st.upload_to_device_local(
            &zeros,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        )?;
        let b_p = st.upload_to_device_local(
            &zeros,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        )?;
        let b_ap = st.upload_to_device_local(&zeros, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?;
        let (b_dz, b_az) = if poly_degree > 0 {
            (
                Some(st.upload_to_device_local(&zeros, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?),
                Some(st.upload_to_device_local(&zeros, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)?),
            )
        } else {
            (None, None)
        };

        let partial_bytes = (REDUCTION_LANES * std::mem::size_of::<T>()) as VkDeviceSize;
        let host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let b_part1 = st.alloc_buffer(partial_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags)?;
        let b_part2 = st.alloc_buffer(partial_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags)?;

        let num_sets: u32 = if poly_degree > 0 { 10 } else { 6 };
        let pool_size = VkDescriptorPoolSize {
            ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: if poly_degree > 0 { 48 } else { 28 },
        };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: num_sets,
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let mut desc_pool = 0u64;
        vk_check("vkCreateDescriptorPool", unsafe {
            (st.api.create_descriptor_pool)(st.device, &dp_ci, ptr::null(), &mut desc_pool)
        })?;
        let layouts = [
            ks.spmv.ds_layout,       // 0: Ap = A * p
            ks.dot.ds_layout,        // 1: dot(p, Ap)
            ks.xrz.ds_layout,        // 2: Jacobi x,r,z update
            ks.dot.ds_layout,        // 3: dot(r, z)
            ks.dot.ds_layout,        // 4: dot(r, r)
            ks.p.ds_layout,          // 5: p = z + beta * p
            ks.xr.ds_layout,         // 6: Polynomial x,r update
            ks.cheby_init.ds_layout, // 7: z = dz = alpha0 * inv_d * r
            ks.spmv.ds_layout,       // 8: az = A * z
            ks.cheby_step.ds_layout, // 9: cheby step
        ];
        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: desc_pool,
            descriptor_set_count: num_sets,
            p_set_layouts: layouts.as_ptr(),
        };
        let mut dsets = [0u64; 10];
        vk_check("vkAllocateDescriptorSets", unsafe {
            (st.api.allocate_descriptor_sets)(st.device, &ds_ai, dsets.as_mut_ptr())
        })?;

        st.update_ds(dsets[0], &[&b_row, &b_col, &b_val, &b_p, &b_ap]);
        st.update_ds(dsets[1], &[&b_p, &b_ap, &b_part1]);
        st.update_ds(dsets[2], &[&b_x, &b_r, &b_z, &b_p, &b_ap, &b_invd]);
        st.update_ds(dsets[3], &[&b_r, &b_z, &b_part1]);
        st.update_ds(dsets[4], &[&b_r, &b_r, &b_part2]);
        st.update_ds(dsets[5], &[&b_p, &b_z]);
        if poly_degree > 0 {
            let dz = b_dz.as_ref().unwrap();
            let az = b_az.as_ref().unwrap();
            st.update_ds(dsets[6], &[&b_x, &b_r, &b_p, &b_ap]);
            st.update_ds(dsets[7], &[&b_z, dz, &b_r, &b_invd]);
            st.update_ds(dsets[8], &[&b_row, &b_col, &b_val, &b_z, az]);
            st.update_ds(dsets[9], &[&b_z, dz, &b_r, az, &b_invd]);
        }

        Ok(Self {
            b_row,
            b_col,
            b_val,
            b_invd,
            b_x,
            b_r,
            b_z,
            b_p,
            b_ap,
            b_dz,
            b_az,
            b_part1,
            b_part2,
            desc_pool,
            dsets,
            poly_degree,
            cheby_alpha0,
            cheby_steps,
            n,
        })
    }

    fn destroy(self, st: &VulkanState) {
        unsafe { (st.api.destroy_descriptor_pool)(st.device, self.desc_pool, ptr::null()) };
        for b in [
            self.b_row,
            self.b_col,
            self.b_val,
            self.b_invd,
            self.b_x,
            self.b_r,
            self.b_z,
            self.b_p,
            self.b_ap,
            self.b_part1,
            self.b_part2,
        ] {
            st.free_buffer(b);
        }
        if let Some(b) = self.b_dz {
            st.free_buffer(b);
        }
        if let Some(b) = self.b_az {
            st.free_buffer(b);
        }
    }

    /// Runs a full VRAM-resident PCG solve assuming `b_r` holds the RHS and `b_x`, `b_p` are zeroed.
    /// Returns `(iters, abs_res, rel_res, converged, reason)`.
    #[allow(clippy::too_many_arguments)]
    fn run_pcg<T: GpuFloat>(
        &self,
        st: &VulkanState,
        ks: &KernelSet,
        b_norm: f64,
        tol: f64,
        max_iters: usize,
        initial_rz: Option<f64>,
    ) -> KernelResult<(usize, f64, f64, bool, String)> {
        let n_u32 = self.n as u32;
        let groups_n = n_u32.div_ceil(LOCAL_SIZE_X);
        let dot_pc: [u32; 2] = [n_u32, REDUCTION_LANES as u32];
        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
        };

        let mut host_p1 = vec![T::zero(); REDUCTION_LANES];
        let mut host_p2 = vec![T::zero(); REDUCTION_LANES];

        // Compute initial preconditioned residual z_0 = P^{-1} r_0, p_0 = z_0, and rz = dot(r_0, z_0).
        let mut rz = if let Some(rz0) = initial_rz {
            rz0
        } else {
            let (pc_a0, pc_a0_sz) = T::push_scalar_n(self.cheby_alpha0, n_u32);
            let (pc_zero, pc_zero_sz) = T::push_scalar_n(0.0, n_u32);
            st.run_single_cmd(|api, cb| unsafe {
                // z = dz = alpha0 * inv_d * r
                (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.cheby_init.pipeline);
                (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.cheby_init.pipe_layout, 0, 1, &self.dsets[7], 0, ptr::null());
                (api.cmd_push_constants)(cb, ks.cheby_init.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_a0_sz, pc_a0.as_ptr() as *const c_void);
                (api.cmd_dispatch)(cb, groups_n, 1, 1);

                for &(ak, bk) in &self.cheby_steps {
                    (api.cmd_pipeline_barrier)(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());
                    (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.spmv.pipeline);
                    (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.spmv.pipe_layout, 0, 1, &self.dsets[8], 0, ptr::null());
                    (api.cmd_push_constants)(cb, ks.spmv.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &n_u32 as *const u32 as *const c_void);
                    (api.cmd_dispatch)(cb, groups_n, 1, 1);

                    (api.cmd_pipeline_barrier)(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());
                    let (pc_step, pc_step_sz) = T::push_two_scalar_n(ak, bk, n_u32);
                    (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.cheby_step.pipeline);
                    (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.cheby_step.pipe_layout, 0, 1, &self.dsets[9], 0, ptr::null());
                    (api.cmd_push_constants)(cb, ks.cheby_step.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_step_sz, pc_step.as_ptr() as *const c_void);
                    (api.cmd_dispatch)(cb, groups_n, 1, 1);
                }

                (api.cmd_pipeline_barrier)(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());
                // p = z + 0 * p = z
                (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.p.pipeline);
                (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.p.pipe_layout, 0, 1, &self.dsets[5], 0, ptr::null());
                (api.cmd_push_constants)(cb, ks.p.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_zero_sz, pc_zero.as_ptr() as *const c_void);
                (api.cmd_dispatch)(cb, groups_n, 1, 1);

                (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.dot.pipeline);
                (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.dot.pipe_layout, 0, 1, &self.dsets[3], 0, ptr::null());
                (api.cmd_push_constants)(cb, ks.dot.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, dot_pc.as_ptr() as *const c_void);
                (api.cmd_dispatch)(cb, REDUCTION_WORKGROUPS, 1, 1);
            })?;
            st.read_host_buffer(&self.b_part1, &mut host_p1)?;
            host_p1.iter().map(|v| v.to_f64()).sum()
        };

        if !rz.is_finite() || rz <= 0.0 {
            return Ok((0, b_norm, 1.0, false, format!("non_positive_rz0={rz:.3e}")));
        }

        let mut iters = 0usize;
        let mut rel_res = 1.0_f64;
        let mut abs_res = b_norm;
        let mut converged = false;
        let mut reason = "max_iters_reached".to_string();
        let mut pending_beta: Option<f64> = None;

        for iter in 1..=max_iters {
            iters = iter;
            let beta_push = pending_beta.take().map(|b| T::push_scalar_n(b, n_u32));

            // Submit 1 (fused): [p = z + beta*p; barrier]; Ap = A * p; barrier; partial = dot(p, Ap)
            st.run_single_cmd(|api, cb| unsafe {
                if let Some((ref pc_beta, pc_sz)) = beta_push {
                    (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.p.pipeline);
                    (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.p.pipe_layout, 0, 1, &self.dsets[5], 0, ptr::null());
                    (api.cmd_push_constants)(cb, ks.p.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz, pc_beta.as_ptr() as *const c_void);
                    (api.cmd_dispatch)(cb, groups_n, 1, 1);
                    (api.cmd_pipeline_barrier)(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());
                }

                (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.spmv.pipeline);
                (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.spmv.pipe_layout, 0, 1, &self.dsets[0], 0, ptr::null());
                (api.cmd_push_constants)(cb, ks.spmv.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &n_u32 as *const u32 as *const c_void);
                (api.cmd_dispatch)(cb, groups_n, 1, 1);

                (api.cmd_pipeline_barrier)(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());

                (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.dot.pipeline);
                (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.dot.pipe_layout, 0, 1, &self.dsets[1], 0, ptr::null());
                (api.cmd_push_constants)(cb, ks.dot.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, dot_pc.as_ptr() as *const c_void);
                (api.cmd_dispatch)(cb, REDUCTION_WORKGROUPS, 1, 1);
            })?;
            st.read_host_buffer(&self.b_part1, &mut host_p1)?;
            let p_ap: f64 = host_p1.iter().map(|v| v.to_f64()).sum();
            if !p_ap.is_finite() || p_ap <= 0.0 {
                reason = format!("breakdown_non_spd_pAp={p_ap:.3e}");
                break;
            }
            let alpha = rz / p_ap;
            let (pc_alpha, pc_alpha_sz) = T::push_scalar_n(alpha, n_u32);

            // Submit 2 (fused): (x, r) update + preconditioner z = P^{-1} r + dot(r, z) & dot(r, r)
            if self.poly_degree == 0 {
                st.run_single_cmd(|api, cb| unsafe {
                    (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.xrz.pipeline);
                    (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.xrz.pipe_layout, 0, 1, &self.dsets[2], 0, ptr::null());
                    (api.cmd_push_constants)(cb, ks.xrz.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_alpha_sz, pc_alpha.as_ptr() as *const c_void);
                    (api.cmd_dispatch)(cb, groups_n, 1, 1);

                    (api.cmd_pipeline_barrier)(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());

                    (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.dot.pipeline);
                    (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.dot.pipe_layout, 0, 1, &self.dsets[3], 0, ptr::null());
                    (api.cmd_push_constants)(cb, ks.dot.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, dot_pc.as_ptr() as *const c_void);
                    (api.cmd_dispatch)(cb, REDUCTION_WORKGROUPS, 1, 1);

                    (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.dot.pipe_layout, 0, 1, &self.dsets[4], 0, ptr::null());
                    (api.cmd_dispatch)(cb, REDUCTION_WORKGROUPS, 1, 1);
                })?;
            } else {
                let (pc_a0, pc_a0_sz) = T::push_scalar_n(self.cheby_alpha0, n_u32);
                st.run_single_cmd(|api, cb| unsafe {
                    (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.xr.pipeline);
                    (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.xr.pipe_layout, 0, 1, &self.dsets[6], 0, ptr::null());
                    (api.cmd_push_constants)(cb, ks.xr.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_alpha_sz, pc_alpha.as_ptr() as *const c_void);
                    (api.cmd_dispatch)(cb, groups_n, 1, 1);

                    (api.cmd_pipeline_barrier)(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());

                    (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.cheby_init.pipeline);
                    (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.cheby_init.pipe_layout, 0, 1, &self.dsets[7], 0, ptr::null());
                    (api.cmd_push_constants)(cb, ks.cheby_init.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_a0_sz, pc_a0.as_ptr() as *const c_void);
                    (api.cmd_dispatch)(cb, groups_n, 1, 1);

                    for &(ak, bk) in &self.cheby_steps {
                        (api.cmd_pipeline_barrier)(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());
                        (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.spmv.pipeline);
                        (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.spmv.pipe_layout, 0, 1, &self.dsets[8], 0, ptr::null());
                        (api.cmd_push_constants)(cb, ks.spmv.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &n_u32 as *const u32 as *const c_void);
                        (api.cmd_dispatch)(cb, groups_n, 1, 1);

                        (api.cmd_pipeline_barrier)(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());
                        let (pc_step, pc_step_sz) = T::push_two_scalar_n(ak, bk, n_u32);
                        (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.cheby_step.pipeline);
                        (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.cheby_step.pipe_layout, 0, 1, &self.dsets[9], 0, ptr::null());
                        (api.cmd_push_constants)(cb, ks.cheby_step.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_step_sz, pc_step.as_ptr() as *const c_void);
                        (api.cmd_dispatch)(cb, groups_n, 1, 1);
                    }

                    (api.cmd_pipeline_barrier)(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, ptr::null(), 0, ptr::null());

                    (api.cmd_bind_pipeline)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.dot.pipeline);
                    (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.dot.pipe_layout, 0, 1, &self.dsets[3], 0, ptr::null());
                    (api.cmd_push_constants)(cb, ks.dot.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, dot_pc.as_ptr() as *const c_void);
                    (api.cmd_dispatch)(cb, REDUCTION_WORKGROUPS, 1, 1);

                    (api.cmd_bind_descriptor_sets)(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ks.dot.pipe_layout, 0, 1, &self.dsets[4], 0, ptr::null());
                    (api.cmd_dispatch)(cb, REDUCTION_WORKGROUPS, 1, 1);
                })?;
            }

            st.read_host_buffer(&self.b_part1, &mut host_p1)?;
            st.read_host_buffer(&self.b_part2, &mut host_p2)?;
            let rz_new: f64 = host_p1.iter().map(|v| v.to_f64()).sum();
            let rr: f64 = host_p2.iter().map(|v| v.to_f64()).sum();
            if !rr.is_finite() || !rz_new.is_finite() {
                reason = "non_finite_residual".to_string();
                break;
            }
            abs_res = rr.max(0.0).sqrt();
            rel_res = abs_res / b_norm;
            if rel_res <= tol {
                converged = true;
                reason = "converged_rtol".to_string();
                break;
            }
            if rz_new <= 0.0 {
                reason = format!("non_positive_rz={rz_new:.3e}");
                break;
            }

            pending_beta = Some(rz_new / rz);
            rz = rz_new;
        }

        Ok((iters, abs_res, rel_res, converged, reason))
    }
}

/// Thread-safe Vulkan Compute GPU PCG linear solver (`solver.vulkan_pcg`) supporting
/// Jacobi & Chebyshev polynomial preconditioning and FP64 / Mixed FP32-FP64 iterative refinement.
pub struct VulkanPcgSolver {
    state: Mutex<VulkanState>,
    info: VulkanDeviceInfo,
    config: VulkanPcgConfig,
}

impl VulkanPcgSolver {
    /// Initializes Vulkan Compute on the best discrete/integrated GPU with default FP64 Jacobi config.
    pub fn try_new(prefer_device_index: Option<usize>) -> KernelResult<Self> {
        Self::try_new_with_config(prefer_device_index, VulkanPcgConfig::default())
    }

    /// Initializes Vulkan Compute with explicit [`VulkanPcgConfig`].
    pub fn try_new_with_config(
        prefer_device_index: Option<usize>,
        config: VulkanPcgConfig,
    ) -> KernelResult<Self> {
        config.validate()?;
        let state = VulkanState::create(prefer_device_index)?;
        let info = state.info.clone();
        Ok(Self {
            state: Mutex::new(state),
            info,
            config,
        })
    }

    pub fn device_info(&self) -> &VulkanDeviceInfo {
        &self.info
    }

    pub fn config(&self) -> VulkanPcgConfig {
        self.config
    }

    /// Executes a VRAM-resident GPU PCG solve of `matrix * u_out = rhs` using `self.config`.
    pub fn solve_csc(
        &self,
        matrix: &CscMatrix,
        rhs: &[f64],
        u_out: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<VulkanGpuSolveReport> {
        self.solve_csc_with_config(matrix, rhs, u_out, tol, max_iters, self.config)
    }

    /// Executes a VRAM-resident GPU PCG solve of `matrix * u_out = rhs` using an explicit [`VulkanPcgConfig`].
    pub fn solve_csc_with_config(
        &self,
        matrix: &CscMatrix,
        rhs: &[f64],
        u_out: &mut [f64],
        tol: f64,
        max_iters: usize,
        config: VulkanPcgConfig,
    ) -> KernelResult<VulkanGpuSolveReport> {
        config.validate()?;
        let mut _prof = ProfileScope::enter("gpu", "vulkan.pcg");
        let n = matrix.nrows();
        _prof.set_counter("dofs", n as f64);
        _prof.set_counter("nnz", matrix.nnz() as f64);

        if rhs.len() != n || u_out.len() != n {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Dimension mismatch: matrix {n}x{n}, rhs={}, u_out={}",
                    rhs.len(),
                    u_out.len()
                ),
            ));
        }
        if n == 0 {
            return Ok(VulkanGpuSolveReport {
                device: self.info.clone(),
                dim: 0,
                nnz: 0,
                stats: IterativeSolveStats {
                    iterations: 0,
                    final_residual: 0.0,
                    converged: true,
                },
                backward_error: 0.0,
                upload_ms: 0.0,
                solve_ms: 0.0,
                precond: config.precond,
                precision: config.precision,
                refinement_iters: 0,
            });
        }

        let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !b_norm.is_finite() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite RHS in VulkanPcgSolver",
            ));
        }
        if b_norm == 0.0 {
            u_out.fill(0.0);
            return Ok(VulkanGpuSolveReport {
                device: self.info.clone(),
                dim: n,
                nnz: matrix.nnz(),
                stats: IterativeSolveStats {
                    iterations: 0,
                    final_residual: 0.0,
                    converged: true,
                },
                backward_error: 0.0,
                upload_ms: 0.0,
                solve_ms: 0.0,
                precond: config.precond,
                precision: config.precision,
                refinement_iters: 0,
            });
        }

        let report = match config.precision {
            GpuPrecisionMode::Fp64 => {
                self.solve_fp64_gpu(matrix, rhs, u_out, b_norm, tol, max_iters, config)?
            }
            GpuPrecisionMode::MixedFp32Fp64 => {
                self.solve_mixed_fp32_fp64_gpu(matrix, rhs, u_out, b_norm, tol, max_iters, config)?
            }
        };

        _prof.set_counter("iterations", report.stats.iterations as f64);
        _prof.set_counter("upload_ms", report.upload_ms);
        _prof.set_counter("solve_ms", report.solve_ms);
        Ok(report)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_fp64_gpu(
        &self,
        matrix: &CscMatrix,
        rhs: &[f64],
        u_out: &mut [f64],
        b_norm: f64,
        tol: f64,
        max_iters: usize,
        config: VulkanPcgConfig,
    ) -> KernelResult<VulkanGpuSolveReport> {
        let n = matrix.nrows();
        let t_up = std::time::Instant::now();
        let csr = csc_to_general_csr_u32(matrix)?;

        let st = self.state.lock().map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "Vulkan mutex poisoned",
            )
        })?;
        let Some(ref ks) = st.k64 else {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "Vulkan device '{}' lacks shaderFloat64; use GpuPrecisionMode::MixedFp32Fp64",
                    self.info.name
                ),
            ));
        };

        let ctx = ResidentPcgContext::create::<f64>(
            &st,
            ks,
            &csr.row_ptrs,
            &csr.col_idx,
            &csr.vals,
            &csr.inv_diag,
            config.precond,
            csr.gershgorin_max,
            config.poly_eig_ratio,
        )?;

        let vec_bytes = (n * std::mem::size_of::<f64>()) as VkDeviceSize;
        let staging = st.alloc_buffer(
            vec_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        st.update_device_local(&staging, &ctx.b_r, rhs)?;

        let initial_rz = if ctx.poly_degree == 0 {
            let z0: Vec<f64> = rhs.iter().zip(&csr.inv_diag).map(|(&r, &d)| r * d).collect();
            let rz0: f64 = rhs.iter().zip(&z0).map(|(&r, &z)| r * z).sum();
            st.update_device_local(&staging, &ctx.b_z, &z0)?;
            st.update_device_local(&staging, &ctx.b_p, &z0)?;
            Some(rz0)
        } else {
            None
        };

        let upload_ms = t_up.elapsed().as_secs_f64() * 1e3;
        let t_solve = std::time::Instant::now();

        let (iters, abs_res, rel_res, converged, reason) =
            ctx.run_pcg::<f64>(&st, ks, b_norm, tol, max_iters, initial_rz)?;

        let solve_ms = t_solve.elapsed().as_secs_f64() * 1e3;
        st.download_from_device_local_with_staging(&staging, &ctx.b_x, u_out)?;
        st.free_buffer(staging);
        ctx.destroy(&st);
        drop(st);

        let berr = kits::algebra::linear_backward_error(matrix, u_out, rhs)?;
        let stats = IterativeSolveStats {
            iterations: iters,
            final_residual: abs_res,
            converged,
        };
        if !converged {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "VulkanPcgSolver (FP64, {:?}) did not converge on '{}' after {} iters (rel_res={:.3e}, reason={})",
                    config.precond, self.info.name, iters, rel_res, reason
                ),
            ));
        }
        Ok(VulkanGpuSolveReport {
            device: self.info.clone(),
            dim: n,
            nnz: csr.vals.len(),
            stats,
            backward_error: berr,
            upload_ms,
            solve_ms,
            precond: config.precond,
            precision: GpuPrecisionMode::Fp64,
            refinement_iters: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_mixed_fp32_fp64_gpu(
        &self,
        matrix: &CscMatrix,
        rhs: &[f64],
        u_out: &mut [f64],
        b_norm: f64,
        tol: f64,
        max_iters: usize,
        config: VulkanPcgConfig,
    ) -> KernelResult<VulkanGpuSolveReport> {
        let n = matrix.nrows();
        let t_up = std::time::Instant::now();
        let csr = csc_to_general_csr_u32(matrix)?;

        // Normalize matrix by max_diag so A_f32 entries stay O(1) without FP32 overflow/underflow.
        let inv_mat_scale = 1.0 / csr.max_diag;
        let vals_f32: Vec<f32> = csr.vals.iter().map(|&v| (v * inv_mat_scale) as f32).collect();
        let inv_diag_f32: Vec<f32> = csr
            .inv_diag
            .iter()
            .map(|&d| (d * csr.max_diag) as f32)
            .collect();
        if vals_f32.iter().any(|v| !v.is_finite())
            || inv_diag_f32.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Matrix entries cannot be represented stably in FP32 for MixedFp32Fp64 mode",
            ));
        }

        let st = self.state.lock().map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "Vulkan mutex poisoned",
            )
        })?;
        let ks = &st.k32;
        let ctx = ResidentPcgContext::create::<f32>(
            &st,
            ks,
            &csr.row_ptrs,
            &csr.col_idx,
            &vals_f32,
            &inv_diag_f32,
            config.precond,
            csr.gershgorin_max,
            config.poly_eig_ratio,
        )?;

        let vec_bytes = (n * std::mem::size_of::<f32>()) as VkDeviceSize;
        let staging = st.alloc_buffer(
            vec_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;

        let upload_ms = t_up.elapsed().as_secs_f64() * 1e3;
        let t_solve = std::time::Instant::now();

        u_out.fill(0.0);
        let zeros_f32 = vec![0.0_f32; n];
        let mut r_fp64 = rhs.to_vec();
        let mut rhs_f32 = vec![0.0_f32; n];
        let mut z0_f32 = vec![0.0_f32; n];
        let mut y_f32 = vec![0.0_f32; n];

        let mut total_iters = 0usize;
        let mut refinement_iters = 0usize;
        let mut res_norm = b_norm;
        let mut rel_res = 1.0_f64;
        let mut converged = false;
        let mut reason = "max_refinement_iters_reached".to_string();

        for outer in 1..=config.max_refinement_iters {
            if outer > 1 {
                res_norm = csr.residual_fp64(rhs, u_out, &mut r_fp64);
                rel_res = res_norm / b_norm;
                if rel_res <= tol {
                    converged = true;
                    reason = "converged_fp64_rtol".to_string();
                    break;
                }
            }
            let remaining = max_iters.saturating_sub(total_iters);
            if remaining == 0 {
                reason = "max_iters_reached".to_string();
                break;
            }

            // Scale FP64 defect residual to unit L2 norm before casting to FP32.
            let inv_r = 1.0 / res_norm;
            let mut r_f32_sq = 0.0_f64;
            for i in 0..n {
                let v = (r_fp64[i] * inv_r) as f32;
                rhs_f32[i] = v;
                r_f32_sq += (v as f64) * (v as f64);
            }
            let rhs_f32_norm = r_f32_sq.sqrt().max(1e-30);

            st.update_device_local(&staging, &ctx.b_x, &zeros_f32)?;
            st.update_device_local(&staging, &ctx.b_r, &rhs_f32)?;
            let initial_rz = if ctx.poly_degree == 0 {
                let mut rz0 = 0.0_f64;
                for i in 0..n {
                    let z = rhs_f32[i] * inv_diag_f32[i];
                    z0_f32[i] = z;
                    rz0 += (rhs_f32[i] as f64) * (z as f64);
                }
                st.update_device_local(&staging, &ctx.b_z, &z0_f32)?;
                st.update_device_local(&staging, &ctx.b_p, &z0_f32)?;
                Some(rz0)
            } else {
                st.update_device_local(&staging, &ctx.b_p, &zeros_f32)?;
                None
            };

            let needed = (tol / rel_res) * 0.1;
            let inner_tol = needed.max(config.mixed_inner_tol).min(1e-2);

            let (inner_iters, _inner_abs, _inner_rel, _inner_conv, _inner_reason) =
                ctx.run_pcg::<f32>(&st, ks, rhs_f32_norm, inner_tol, remaining, initial_rz)?;

            total_iters += inner_iters;
            refinement_iters = outer;

            st.download_from_device_local_with_staging(&staging, &ctx.b_x, &mut y_f32)?;

            // Accumulate defect correction in FP64: u += (res_norm / max_diag) * y_f32
            let corr_scale = res_norm * inv_mat_scale;
            for i in 0..n {
                u_out[i] += corr_scale * (y_f32[i] as f64);
            }

            let prev_rel = rel_res;
            res_norm = csr.residual_fp64(rhs, u_out, &mut r_fp64);
            rel_res = res_norm / b_norm;
            if !rel_res.is_finite() {
                reason = "non_finite_fp64_residual".to_string();
                break;
            }
            if rel_res <= tol {
                converged = true;
                reason = "converged_fp64_rtol".to_string();
                break;
            }
            if rel_res >= 0.95 * prev_rel {
                reason = format!("refinement_stagnated_at_{rel_res:.3e}");
                break;
            }
        }

        let solve_ms = t_solve.elapsed().as_secs_f64() * 1e3;
        st.free_buffer(staging);
        ctx.destroy(&st);
        drop(st);

        let berr = kits::algebra::linear_backward_error(matrix, u_out, rhs)?;
        let stats = IterativeSolveStats {
            iterations: total_iters,
            final_residual: res_norm,
            converged,
        };
        if !converged {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "VulkanPcgSolver (MixedFp32Fp64, {:?}) did not converge on '{}' after {} inner iters / {} refinements (rel_res={:.3e}, reason={})",
                    config.precond, self.info.name, total_iters, refinement_iters, rel_res, reason
                ),
            ));
        }
        Ok(VulkanGpuSolveReport {
            device: self.info.clone(),
            dim: n,
            nnz: csr.vals.len(),
            stats,
            backward_error: berr,
            upload_ms,
            solve_ms,
            precond: config.precond,
            precision: GpuPrecisionMode::MixedFp32Fp64,
            refinement_iters,
        })
    }
}

impl IterativeLinearSolver for VulkanPcgSolver {
    fn descriptor(&self) -> PluginDescriptor {
        vulkan_pcg_descriptor()
    }

    fn solve(
        &self,
        _op: &dyn LinearOperator,
        _precond: Option<&dyn Preconditioner>,
        _rhs: &[f64],
        _x: &mut [f64],
        _tol: f64,
        _max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::CAPABILITY_MISMATCH,
            "solver.vulkan_pcg requires assembled CscMatrix (use solve_assembled / solve_csc)",
        ))
    }

    fn solve_assembled(
        &self,
        matrix: &CscMatrix,
        _precond: Option<Arc<dyn Preconditioner>>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        Ok(self.solve_csc(matrix, rhs, x, tol, max_iters)?.stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poisson_3d_spd(m: usize) -> CscMatrix {
        let n = m * m * m;
        let mut triplets = Vec::with_capacity(n * 4);
        for z in 0..m {
            for y in 0..m {
                for x in 0..m {
                    let id = (z * m + y) * m + x;
                    triplets.push((id, id, 6.0));
                    if x + 1 < m {
                        triplets.push((id + 1, id, -1.0));
                    }
                    if y + 1 < m {
                        triplets.push((id + m, id, -1.0));
                    }
                    if z + 1 < m {
                        triplets.push((id + m * m, id, -1.0));
                    }
                }
            }
        }
        CscMatrix::from_triplets(n, n, MatrixStorage::SymmetricLower, &triplets).unwrap()
    }

    #[test]
    fn spirv_emitters_and_chebyshev_polynomial_are_valid_without_gpu() {
        for w in [FloatWidth::F32, FloatWidth::F64] {
            for spv in [
                build_spv_csr_spmv(w),
                build_spv_dot_stride(w),
                build_spv_pcg_xrz(w),
                build_spv_pcg_xr(w),
                build_spv_pcg_p(w),
                build_spv_cheby_init(w),
                build_spv_cheby_step(w),
            ] {
                assert_eq!(spv[0], 0x0723_0203, "SPIR-V magic mismatch");
                assert_eq!(spv[1], 0x0001_0000, "SPIR-V 1.0 version mismatch");
                assert!(spv.len() > 20);
            }
        }

        // Verify SPD property of Chebyshev polynomial preconditioner for every mu in (0, 2.0]:
        // Starting from z0 = 0, applying Chebyshev recurrence to scalar equation mu * z = 1
        // must yield strictly positive z = q_d(mu) > 0 and smaller error |1 - mu * z| than degree 0.
        let (a0, steps) = chebyshev_poly_coeffs(4, 2.0, 0.05);
        for &mu in &[1e-5_f64, 1e-3, 0.05, 0.2, 0.7, 1.3, 1.95, 2.0] {
            let mut z = a0;
            let mut dz = a0;
            for &(ak, bk) in &steps {
                let res = 1.0 - mu * z;
                dz = bk * dz + ak * res;
                z += dz;
            }
            assert!(z > 0.0, "Chebyshev polynomial must be strictly positive at mu={mu}, got {z}");
            assert!(
                (1.0 - mu * z).abs() < 1.0,
                "Chebyshev spectral error must stay < 1 at mu={mu}, got {}",
                1.0 - mu * z
            );
        }

        assert!(VulkanPcgConfig::default().validate().is_ok());
        assert!(VulkanPcgConfig {
            mixed_inner_tol: 0.0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(VulkanPcgConfig {
            precond: GpuPrecondKind::Polynomial { degree: 64 },
            ..Default::default()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn vulkan_gpu_pcg_solves_3d_poisson_on_local_gpu_when_present() {
        let Ok(gpus) = probe_vulkan_gpus() else {
            eprintln!("Skipping Vulkan GPU test: libvulkan.so.1 not available");
            return;
        };
        if !gpus.iter().any(|g| g.shader_float64) {
            eprintln!("Skipping Vulkan GPU test: no shaderFloat64 GPU present");
            return;
        }
        let solver = VulkanPcgSolver::try_new(None).unwrap();
        let a = poisson_3d_spd(32); // 32,768 DOFs, ~223k nnz
        let rhs = vec![1.0_f64; a.nrows()];
        let mut u_jac = vec![0.0_f64; a.nrows()];
        let rep_jac = solver.solve_csc(&a, &rhs, &mut u_jac, 1e-10, 1000).unwrap();
        eprintln!(
            "Vulkan GPU FP64 Jacobi on '{}' ({} MiB VRAM): dim={} nnz={} iters={} upload={:.2}ms solve={:.2}ms berr={:.2e}",
            rep_jac.device.name,
            rep_jac.device.device_local_vram_bytes / (1024 * 1024),
            rep_jac.dim,
            rep_jac.nnz,
            rep_jac.stats.iterations,
            rep_jac.upload_ms,
            rep_jac.solve_ms,
            rep_jac.backward_error
        );
        assert!(rep_jac.stats.converged);
        assert!(rep_jac.backward_error < 1e-9);

        // Polynomial (Chebyshev degree 3) FP64 GPU preconditioner: strictly fewer PCG iterations!
        let mut u_poly = vec![0.0_f64; a.nrows()];
        let poly_cfg = VulkanPcgConfig {
            precond: GpuPrecondKind::Polynomial { degree: 3 },
            precision: GpuPrecisionMode::Fp64,
            ..Default::default()
        };
        let rep_poly = solver
            .solve_csc_with_config(&a, &rhs, &mut u_poly, 1e-10, 1000, poly_cfg)
            .unwrap();
        let diff_poly = u_jac
            .iter()
            .zip(&u_poly)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "Vulkan GPU FP64 Poly(d=3) on '{}': iters={} (vs Jacobi {}) solve={:.2}ms berr={:.2e} max_diff={:.2e}",
            rep_poly.device.name,
            rep_poly.stats.iterations,
            rep_jac.stats.iterations,
            rep_poly.solve_ms,
            rep_poly.backward_error,
            diff_poly
        );
        assert!(rep_poly.stats.converged);
        assert!(rep_poly.stats.iterations < rep_jac.stats.iterations);
        assert!(rep_poly.backward_error < 1e-9);
        assert!(diff_poly < 1e-7);

        // Mixed-Precision (FP32 GPU inner + FP64 defect correction) to < 1e-12 FP64 accuracy!
        for precond in [GpuPrecondKind::Jacobi, GpuPrecondKind::Polynomial { degree: 3 }] {
            let mut u_mix = vec![0.0_f64; a.nrows()];
            let mix_cfg = VulkanPcgConfig {
                precond,
                precision: GpuPrecisionMode::MixedFp32Fp64,
                mixed_inner_tol: 1e-5,
                max_refinement_iters: 12,
                ..Default::default()
            };
            let rep_mix = solver
                .solve_csc_with_config(&a, &rhs, &mut u_mix, 1e-12, 2000, mix_cfg)
                .unwrap();
            let b_norm: f64 = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut ax = vec![0.0_f64; a.nrows()];
            a.spmv(&u_mix, &mut ax).unwrap();
            let rel_res = rhs
                .iter()
                .zip(&ax)
                .map(|(b, y)| (b - y).powi(2))
                .sum::<f64>()
                .sqrt()
                / b_norm;
            eprintln!(
                "Vulkan GPU MixedFp32Fp64 ({:?}) on '{}': inner_iters={} refinements={} solve={:.2}ms true_rel_res={:.2e} berr={:.2e}",
                precond,
                rep_mix.device.name,
                rep_mix.stats.iterations,
                rep_mix.refinement_iters,
                rep_mix.solve_ms,
                rel_res,
                rep_mix.backward_error
            );
            assert!(rep_mix.stats.converged);
            assert!(rep_mix.refinement_iters >= 2);
            assert!(
                rel_res < 1e-12,
                "Mixed-precision must hit < 1e-12 FP64 accuracy, got {rel_res:.3e}"
            );
            assert!(rep_mix.backward_error < 1e-12);
        }
    }
}
