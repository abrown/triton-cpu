// Exports the TritonCPU dialect and passes through the Triton plugin API.
//
// Triton loads this library via `libtriton.passes.plugin.extend_with(...)`
// (passes) and `libtriton.ir.extend_dialects_with(...)` (dialects); see
// python/triton_cpu_backend/__init__.py. Each exported pass becomes a
// `passes.plugin.add_<name>(pm, args)` function on the Python side, where
// `args` is a list of strings parsed as MLIR pass options
// (e.g. `["max-vector-width=256"]`).

#include "cpu/include/Dialect/TritonCPU/IR/Dialect.h"
#include "cpu/include/Dialect/TritonCPU/Transforms/Passes.h"
#include "cpu/include/TritonCPUToLLVM/Passes.h"

#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Tools/PluginUtils.h"

#include "mlir/Conversion/ArmSMEToLLVM/ArmSMEToLLVM.h"
#include "mlir/Conversion/ArmSMEToSCF/ArmSMEToSCF.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Target/LLVMIR/Dialect/ArmSME/ArmSMEToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

#include <iterator>
#include <mutex>

using namespace mlir;
using namespace mlir::triton;

#ifndef TRITON_EXT_VERSION
#define TRITON_EXT_VERSION "0.0.0+dev"
#endif

namespace {

/// Apply `args` (each a `key=value` MLIR pass option) to `pass` and add it to
/// `pm`. Options are parsed by MLIR itself, so this works for any TableGen'd
/// pass without per-pass glue.
void addPassWithOptions(PassManager *pm, std::unique_ptr<Pass> pass,
                        const std::vector<std::string> &args) {
  if (!args.empty()) {
    std::string options;
    for (const auto &arg : args) {
      if (!options.empty())
        options += ' ';
      options += arg;
    }
    auto onError = [&](const llvm::Twine &msg) {
      llvm::errs() << "triton-cpu: invalid options for pass '"
                   << pass->getArgument() << "': " << msg << "\n";
      return failure();
    };
    if (failed(pass->initializeOptions(options, onError)))
      llvm::report_fatal_error("triton-cpu: failed to parse pass options");
  }
  pm->addPass(std::move(pass));
}

/// Register the host target so that `llvm.translate_to_asm` and friends (in
/// libtriton) can lower to native code; libtriton itself only registers the
/// GPU targets. The target's code is already in libtriton (see the note in
/// CMakeLists.txt), so this resolves to, and registers into, libtriton's
/// TargetRegistry. Idempotent.
void initializeHostTargets() {
  static std::once_flag once;
  std::call_once(once, []() {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmParser();
    llvm::InitializeNativeTargetAsmPrinter();
    // Disable LLVM's internal parallelism. Triton kernels produce small LLVM
    // modules where pass-level parallelism is not beneficial, and LLVM's global
    // thread pool is not fork-safe: a forked child inherits the pool's state
    // but not its threads, causing SIGABRT on use or cleanup.
    llvm::parallel::strategy = llvm::hardware_concurrency(1);
  });
}

/// Check that this plugin and libtriton agree on MLIR TypeIDs.
///
/// MLIR resolves the TypeID of op traits from `__PRETTY_FUNCTION__`, whose
/// formatting differs between GCC and Clang for the function-local type it
/// uses (`TypeID::get<Trait>()::Empty`). A plugin built with a different
/// compiler family than libtriton then disagrees with it on, e.g., which ops
/// are terminators, and crashes deep inside the verifier. Detect that here by
/// asking libtriton's registration of `builtin.module` about a trait it is
/// known to have, using *this* library's TypeID for that trait.
bool typeIDsAgreeWithTriton() {
  MLIRContext ctx;
  auto name =
      RegisteredOperationName::lookup(ModuleOp::getOperationName(), &ctx);
  return name && name->hasTrait<OpTrait::IsIsolatedFromAbove>() &&
         name->hasTrait<OpTrait::SymbolTable>();
}

//===----------------------------------------------------------------------===//
// The SME lowering pipeline, exported as a single "pass".
//===----------------------------------------------------------------------===//

/// Lower `tt.dot` to ARM SME microkernels all the way to LLVM. Runs before the
/// generic SCF -> CF lowering: it introduces its own SCF loops and lowers them
/// itself, so re-running `scf-to-cf` afterwards is a no-op.
void buildLowerSMEPipeline(OpPassManager &pm) {
  pm.addPass(cpu::createOutlineDotMicrokernelPass());
  pm.addPass(cpu::createLowerDotMicrokernelToSMEPass());
  pm.addPass(createInlinerPass());
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createConvertArmSMEToSCFPass());
  pm.addPass(createSCFToControlFlowPass());
  pm.nest<triton::FuncOp>().addPass(createConvertArmSMEToLLVMPass());
  pm.addPass(cpu::createConvertVectorToLLVMCPUPass());
  pm.addPass(cpu::createLowerSMEMicrokernelToLLVMPass());
}

void addLowerSME(PassManager *pm, const std::vector<std::string> &) {
  buildLowerSMEPipeline(*pm);
}

void registerLowerSME() {
  static PassPipelineRegistration<> reg(
      "tritoncpu-lower-sme",
      "Lower tt.dot to ARM SME microkernels, down to LLVM",
      [](OpPassManager &pm) { buildLowerSMEPipeline(pm); });
}

//===----------------------------------------------------------------------===//
// Per-pass add/register callbacks.
//===----------------------------------------------------------------------===//

#define TRITON_CPU_PASS(NAME, CREATE)                                          \
  void add_##NAME(PassManager *pm, const std::vector<std::string> &args) {     \
    addPassWithOptions(pm, CREATE(), args);                                    \
  }                                                                            \
  void register_##NAME() {                                                     \
    ::mlir::registerPass(                                                      \
        []() -> std::unique_ptr<::mlir::Pass> { return CREATE(); });           \
  }

// TritonGPU-level transforms.
TRITON_CPU_PASS(accelerate_matmul, cpu::createTritonCPUAccelerateMatmul)
TRITON_CPU_PASS(coalesce, cpu::createTritonCPUCoalesce)
TRITON_CPU_PASS(make_persistent_kernel, cpu::createMakePersistentKernelPass)
TRITON_CPU_PASS(tile_and_fuse, cpu::createTritonCPUTileAndFuse)
// TritonGPU -> LLVM conversion.
TRITON_CPU_PASS(convert_to_llvm, cpu::createConvertTritonCPUToLLVMPass)
TRITON_CPU_PASS(allocate_shared_memory, cpu::createAllocateSharedMemoryPass)
TRITON_CPU_PASS(shared_memory_global_conversion,
                cpu::createSharedMemoryGlobalConversionPass)
TRITON_CPU_PASS(masked_ops_to_llvm, cpu::createConvertMaskedOpsToLLVM)
// Individual SME passes (also usable from `.mlir` tests).
TRITON_CPU_PASS(outline_dot_microkernel, cpu::createOutlineDotMicrokernelPass)
TRITON_CPU_PASS(lower_dot_microkernel_to_sme,
                cpu::createLowerDotMicrokernelToSMEPass)
TRITON_CPU_PASS(lower_sme_microkernel_to_llvm,
                cpu::createLowerSMEMicrokernelToLLVMPass)

#undef TRITON_CPU_PASS

//===----------------------------------------------------------------------===//
// Dialect registration.
//===----------------------------------------------------------------------===//

void registerTritonCPUDialect(DialectRegistry *registry) {
  registry->insert<cpu::TritonCPUDialect>();
  registerArmSMEDialectTranslation(*registry);
}

} // namespace

TRITON_PLUGIN_API plugin::PluginInfo *tritonGetPluginInfo() {
  if (!typeIDsAgreeWithTriton()) {
    llvm::errs()
        << "triton-cpu: this plugin disagrees with libtriton about MLIR "
           "TypeIDs; it was most likely compiled with a different compiler "
           "family (GCC vs. Clang) than libtriton. Rebuild the backend with "
           "the compiler libtriton was built with (Clang, for the official "
           "wheels); see CMakeLists.txt.\n";
    // Triton reports an API-version mismatch as a clean error rather than
    // dereferencing a null result, so hand it a deliberately invalid version.
    static plugin::PluginInfo invalid = {0,
                                         "TritonCPUBackend",
                                         TRITON_EXT_VERSION,
                                         nullptr,
                                         0,
                                         nullptr,
                                         0,
                                         nullptr,
                                         0,
                                         TRITON_VERSION};
    return &invalid;
  }
  initializeHostTargets();

  static plugin::PassInfo passes[] = {
      {"tritoncpu_accelerate_matmul", TRITON_EXT_VERSION, add_accelerate_matmul,
       register_accelerate_matmul},
      {"tritoncpu_coalesce", TRITON_EXT_VERSION, add_coalesce,
       register_coalesce},
      {"tritoncpu_make_persistent_kernel", TRITON_EXT_VERSION,
       add_make_persistent_kernel, register_make_persistent_kernel},
      {"tritoncpu_tile_and_fuse", TRITON_EXT_VERSION, add_tile_and_fuse,
       register_tile_and_fuse},
      {"tritoncpu_to_llvm", TRITON_EXT_VERSION, add_convert_to_llvm,
       register_convert_to_llvm},
      {"tritoncpu_allocate_shared_memory", TRITON_EXT_VERSION,
       add_allocate_shared_memory, register_allocate_shared_memory},
      {"tritoncpu_shared_memory_global_conversion", TRITON_EXT_VERSION,
       add_shared_memory_global_conversion,
       register_shared_memory_global_conversion},
      {"tritoncpu_masked_ops_to_llvm", TRITON_EXT_VERSION,
       add_masked_ops_to_llvm, register_masked_ops_to_llvm},
      {"tritoncpu_outline_dot_microkernel", TRITON_EXT_VERSION,
       add_outline_dot_microkernel, register_outline_dot_microkernel},
      {"tritoncpu_lower_dot_microkernel_to_sme", TRITON_EXT_VERSION,
       add_lower_dot_microkernel_to_sme, register_lower_dot_microkernel_to_sme},
      {"tritoncpu_lower_sme_microkernel_to_llvm", TRITON_EXT_VERSION,
       add_lower_sme_microkernel_to_llvm,
       register_lower_sme_microkernel_to_llvm},
      {"tritoncpu_lower_sme", TRITON_EXT_VERSION, addLowerSME,
       registerLowerSME},
  };

  static plugin::DialectInfo dialects[] = {
      {"TritonCPU", TRITON_EXT_VERSION, registerTritonCPUDialect},
  };

  static plugin::PluginInfo info = {
      TRITON_PLUGIN_API_VERSION,
      "TritonCPUBackend",
      TRITON_EXT_VERSION,
      passes,
      std::size(passes),
      dialects,
      std::size(dialects),
      nullptr,
      0, // numOps
      TRITON_VERSION,
  };
  return &info;
}
