// A small C ABI, called from Python via `ctypes` on the already-loaded plugin
// library, for the pieces the Triton plugin API does not cover: host queries
// and the integrated assembler (libtriton exposes no assembler, and only its
// GPU targets). Mirrors the `triton_amdgpu_*` C API of the AMD backend.

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/MC/MCAsmBackend.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCObjectWriter.h"
#include "llvm/MC/MCParser/MCAsmParser.h"
#include "llvm/MC/MCParser/MCTargetAsmParser.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#define TRITON_CPU_API extern "C" __attribute__((visibility("default")))

namespace {

/// Return the default target triple, falling back to the process triple when
/// LLVM was configured without one.
std::string defaultTriple() {
  std::string triple = llvm::sys::getDefaultTargetTriple();
  if (triple.empty())
    triple = llvm::sys::getProcessTriple();
  return triple;
}

/// A `+feat,-feat,...` string describing the host CPU, in the form accepted by
/// LLVM's `-mattr`.
std::string hostFeatures() {
  std::string features;
  for (const auto &[name, enabled] : llvm::sys::getHostCPUFeatures()) {
    if (!features.empty())
      features += ",";
    features += (enabled ? "+" : "-") + name.str();
  }
  return features;
}

/// Copy `text` into a malloc'ed buffer the caller frees with
/// `triton_cpu_free`.
char *duplicate(llvm::StringRef text) {
  char *buffer = static_cast<char *>(std::malloc(text.size() + 1));
  if (!buffer)
    return nullptr;
  std::memcpy(buffer, text.data(), text.size());
  buffer[text.size()] = '\0';
  return buffer;
}

int fail(char **error, const std::string &message) {
  if (error)
    *error = duplicate(message);
  return 1;
}

} // namespace

/// The host's default target triple. The returned pointer is valid for the
/// lifetime of the library.
TRITON_CPU_API const char *triton_cpu_host_triple() {
  static const std::string triple = defaultTriple();
  return triple.c_str();
}

/// The host CPU name, as LLVM's `-mcpu` expects it.
TRITON_CPU_API const char *triton_cpu_host_name() {
  static const std::string name = llvm::sys::getHostCPUName().str();
  return name.c_str();
}

/// The host CPU features, as LLVM's `-mattr` expects them.
TRITON_CPU_API const char *triton_cpu_host_features() {
  static const std::string features = hostFeatures();
  return features.c_str();
}

/// Free a buffer returned through an out-parameter of this API.
TRITON_CPU_API void triton_cpu_free(void *buffer) { std::free(buffer); }

/// Assemble `assembly` (of `assemblyLen` bytes) for `triple`/`cpu`/`features`
/// into a relocatable object. On success returns 0 and stores the object in
/// `*object`/`*objectLen`; on failure returns non-zero and stores a message in
/// `*error`. Both buffers are released with `triton_cpu_free`.
TRITON_CPU_API int triton_cpu_assemble(const char *assembly, size_t assemblyLen,
                                       const char *tripleStr, const char *cpu,
                                       const char *features, void **object,
                                       size_t *objectLen, char **error) {
  std::string lookupError;
  llvm::Triple triple(tripleStr);
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(triple, lookupError);
  if (!target)
    return fail(error, "target lookup error: " + lookupError);

  std::string diagnostics;
  llvm::raw_string_ostream diagStream(diagnostics);
  llvm::SourceMgr srcMgr;
  srcMgr.AddNewSourceBuffer(llvm::MemoryBuffer::getMemBuffer(
                                llvm::StringRef(assembly, assemblyLen)),
                            llvm::SMLoc());
  srcMgr.setDiagHandler(
      [](const llvm::SMDiagnostic &diag, void *context) {
        if (diag.getKind() != llvm::SourceMgr::DK_Warning)
          diag.print("triton-cpu",
                     *static_cast<llvm::raw_string_ostream *>(context));
      },
      &diagStream);

  const llvm::MCTargetOptions mcOptions;
  std::unique_ptr<llvm::MCRegisterInfo> mri(target->createMCRegInfo(triple));
  if (!mri)
    return fail(error, "assembler initialization error: MCRegisterInfo");
  std::unique_ptr<llvm::MCAsmInfo> mai(
      target->createMCAsmInfo(*mri, triple, mcOptions));
  if (!mai)
    return fail(error, "assembler initialization error: MCAsmInfo");
  std::unique_ptr<llvm::MCSubtargetInfo> sti(
      target->createMCSubtargetInfo(triple, cpu, features));
  if (!sti)
    return fail(error, "assembler initialization error: MCSubtargetInfo");

  llvm::MCContext ctx(triple, *mai, *mri, *sti, &srcMgr);
  std::unique_ptr<llvm::MCObjectFileInfo> mofi(target->createMCObjectFileInfo(
      ctx, /*PIC=*/true, /*LargeCodeModel=*/false));
  ctx.setObjectFileInfo(mofi.get());

  llvm::SmallString<128> cwd;
  if (!llvm::sys::fs::current_path(cwd))
    ctx.setCompilationDir(cwd);

  llvm::SmallVector<char, 0> result;
  llvm::raw_svector_ostream svos(result);

  std::unique_ptr<llvm::MCInstrInfo> mcii(target->createMCInstrInfo());
  std::unique_ptr<llvm::MCCodeEmitter> ce(
      target->createMCCodeEmitter(*mcii, ctx));
  std::unique_ptr<llvm::MCAsmBackend> mab(
      target->createMCAsmBackend(*sti, *mri, mcOptions));
  if (!ce || !mab)
    return fail(error, "assembler initialization error: code emitter");
  std::unique_ptr<llvm::MCObjectWriter> ow(mab->createObjectWriter(svos));
  std::unique_ptr<llvm::MCStreamer> mcStreamer(target->createMCObjectStreamer(
      triple, ctx, std::move(mab), std::move(ow), std::move(ce), *sti));

  std::unique_ptr<llvm::MCAsmParser> parser(
      llvm::createMCAsmParser(srcMgr, ctx, *mcStreamer, *mai));
  std::unique_ptr<llvm::MCTargetAsmParser> tap(
      target->createMCAsmParser(*sti, *parser, *mcii));
  if (!tap)
    return fail(error, "assembler initialization error: target parser");

  parser->setTargetParser(*tap);
  if (parser->Run(/*NoInitialTextSection=*/false))
    return fail(error, "assembly failed:\n" + diagStream.str());

  void *buffer = std::malloc(result.size());
  if (!buffer)
    return fail(error, "out of memory");
  std::memcpy(buffer, result.data(), result.size());
  *object = buffer;
  *objectLen = result.size();
  return 0;
}
