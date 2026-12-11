# Run mlir-tblgen on RmsOps.td: generates the C++ for the dialect.
add_mlir_dialect(RmsOps rms)

# Run mlir-tblgen on RmsPasses.td: generates the pass base class and registration.
set(LLVM_TARGET_DEFINITIONS RmsPasses.td)
mlir_tablegen(RmsPasses.h.inc --gen-pass-decls -name Rms)
add_public_tablegen_target(MLIRRmsPassesIncGen)
