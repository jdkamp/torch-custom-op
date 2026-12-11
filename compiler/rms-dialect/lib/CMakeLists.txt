add_mlir_dialect_library(MLIRRms
  RmsDialect.cpp
  RmsToLinalg.cpp

  DEPENDS
  MLIRRmsOpsIncGen
  MLIRRmsPassesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSideEffectInterfaces
  MLIRArithDialect
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRTensorDialect
  MLIRPass
  MLIRTransformUtils
)