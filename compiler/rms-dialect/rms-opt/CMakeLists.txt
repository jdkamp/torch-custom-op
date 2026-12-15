add_llvm_executable(rms-opt rms-opt.cpp)

target_link_libraries(rms-opt PRIVATE
  MLIRRms
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRTensorDialect
  MLIROptLib
  MLIRTransforms
)