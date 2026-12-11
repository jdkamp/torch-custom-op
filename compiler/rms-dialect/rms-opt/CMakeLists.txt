add_llvm_executable(rms-opt rms-opt.cpp)

target_link_libraries(rms-opt PRIVATE
  MLIRRms
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRTensorDialect
  MLIROptLib
  MLIRTransforms
)