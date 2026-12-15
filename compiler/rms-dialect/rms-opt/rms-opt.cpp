// rms-opt: mlir-opt with the rms dialect added.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

#include "Rms/RmsDialect.h"
#include "Rms/RmsPasses.h"

int main(int argc, char **argv) {
  // Generic passes such as --canonicalize and --cse.
  mlir::registerTransformsPasses();
  // Our own passes, such as --rms-to-linalg.
  mlir::rms::registerRmsPasses();

  // The dialects rms-opt can parse: ours, the ones its lowering produces, and
  // bufferization/memref for inputs that write into a destination argument
  // (see ../../mlir/torch_op.py).
  mlir::DialectRegistry registry;
  registry.insert<mlir::rms::RmsDialect, mlir::arith::ArithDialect,
                  mlir::bufferization::BufferizationDialect,
                  mlir::func::FuncDialect, mlir::linalg::LinalgDialect,
                  mlir::math::MathDialect, mlir::memref::MemRefDialect,
                  mlir::tensor::TensorDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "rms optimizer driver\n", registry));
}