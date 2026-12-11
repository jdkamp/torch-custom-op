// RUN: rms-opt %s | rms-opt | FileCheck %s

// Round trip: rms.norm is parsed, printed and parsed again unchanged. The file
// is also the example input for ../../mlir/lower.sh.

// CHECK-LABEL: func.func @rmsnorm(
// CHECK:         rms.norm %{{.+}}, %{{.+}} {eps = 9.99999997E-7 : f32} : tensor<8192x4096xf32>, tensor<4096xf32> -> tensor<8192x4096xf32>
func.func @rmsnorm(%x: tensor<8192x4096xf32>, %w: tensor<4096xf32>) -> tensor<8192x4096xf32> attributes {llvm.emit_c_interface} {
  %y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<8192x4096xf32>, tensor<4096xf32> -> tensor<8192x4096xf32>
  return %y : tensor<8192x4096xf32>
}