// RUN: rms-opt %s | rms-opt | FileCheck %s

// Round trip: rms.norm_grad is parsed, printed and parsed again.

// CHECK-LABEL: func.func @norm_grad(
// CHECK:         %{{.+}}, %{{.+}} = rms.norm_grad %{{.+}}, %{{.+}}, %{{.+}} {eps = 9.99999997E-7 : f32} : tensor<4x8xf32>, tensor<4x8xf32>, tensor<8xf32> -> tensor<4x8xf32>, tensor<8xf32>
func.func @norm_grad(%g: tensor<4x8xf32>, %x: tensor<4x8xf32>, %w: tensor<8xf32>) -> (tensor<4x8xf32>, tensor<8xf32>) {
  %gx, %gw = rms.norm_grad %g, %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf32>, tensor<4x8xf32>, tensor<8xf32> -> tensor<4x8xf32>, tensor<8xf32>
  return %gx, %gw : tensor<4x8xf32>, tensor<8xf32>
}