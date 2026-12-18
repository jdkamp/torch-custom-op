// RUN: rms-opt %s --split-input-file --rms-to-linalg | FileCheck %s

// rms.norm_grad becomes two row sums, one op that computes both gradients and
// a final rounding of grad_w, which is summed in f64.

// CHECK-DAG: #[[ID:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[ROW:.+]] = affine_map<(d0, d1) -> (d0)>
// CHECK-DAG: #[[COL:.+]] = affine_map<(d0, d1) -> (d1)>

// CHECK-LABEL: func.func @grad_2d(
// CHECK-SAME:    %[[G:.+]]: tensor<4x8xf32>, %[[X:.+]]: tensor<4x8xf32>, %[[W:.+]]: tensor<8xf32>)
// CHECK:         %[[SS:.+]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID]], #[[ROW]]]
// CHECK-SAME:      iterator_types = ["parallel", "reduction"]
// CHECK-SAME:      ins(%[[X]] :
// CHECK-SAME:      rms.part = "sumsq"
// CHECK:         %[[DOT:.+]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID]], #[[ID]], #[[COL]], #[[ROW]]]
// CHECK-SAME:      iterator_types = ["parallel", "reduction"]
// CHECK-SAME:      ins(%[[G]], %[[X]], %[[W]] :
// CHECK-SAME:      rms.part = "dot"
// CHECK:         %[[GRADS:.+]]:2 = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID]], #[[ID]], #[[COL]], #[[ROW]], #[[ROW]], #[[ID]], #[[COL]]]
// CHECK-SAME:      iterator_types = ["reduction", "parallel"]
// CHECK-SAME:      ins(%[[G]], %[[X]], %[[W]], %[[SS]], %[[DOT]] :
// CHECK-SAME:      outs(%{{.+}}, %{{.+}} : tensor<4x8xf32>, tensor<8xf64>)
// CHECK-SAME:      rms.part = "grads"
// CHECK:         %[[GW:.+]] = linalg.generic
// CHECK-SAME:      ins(%[[GRADS]]#1 : tensor<8xf64>)
// CHECK-SAME:      rms.part = "round"
// CHECK:           arith.truncf %{{.+}} : f64 to f32
// CHECK:         return %[[GRADS]]#0, %[[GW]]
func.func @grad_2d(%g: tensor<4x8xf32>, %x: tensor<4x8xf32>, %w: tensor<8xf32>) -> (tensor<4x8xf32>, tensor<8xf32>) {
  %gx, %gw = rms.norm_grad %g, %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf32>, tensor<4x8xf32>, tensor<8xf32> -> tensor<4x8xf32>, tensor<8xf32>
  return %gx, %gw : tensor<4x8xf32>, tensor<8xf32>
}

// -----

// 3-D f16: grad_w is summed over all dimensions except the last one, and the
// row sums are computed in f32.

// CHECK-LABEL: func.func @grad_3d_f16(
// CHECK:         rms.part = "sumsq"
// CHECK:           arith.extf %{{.+}} : f16 to f32
// CHECK:         iterator_types = ["reduction", "reduction", "parallel"]
// CHECK-SAME:      outs(%{{.+}}, %{{.+}} : tensor<2x4x8xf16>, tensor<8xf64>)
// CHECK:           arith.truncf %{{.+}} : f32 to f16
// CHECK:           arith.truncf %{{.+}} : f64 to f16
func.func @grad_3d_f16(%g: tensor<2x4x8xf16>, %x: tensor<2x4x8xf16>, %w: tensor<8xf16>) -> (tensor<2x4x8xf16>, tensor<8xf16>) {
  %gx, %gw = rms.norm_grad %g, %x, %w {eps = 1.0e-6 : f32} : tensor<2x4x8xf16>, tensor<2x4x8xf16>, tensor<8xf16> -> tensor<2x4x8xf16>, tensor<8xf16>
  return %gx, %gw : tensor<2x4x8xf16>, tensor<8xf16>
}

// -----

// f64 is already as wide as the sum, so nothing is rounded.

// CHECK-LABEL: func.func @grad_f64(
// CHECK:         %[[GRADS:.+]]:2 = linalg.generic {{.+}}rms.part = "grads"
// CHECK-NOT:     rms.part = "round"
// CHECK:         return %[[GRADS]]#0, %[[GRADS]]#1
func.func @grad_f64(%g: tensor<4x8xf64>, %x: tensor<4x8xf64>, %w: tensor<8xf64>) -> (tensor<4x8xf64>, tensor<8xf64>) {
  %gx, %gw = rms.norm_grad %g, %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf64>, tensor<4x8xf64>, tensor<8xf64> -> tensor<4x8xf64>, tensor<8xf64>
  return %gx, %gw : tensor<4x8xf64>, tensor<8xf64>
}
