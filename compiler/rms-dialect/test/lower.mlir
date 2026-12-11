// RUN: rms-opt %s --split-input-file --rms-to-linalg | FileCheck %s

// rms.norm on a 2-D tensor becomes a fill, a row-wise sum of squares and an
// elementwise normalize, with the same maps as compiler/mlir/rmsnorm.mlir.

// CHECK-DAG: #[[ID:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[ROW:.+]] = affine_map<(d0, d1) -> (d0)>
// CHECK-DAG: #[[COL:.+]] = affine_map<(d0, d1) -> (d1)>

// CHECK-LABEL: func.func @norm_2d(
// CHECK-SAME:    %[[X:.+]]: tensor<4x8xf32>, %[[W:.+]]: tensor<8xf32>)
// CHECK-DAG:     %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:     %[[N:.+]] = arith.constant 8.000000e+00 : f32
// CHECK:         %[[ACC:.+]] = linalg.fill ins(%[[ZERO]] : f32) outs(%{{.+}} : tensor<4xf32>)
// CHECK:         %[[SS:.+]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID]], #[[ROW]]]
// CHECK-SAME:      iterator_types = ["parallel", "reduction"]
// CHECK-SAME:      ins(%[[X]] : tensor<4x8xf32>) outs(%[[ACC]] : tensor<4xf32>)
// CHECK-SAME:      rms.part = "sumsq"
// CHECK:           arith.mulf
// CHECK:           arith.addf
// CHECK:         %[[Y:.+]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID]], #[[ROW]], #[[COL]], #[[ID]]]
// CHECK-SAME:      iterator_types = ["parallel", "parallel"]
// CHECK-SAME:      ins(%[[X]], %[[SS]], %[[W]] :
// CHECK-SAME:      rms.part = "normalize"
// CHECK:           arith.divf %{{.+}}, %[[N]]
// CHECK:           math.rsqrt
// CHECK:         return %[[Y]]
// CHECK-NOT:     rms.norm
func.func @norm_2d(%x: tensor<4x8xf32>, %w: tensor<8xf32>) -> tensor<4x8xf32> {
  %y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf32>, tensor<8xf32> -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// A 3-D f16 input: "row" means all dimensions except the last one, so the sum
// has shape 2x4, and the constants are created in f32, only the result is truncated
// back to f16.

// CHECK-DAG: #[[ID3:.+]] = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-DAG: #[[ROW3:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-DAG: #[[COL3:.+]] = affine_map<(d0, d1, d2) -> (d2)>

// CHECK-LABEL: func.func @norm_3d_f16(
// CHECK-SAME:    %[[X:.+]]: tensor<2x4x8xf16>, %[[W:.+]]: tensor<8xf16>)
// CHECK-DAG:     %[[ZERO:.+]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG:     %[[N:.+]] = arith.constant 8.000000e+00 : f32
// CHECK:         %[[ACC:.+]] = linalg.fill ins(%[[ZERO]] : f32) outs(%{{.+}} : tensor<2x4xf32>)
// CHECK:         %[[SS:.+]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID3]], #[[ROW3]]]
// CHECK-SAME:      iterator_types = ["parallel", "parallel", "reduction"]
// CHECK-SAME:      ins(%[[X]] : tensor<2x4x8xf16>) outs(%[[ACC]] : tensor<2x4xf32>)
// CHECK:           arith.extf %{{.+}} : f16 to f32
// CHECK:           arith.mulf %{{.+}}, %{{.+}} : f32
// CHECK:           arith.addf %{{.+}}, %{{.+}} : f32
// CHECK:         %[[Y:.+]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID3]], #[[ROW3]], #[[COL3]], #[[ID3]]]
// CHECK-SAME:      iterator_types = ["parallel", "parallel", "parallel"]
// CHECK-SAME:      ins(%[[X]], %[[SS]], %[[W]] : tensor<2x4x8xf16>, tensor<2x4xf32>, tensor<8xf16>)
// CHECK:           arith.divf %{{.+}}, %[[N]] : f32
// CHECK:           math.rsqrt %{{.+}} : f32
// CHECK:           arith.truncf %{{.+}} : f32 to f16
// CHECK:         return %[[Y]] : tensor<2x4x8xf16>
// CHECK-NOT:     rms.norm
func.func @norm_3d_f16(%x: tensor<2x4x8xf16>, %w: tensor<8xf16>) -> tensor<2x4x8xf16> {
  %y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<2x4x8xf16>, tensor<8xf16> -> tensor<2x4x8xf16>
  return %y : tensor<2x4x8xf16>
}

// -----

// bf16 is computed in f32 like f16.
// CHECK:         linalg.fill {{.+}} outs(%{{.+}} : tensor<4xf32>)
// CHECK:         arith.extf %{{.+}} : bf16 to f32
// CHECK:         arith.truncf %{{.+}} : f32 to bf16
func.func @norm_bf16(%x: tensor<4x8xbf16>, %w: tensor<8xbf16>) -> tensor<4x8xbf16> {
  %y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xbf16>, tensor<8xbf16> -> tensor<4x8xbf16>
  return %y : tensor<4x8xbf16>
}