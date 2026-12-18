// RUN: rms-opt %s --split-input-file --verify-diagnostics

// Each case below is an invalid rms.norm. --verify-diagnostics makes the test
// pass only if exactly the expected errors are reported.

func.func @w_wrong_length(%x: tensor<4x8xf32>, %w: tensor<100xf32>) -> tensor<4x8xf32> {
  // expected-error @+1 {{w has 100 elements, but rows of x have 8}}
  %y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf32>, tensor<100xf32> -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

func.func @w_not_1d(%x: tensor<4x8xf32>, %w: tensor<2x8xf32>) -> tensor<4x8xf32> {
  // expected-error @+1 {{w must be 1-D, but has rank 2}}
  %y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf32>, tensor<2x8xf32> -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

func.func @result_wrong_shape(%x: tensor<4x8xf32>, %w: tensor<8xf32>) -> tensor<8x4xf32> {
  // expected-error @+1 {{result type 'tensor<8x4xf32>' must match x type 'tensor<4x8xf32>'}}
  %y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf32>, tensor<8xf32> -> tensor<8x4xf32>
  return %y : tensor<8x4xf32>
}

// -----

func.func @mixed_types(%x: tensor<4x8xf32>, %w: tensor<8xf16>) -> tensor<4x8xf32> {
  // expected-error @+1 {{w has element type 'f16', but x has 'f32'}}
  %y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf32>, tensor<8xf16> -> tensor<4x8xf32>
  return %y : tensor<4x8xf32>
}

// -----

// Rejected by the type constraint in RmsOps.td, not by NormOp::verify().
func.func @int_input(%x: tensor<4x8xi32>, %w: tensor<8xi32>) -> tensor<4x8xi32> {
  // expected-error @+1 {{operand #0 must be ranked tensor of floating-point values}}
  %y = rms.norm %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xi32>, tensor<8xi32> -> tensor<4x8xi32>
  return %y : tensor<4x8xi32>
}

// -----

// The cases below are invalid rms.norm_grad ops.
func.func @grad_w_wrong_length(%g: tensor<4x8xf32>, %x: tensor<4x8xf32>, %w: tensor<100xf32>) {
  // expected-error @+1 {{w has 100 elements, but rows of x have 8}}
  %gx, %gw = rms.norm_grad %g, %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf32>, tensor<4x8xf32>, tensor<100xf32> -> tensor<4x8xf32>, tensor<100xf32>
  return
}

// -----

func.func @grad_g_wrong_shape(%g: tensor<8x4xf32>, %x: tensor<4x8xf32>, %w: tensor<8xf32>) {
  // expected-error @+1 {{g type must have same shape and element type as x}}
  %gx, %gw = rms.norm_grad %g, %x, %w {eps = 1.0e-6 : f32} : tensor<8x4xf32>, tensor<4x8xf32>, tensor<8xf32> -> tensor<4x8xf32>, tensor<8xf32>
  return
}

// -----

func.func @grad_x_wrong_shape(%g: tensor<4x8xf32>, %x: tensor<4x8xf32>, %w: tensor<8xf32>) {
  // expected-error @+1 {{grad_x type must have same shape and element type as x}}
  %gx, %gw = rms.norm_grad %g, %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf32>, tensor<4x8xf32>, tensor<8xf32> -> tensor<8x4xf32>, tensor<8xf32>
  return
}

// -----

func.func @grad_w_wrong_type(%g: tensor<4x8xf32>, %x: tensor<4x8xf32>, %w: tensor<8xf32>) {
  // expected-error @+1 {{grad_w type must have same shape and element type as w}}
  %gx, %gw = rms.norm_grad %g, %x, %w {eps = 1.0e-6 : f32} : tensor<4x8xf32>, tensor<4x8xf32>, tensor<8xf32> -> tensor<4x8xf32>, tensor<8xf16>
  return
}
