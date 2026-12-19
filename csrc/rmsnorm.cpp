#include <Python.h>
#include <ATen/ATen.h>
#include <torch/library.h>

#include <cmath>
#include <tuple>
#include <type_traits>

// Makes the .so importable as rmsnorm._C. The module itself is empty.
extern "C" {
PyObject* PyInit__C(void) {
    static struct PyModuleDef module_def = {
        PyModuleDef_HEAD_INIT, "_C", nullptr, -1, nullptr,
    };
    return PyModule_Create(&module_def);
}
}

// The compiler must not reorder float additions, so it cannot vectorize a plain
// running sum. With this many independent partial sums it can.
static constexpr int64_t kLanes = 32;

// The type the math is done in: f32 for half types and f32, f64 for f64.
template <typename T>
using acc_t = std::conditional_t<std::is_same_v<T, double>, double, float>;

// Adds up f(j) for j in [0, n).
template <typename A, typename F>
inline A sum(int64_t n, F f) {
    A part[kLanes] = {};
    int64_t j = 0;
    // Full blocks: element k of each block goes to partial sum k.
    for (; j + kLanes <= n; j += kLanes) {
        for (int64_t k = 0; k < kLanes; k++) {
            part[k] += f(j + k);
        }
    }
    A total = 0;
    // The rest: the last n % kLanes elements, which do not fill a block.
    for (; j < n; j++) {
        total += f(j);
    }
    // Combine the partial sums.
    for (int64_t k = 0; k < kLanes; k++) {
        total += part[k];
    }
    return total;
}

// y = w * x / sqrt(mean(x^2) + eps), normalized over the last dimension.
template <typename T>
void rmsnorm_fwd(const T* x, const T* w, T* __restrict y, int64_t rows, int64_t n, double eps) {
    using A = acc_t<T>;
    for (int64_t r = 0; r < rows; r++) {
        const T* xr = x + r * n;
        T* __restrict yr = y + r * n;   // The outputs never overlap the inputs

        const A sum_sq = sum<A>(n, [&](int64_t j) { return A(xr[j]) * A(xr[j]); });
        const A inv = A(1) / std::sqrt(sum_sq / A(n) + A(eps));

        for (int64_t j = 0; j < n; j++) {
            yr[j] = static_cast<T>(A(xr[j]) * inv * A(w[j]));
        }
    }
}

// Per row, with inv = 1/rms:
//   grad_x = inv * g * w - x * dot * inv^3 / n, where dot = sum(g * w * x)
//   grad_w = sum over rows of inv * g * x, in double to not lose precision
template <typename T>
void rmsnorm_bwd(const T* g, const T* x, const T* w, T* __restrict gx, double* __restrict gw,
                 int64_t rows, int64_t n, double eps) {
    using A = acc_t<T>;
    for (int64_t r = 0; r < rows; r++) {
        const T* gr = g + r * n;
        const T* xr = x + r * n;
        T* __restrict gxr = gx + r * n; // The outputs never overlap the inputs

        const A sum_sq = sum<A>(n, [&](int64_t j) { return A(xr[j]) * A(xr[j]); });
        const A dot = sum<A>(n, [&](int64_t j) { return A(gr[j]) * A(w[j]) * A(xr[j]); });
        const A inv = A(1) / std::sqrt(sum_sq / A(n) + A(eps));
        const A c = dot * inv * inv * inv / A(n);

        for (int64_t j = 0; j < n; j++) {
            const A xj = A(xr[j]);
            const A ig = inv * A(gr[j]);
            gxr[j] = static_cast<T>(ig * A(w[j]) - xj * c);
            gw[j] += static_cast<double>(ig * xj);
        }
    }
}

at::Tensor rmsnorm_cpu(const at::Tensor& x, const at::Tensor& weight, double eps) {
    TORCH_CHECK(x.device().is_cpu(), "rmsnorm: expected x on CPU, got ", x.device());
    TORCH_CHECK(weight.device().is_cpu(), "rmsnorm: expected weight on CPU, got ", weight.device());
    TORCH_CHECK(x.dim() >= 1, "rmsnorm: x must have at least 1 dimension");
    TORCH_CHECK(weight.dim() == 1, "rmsnorm: weight must be 1-D, got ", weight.dim(), "-D");
    TORCH_CHECK(weight.size(0) == x.size(-1),
                "rmsnorm: weight size ", weight.size(0),
                " does not match the last dimension of x (", x.size(-1), ")");
    TORCH_CHECK(x.dtype() == weight.dtype(),
                "rmsnorm: dtype mismatch, x is ", x.dtype(), " but weight is ", weight.dtype());

    at::Tensor xc = x.contiguous();
    at::Tensor wc = weight.contiguous();
    at::Tensor out = at::empty_like(xc);

    const int64_t n = xc.size(-1);
    const int64_t rows = n == 0 ? 0 : xc.numel() / n;
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, xc.scalar_type(), "rmsnorm", [&] {
        rmsnorm_fwd<scalar_t>(xc.const_data_ptr<scalar_t>(), wc.const_data_ptr<scalar_t>(),
                              out.mutable_data_ptr<scalar_t>(), rows, n, eps);
    });

    return out;
}

std::tuple<at::Tensor, at::Tensor> rmsnorm_backward_cpu (const at::Tensor& grad_out, 
    const at::Tensor& x, const at::Tensor& weight, double eps) {
    TORCH_CHECK(grad_out.device().is_cpu(), "rmsnorm: expected grad_out in CPU, got", grad_out.device());
    TORCH_CHECK(x.device().is_cpu(), "rmsnorm: expected x on CPU, got ", x.device());
    TORCH_CHECK(weight.device().is_cpu(), "rmsnorm: expected weight on CPU, got ", weight.device());
    TORCH_CHECK(x.dtype() == weight.dtype() && x.dtype() == grad_out.dtype(),
            "rmsnorm_backward: dtype mismatch, x is ", x.dtype(),
            ", weight is ", weight.dtype(), ", grad_out is ", grad_out.dtype());
    TORCH_CHECK(weight.dim() == 1, "rmsnorm: weight must be 1-D, got ", weight.dim(), "-D");
    TORCH_CHECK(weight.size(0) == x.size(-1), 
                "rmsnorm: weight size ", weight.size(0),
                " does not match the x shape (", x.sizes(), ")");
    TORCH_CHECK(grad_out.sizes() == x.sizes(),
                "rmsnorm: grad_out size ", grad_out.sizes(),
                " must be same size as last dimension of x  (", x.size(-1), ")");

    at::Tensor grad_outc = grad_out.contiguous();
    at::Tensor xc = x.contiguous();
    at::Tensor weightc = weight.contiguous();
    at::Tensor grad_x = at::empty_like(xc);
    // Every row adds into grad_weight in double precision, so it must start at zero and not lose precision for half types.
    at::Tensor grad_weight = at::zeros_like(weightc, weightc.options().dtype(at::kDouble));

    const int64_t n = xc.size(-1);
    const int64_t rows = n == 0 ? 0 : xc.numel() / n;

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, xc.scalar_type(), "rmsnorm", [&] {
        rmsnorm_bwd<scalar_t>(grad_outc.const_data_ptr<scalar_t>(), xc.const_data_ptr<scalar_t>(),
                              weightc.const_data_ptr<scalar_t>(), grad_x.mutable_data_ptr<scalar_t>(),
                              grad_weight.mutable_data_ptr<double>(), rows, n, eps);
    });

    return {grad_x, grad_weight.to(xc.scalar_type())};
}

// The backward is a separate op so torch.compile can trace it.
TORCH_LIBRARY(rmsnorm, m) {
    m.def("rmsnorm(Tensor x, Tensor weight, float eps) -> Tensor");
    m.def("rmsnorm_backward(Tensor grad_out, Tensor x, Tensor weight, float eps) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(rmsnorm, CPU, m) {
    m.impl("rmsnorm", &rmsnorm_cpu);
    m.impl("rmsnorm_backward", &rmsnorm_backward_cpu);
}
