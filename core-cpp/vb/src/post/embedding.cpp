#include "vb/post.h"

#include <cmath>

namespace vb {

bool embedding_shape_ok(const TensorView& out, int dim, std::string& err) {
    const bool shape = out.dims.size() == 2 &&
        ((out.dims[0] == 1 && out.dims[1] == dim) || (out.dims[0] == dim && out.dims[1] == 1));
    if (out.data && out.dtype == 0 && shape && out.count == static_cast<size_t>(dim)) return true;
    err = "stage2 embedding output must be float32 [1," + std::to_string(dim) + "]";
    return false;
}

bool embedding_from(const TensorView& out, int dim, bool l2, std::vector<float>& vec,
                    std::string& err) {
    if (!embedding_shape_ok(out, dim, err)) return false;
    double sum = 0;
    for (int i = 0; i < dim; ++i) sum += static_cast<double>(out.data[i]) * out.data[i];
    const double norm = std::sqrt(sum);
    if (!std::isfinite(norm) || (l2 && norm < 1e-8)) {
        err = "stage2 embedding is non-finite or has zero norm";
        return false;
    }
    vec.assign(out.data, out.data + dim);
    if (!l2) return true;
    for (float& v : vec) {
        v = static_cast<float>(v / norm);
        if (!std::isfinite(v)) { err = "stage2 embedding is non-finite after scaling"; return false; }
    }
    return true;
}

}  // namespace vb
