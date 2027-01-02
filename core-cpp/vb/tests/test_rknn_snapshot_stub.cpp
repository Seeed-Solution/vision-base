// Host-only contract test for the RKNN source snapshot path.  It links the
// production Hybrid implementation against small RKNN/RGA fakes, so no NPU or
// RGA device is required.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <cerrno>
#include <cstdarg>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "hybrid_rga_rknn.h"
#include "rga/im2d.h"
#include "rknn_api.h"
#include "rknn_stage2.h"
#include "vb/backend.h"
#include "vb/decoder.h"

namespace {
struct FakeMem { rknn_tensor_mem mem{}; std::vector<uint8_t> bytes; };
std::map<int, FakeMem*> by_fd;
int next_fd = 100;
int create_calls = 0, destroy_calls = 0;
std::vector<uint32_t> create_sizes;
std::vector<int> destroyed_fds;
std::vector<int> alloc_fds;
std::vector<int> close_fds;
bool alloc_fail = false, rga_fail = false, sync_fail = false, sync_to_fail = false;
int sync_from_fail_on_call = 0, sync_from_calls = 0;
int sync_to_calls = 0;
int rga_fail_on_call = 0;
int fake_in_w = 32, fake_in_h = 32, fake_in_w_stride = 32;
int inject_dmabuf_start_errno = 0, inject_dmabuf_end_errno = 0;
int inject_fstat_fd = -1, inject_fstat_errno = 0, inject_fstat_hits = 0;
rga_buffer_t last_src{}, last_dst{};
std::vector<rga_buffer_t> rga_calls;
// Event codes: 1=improcess, 2=rknn_sync(FROM), 3=rknn_run, 4=rknn_sync(TO),
//              5=DMA_BUF_SYNC(START|READ), 6=DMA_BUF_SYNC(END|READ)
std::vector<int> stage2_events;
std::vector<rknn_mem_sync_mode> sync_modes;
std::vector<uint8_t> captured_input;
rknn_tensor_mem* last_io_mem = nullptr;
struct RgaRectCall { im_rect src{}, dst{}; };
std::vector<RgaRectCall> rga_rect_calls;

void reset_faults() {
    alloc_fail = rga_fail = sync_fail = sync_to_fail = false;
    sync_from_fail_on_call = sync_from_calls = sync_to_calls = 0;
    inject_dmabuf_start_errno = inject_dmabuf_end_errno = 0;
    inject_fstat_fd = -1; inject_fstat_errno = inject_fstat_hits = 0;
}
void reset_trace() {
    rga_calls.clear(); rga_rect_calls.clear();
    stage2_events.clear(); sync_modes.clear(); captured_input.clear();
    sync_from_calls = sync_to_calls = 0;
}
}  // namespace

extern "C" int __real_open(const char*, int, ...);
extern "C" int __real_ioctl(int, unsigned long, ...);
extern "C" int __real_close(int);
extern "C" int __real_fstat(int, struct stat*);
extern "C" int __wrap_open(const char* path, int flags, ...) {
    if (std::strcmp(path, "/dev/dma_heap/system") == 0) return 700;
    return __real_open(path, flags);
}
extern "C" int __wrap_close(int fd) {
    close_fds.push_back(fd);
    return fd == 700 ? 0 : __real_close(fd);
}
extern "C" int __wrap_fstat(int fd, struct stat* st) {
    if (inject_fstat_fd >= 0 && fd == inject_fstat_fd && inject_fstat_errno != 0) {
        ++inject_fstat_hits;
        errno = inject_fstat_errno;
        return -1;
    }
    return __real_fstat(fd, st);
}
extern "C" int __wrap_ioctl(int fd, unsigned long request, ...) {
    va_list ap; va_start(ap, request); void* arg = va_arg(ap, void*); va_end(ap);
    if (fd == 700 && request == DMA_HEAP_IOCTL_ALLOC) {
        auto* a = static_cast<dma_heap_allocation_data*>(arg);
        auto* f = new FakeMem; f->bytes.assign(a->len, 0xaa);
        f->mem.virt_addr = f->bytes.data(); f->mem.fd = next_fd++; f->mem.size = a->len;
        by_fd[f->mem.fd] = f; alloc_fds.push_back(f->mem.fd); a->fd = f->mem.fd; return 0;
    }
    if (request == DMA_BUF_IOCTL_SYNC) {
        const auto* s = static_cast<const dma_buf_sync*>(arg);
        if (s->flags == (DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ)) {
            stage2_events.push_back(5);
            if (inject_dmabuf_start_errno != 0) { errno = inject_dmabuf_start_errno; return -1; }
            return 0;
        }
        if (s->flags == (DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ)) {
            stage2_events.push_back(6);
            if (inject_dmabuf_end_errno != 0) { errno = inject_dmabuf_end_errno; return -1; }
            return 0;
        }
        errno = EINVAL;
        return -1;
    }
    return __real_ioctl(fd, request, arg);
}

extern "C" {
int rknn_init(rknn_context* c, void*, uint32_t, uint32_t, rknn_init_extend*) {
    *c = 1; return RKNN_SUCC;
}
int rknn_destroy(rknn_context) { return RKNN_SUCC; }
int rknn_dup_context(rknn_context*, rknn_context* out) { *out = 2; return RKNN_SUCC; }
int rknn_set_core_mask(rknn_context, rknn_core_mask) { return RKNN_SUCC; }
int rknn_query(rknn_context, rknn_query_cmd cmd, void* out, uint32_t) {
    if (cmd == RKNN_QUERY_SDK_VERSION) {
        auto* v = static_cast<rknn_sdk_version*>(out);
        std::strcpy(v->api_version, "fake"); std::strcpy(v->drv_version, "fake");
    } else if (cmd == RKNN_QUERY_IN_OUT_NUM) {
        auto* n = static_cast<rknn_input_output_num*>(out); n->n_input = 1; n->n_output = 1;
    } else if (cmd == RKNN_QUERY_OUTPUT_ATTR || cmd == RKNN_QUERY_NATIVE_OUTPUT_ATTR) {
        auto* a = static_cast<rknn_tensor_attr*>(out); a->index = 0; a->n_dims = 2;
        a->dims[0] = 1; a->dims[1] = 1; a->n_elems = 1; a->size = 4;
        a->size_with_stride = 4; a->type = RKNN_TENSOR_FLOAT32;
        a->fmt = RKNN_TENSOR_NHWC; a->w_stride = 1; a->h_stride = 1;
    } else {
        auto* a = static_cast<rknn_tensor_attr*>(out);
        a->index = 0; a->n_dims = 4; a->dims[0] = 1;
        a->dims[1] = static_cast<uint32_t>(fake_in_h);
        a->dims[2] = static_cast<uint32_t>(fake_in_w);
        a->dims[3] = 3; a->fmt = RKNN_TENSOR_NHWC;
        a->n_elems = static_cast<uint32_t>(fake_in_w * fake_in_h * 3);
        a->size = a->n_elems;
        a->size_with_stride = static_cast<uint32_t>(fake_in_w_stride * fake_in_h * 3);
        a->w_stride = static_cast<uint32_t>(fake_in_w_stride);
        a->h_stride = static_cast<uint32_t>(fake_in_h);
    }
    return RKNN_SUCC;
}
int rknn_set_io_mem(rknn_context, rknn_tensor_mem* m, rknn_tensor_attr* a) {
    if (a && a->index == 0) last_io_mem = m;
    return RKNN_SUCC;
}
rknn_tensor_mem* rknn_create_mem(rknn_context, uint32_t size) {
    ++create_calls;
    create_sizes.push_back(size);
    if (alloc_fail) return nullptr;
    auto* f = new FakeMem;
    f->bytes.assign(size, 0xaa);
    f->mem.virt_addr = f->bytes.data(); f->mem.fd = next_fd++; f->mem.size = size;
    by_fd[f->mem.fd] = f;
    return &f->mem;
}
int rknn_destroy_mem(rknn_context, rknn_tensor_mem* m) {
    if (!m) return RKNN_SUCC;
    ++destroy_calls; destroyed_fds.push_back(m->fd);
    auto it = by_fd.find(m->fd);
    if (it != by_fd.end()) { delete it->second; by_fd.erase(it); }
    return RKNN_SUCC;
}
int rknn_mem_sync(rknn_context, rknn_tensor_mem*, rknn_mem_sync_mode mode) {
    sync_modes.push_back(mode);
    if (mode == RKNN_MEMORY_SYNC_TO_DEVICE) {
        stage2_events.push_back(4);
        ++sync_to_calls;
        if (sync_to_fail) return -78;
    }
    if (mode == RKNN_MEMORY_SYNC_FROM_DEVICE) {
        stage2_events.push_back(2);
        ++sync_from_calls;
        if (sync_fail || (sync_from_fail_on_call > 0 && sync_from_calls == sync_from_fail_on_call)) return -77;
    }
    return RKNN_SUCC;
}
int rknn_run(rknn_context, rknn_run_extend*) {
    stage2_events.push_back(3);
    if (last_io_mem && last_io_mem->virt_addr && last_io_mem->size) {
        const auto* p = static_cast<const uint8_t*>(last_io_mem->virt_addr);
        captured_input.assign(p, p + last_io_mem->size);
    }
    return RKNN_SUCC;
}
int rknn_outputs_get(rknn_context, uint32_t, rknn_output[], rknn_output_extend*) { return RKNN_SUCC; }
int rknn_outputs_release(rknn_context, uint32_t, rknn_output[]) { return RKNN_SUCC; }
}

rga_buffer_t wrapbuffer_fd_t(int fd, int width, int height, int wstride,
                             int hstride, int format) {
    rga_buffer_t b{}; b.fd = fd; b.width = width; b.height = height;
    b.wstride = wstride; b.hstride = hstride; b.format = format; return b;
}
const char* imStrError_t(IM_STATUS) { return "fake RGA"; }
IM_STATUS improcess(rga_buffer_t src, rga_buffer_t dst, rga_buffer_t,
                    im_rect src_rect, im_rect dst_rect, im_rect, int, int*, im_opt_t*, int) {
    stage2_events.push_back(1);
    last_src = src; last_dst = dst; rga_calls.push_back(dst);
    rga_rect_calls.push_back({src_rect, dst_rect});
    const int call_no = static_cast<int>(rga_calls.size());
    if (rga_fail || (rga_fail_on_call > 0 && call_no == rga_fail_on_call))
        return IM_STATUS_INVALID_PARAM;
    auto it = by_fd.find(dst.fd); if (it == by_fd.end()) return IM_STATUS_INVALID_PARAM;
    auto& b = it->second->bytes;
    for (int y = 0; y < dst.height; ++y)
        for (int x = 0; x < dst.width; ++x) {
            const size_t p = static_cast<size_t>(y) * dst.wstride * 3u + static_cast<size_t>(x) * 3u;
            b[p] = 10; b[p + 1] = 20; b[p + 2] = 30;
        }
    return IM_STATUS_SUCCESS;
}

namespace vb::rknn_detail {
std::string sha256_hex(const void*, size_t) { return std::string(64, '0'); }
}

namespace {
int make_temp_nv12_fd(const std::vector<uint8_t>& data) {
    char path[] = "/tmp/vb_nv12_stub_XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    unlink(path);
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = write(fd, data.data() + off, data.size() - off);
        assert(n > 0);
        off += static_cast<size_t>(n);
    }
    return fd;
}

std::vector<uint8_t> make_striped_nv12(int w, int h, int stride, int hstride) {
    std::vector<uint8_t> buf(static_cast<size_t>(stride) * (hstride + hstride / 2), 0x55);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            buf[static_cast<size_t>(y) * stride + x] = static_cast<uint8_t>(24 + ((x * 3 + y * 5) % 200));
    uint8_t* uv = buf.data() + static_cast<size_t>(stride) * hstride;
    for (int y = 0; y < h / 2; ++y)
        for (int x = 0; x < w; x += 2) {
            const int band = (x / 16 + y / 8) % 4;
            uv[static_cast<size_t>(y) * stride + x] = static_cast<uint8_t>(band == 0 ? 80 : band == 1 ? 190 : 128);
            uv[static_cast<size_t>(y) * stride + x + 1] = static_cast<uint8_t>(band == 2 ? 200 : band == 3 ? 64 : 128);
        }
    return buf;
}

void fill_nv12_solid(std::vector<uint8_t>& buf, int w, int h, int stride, int hstride,
                     uint8_t yv, uint8_t uv, uint8_t vv) {
    for (int y = 0; y < h; ++y)
        std::memset(buf.data() + static_cast<size_t>(y) * stride, yv, static_cast<size_t>(w));
    uint8_t* uvp = buf.data() + static_cast<size_t>(stride) * hstride;
    for (int y = 0; y < h / 2; ++y)
        for (int x = 0; x < w; x += 2) {
            uvp[static_cast<size_t>(y) * stride + x] = uv;
            uvp[static_cast<size_t>(y) * stride + x + 1] = vv;
        }
}

void ref_bt601_sample(const std::vector<uint8_t>& nv12, int stride, int hstride,
                      int px, int py, float out[3]) {
    const float y = static_cast<float>(nv12[static_cast<size_t>(py) * stride + px]) - 16.0f;
    const size_t uv_off = static_cast<size_t>(stride) * hstride +
                          static_cast<size_t>(py / 2) * stride + static_cast<size_t>(px & ~1);
    const float u = static_cast<float>(nv12[uv_off]) - 128.0f;
    const float v = static_cast<float>(nv12[uv_off + 1]) - 128.0f;
    out[0] = std::clamp(1.16438356f * y + 1.59602678f * v, 0.0f, 255.0f);
    out[1] = std::clamp(1.16438356f * y - 0.39176229f * u - 0.81296765f * v, 0.0f, 255.0f);
    out[2] = std::clamp(1.16438356f * y + 2.01723214f * u, 0.0f, 255.0f);
}

void verify_crop_pixels(const std::vector<uint8_t>& nv12, int stride, int hstride,
                        int x0, int y0, int cw, int ch,
                        int in_w, int in_h, int in_stride, bool bgr) {
    assert(captured_input.size() >= static_cast<size_t>(in_stride) * in_h * 3u);
    for (int y = 0; y < in_h; ++y) {
        const float fy = (y + 0.5f) * ch / in_h - 0.5f;
        const int sy0 = std::clamp(static_cast<int>(std::floor(fy)), 0, ch - 1);
        const int sy1 = std::min(sy0 + 1, ch - 1);
        const float ay = std::clamp(fy - sy0, 0.0f, 1.0f);
        for (int x = 0; x < in_w; ++x) {
            const float fx = (x + 0.5f) * cw / in_w - 0.5f;
            const int sx0 = std::clamp(static_cast<int>(std::floor(fx)), 0, cw - 1);
            const int sx1 = std::min(sx0 + 1, cw - 1);
            const float ax = std::clamp(fx - sx0, 0.0f, 1.0f);
            float p00[3], p01[3], p10[3], p11[3];
            ref_bt601_sample(nv12, stride, hstride, x0 + sx0, y0 + sy0, p00);
            ref_bt601_sample(nv12, stride, hstride, x0 + sx1, y0 + sy0, p01);
            ref_bt601_sample(nv12, stride, hstride, x0 + sx0, y0 + sy1, p10);
            ref_bt601_sample(nv12, stride, hstride, x0 + sx1, y0 + sy1, p11);
            const uint8_t* got = captured_input.data() + static_cast<size_t>(y) * in_stride * 3u + x * 3u;
            for (int c = 0; c < 3; ++c) {
                const float top = p00[c] + (p01[c] - p00[c]) * ax;
                const float bot = p10[c] + (p11[c] - p10[c]) * ax;
                const int exp_v = std::clamp(static_cast<int>(std::lround(top + (bot - top) * ay)), 0, 255);
                const int got_v = got[bgr ? (2 - c) : c];
                assert(std::abs(got_v - exp_v) <= 1);
            }
        }
    }
}
}  // namespace

int main() {
    const char* model = "/tmp/rknn_snapshot_fake_model.bin";
    { std::FILE* f = std::fopen(model, "wb"); std::fputs("x", f); std::fclose(f); }
    std::string err;
    auto h = vb::RknnHybrid::create(model, 1, err);
    assert(h && err.empty());
    vb::FrameBuf f; f.mem = vb::Mem::DmaBuf; f.fmt = vb::PixFmt::NV12;
    f.dmabuf_fd = 42; f.w = f.full_w = 1920; f.h = f.full_h = 1080;
    f.stride = 1984; f.hstride = 1088;
    std::vector<uint8_t> rgb; int w = 0, height = 0;
    assert(h->copy_snapshot_rgb(f, rgb, w, height, err));
    assert(w == 1920 && height == 1080 && rgb.size() == size_t(w) * height * 3);
    assert(last_src.width == 1920 && last_src.height == 1080 && last_src.wstride == 1984 && last_src.hstride == 1088);
    assert(last_dst.width == 1920 && last_dst.height == 1080 && last_dst.wstride == 1920);
    for (size_t i = 0; i < rgb.size(); i += 3) assert(rgb[i] == 10 && rgb[i + 1] == 20 && rgb[i + 2] == 30);
    const int alloc_after_success = create_calls;

    // Same geometry reuses scratch; a larger geometry grows it once and the
    // grown allocation is reused when returning to the original size.
    const int snapshot_creates_before_reuse = create_calls;
    reset_faults();
    assert(h->copy_snapshot_rgb(f, rgb, w, height, err));
    assert(create_calls == snapshot_creates_before_reuse);
    f.w = f.full_w = 1936; f.stride = 1984;
    assert(h->copy_snapshot_rgb(f, rgb, w, height, err));
    assert(create_calls == snapshot_creates_before_reuse + 1);
    const int grown_snapshot_fd = last_dst.fd;
    // Returning to a smaller width changes the required pixel pitch, so the
    // implementation allocates a matching scratch descriptor; that new
    // descriptor is then reused on the next same-size snapshot.
    f.w = f.full_w = 1920; f.stride = 1984;
    assert(h->copy_snapshot_rgb(f, rgb, w, height, err));
    assert(create_calls == snapshot_creates_before_reuse + 2);
    assert(last_dst.fd != grown_snapshot_fd);
    const int returned_snapshot_fd = last_dst.fd;
    assert(h->copy_snapshot_rgb(f, rgb, w, height, err));
    assert(create_calls == snapshot_creates_before_reuse + 2);
    assert(last_dst.fd == returned_snapshot_fd);

    f.full_w = 1918; rgb.assign(3, 9); w = height = 9;
    assert(!h->copy_snapshot_rgb(f, rgb, w, height, err) && rgb.empty() && w == 0 && height == 0);
    f.w = f.full_w = 1936; f.stride = 1984;
    alloc_fail = true; assert(!h->copy_snapshot_rgb(f, rgb, w, height, err) && rgb.empty());
    const int alloc_count_after_failure = create_calls;
    f.w = f.full_w = 1920;
    reset_faults(); rga_fail = true; assert(!h->copy_snapshot_rgb(f, rgb, w, height, err) && rgb.empty());
    reset_faults(); sync_fail = true; assert(!h->copy_snapshot_rgb(f, rgb, w, height, err) && rgb.empty());
    reset_faults();
    f.w = f.full_w = 8192; f.h = f.full_h = 8192; f.stride = 8192; f.hstride = 8192;
    assert(!h->copy_snapshot_rgb(f, rgb, w, height, err) && create_calls == alloc_count_after_failure);
    assert(create_calls == alloc_after_success + 3);
    // The input source DMA-BUF is borrowed and must never be destroyed by the
    // hybrid context.
    assert(std::find(destroyed_fds.begin(), destroyed_fds.end(), 42) == destroyed_fds.end());

    // Stage2's two-pass path must describe the intermediate in pixel units:
    // crop width 1862 => pass_w=117, aligned pixel pitch=128 (in_w=68 stays on RGA3).
    fake_in_w = 68; fake_in_h = 32; fake_in_w_stride = 68;
    vb::Stage2Spec spec; spec.model_path = model; spec.in_w = 68; spec.in_h = 32;
    auto model_obj = vb::load_rknn_stage2_model(spec, 1, err);
    if (!model_obj) { std::fprintf(stderr, "stage2 model fake failed: %s\n", err.c_str()); return 2; }
    err.clear();
    auto stage2 = vb::make_rknn_stage2_context(model_obj, spec, err);
    if (!stage2) { std::fprintf(stderr, "stage2 context fake failed: %s\n", err.c_str()); return 3; }
    f.w = f.full_w = 1920; f.h = f.full_h = 1080; f.stride = 1984; f.hstride = 1088;
    vb::CropReq crop{0.0f, 0.0f, 0.97f, 0.9f, 1}; vb::TensorView out;
    reset_trace(); reset_faults();
    assert(stage2->infer_crops(f, &crop, 1, &out, err) == 0);
    assert(rga_calls.size() == 2 && rga_calls[0].width == 117 &&
           rga_calls[0].height == 61 && rga_calls[0].wstride == 128);
    assert(last_src.width == 117 && last_src.height == 61);
    assert(rga_rect_calls.size() == 2);
    assert(rga_rect_calls[0].src.x == 0 && rga_rect_calls[0].src.y == 0 &&
           rga_rect_calls[0].src.width == 1864 && rga_rect_calls[0].src.height == 972);
    assert(rga_rect_calls[0].dst.width == 117 && rga_rect_calls[0].dst.height == 61);
    assert(rga_rect_calls[1].src.width == 117 && rga_rect_calls[1].src.height == 61);
    assert(rga_rect_calls[1].dst.width == 68 && rga_rect_calls[1].dst.height == 32);
    assert((stage2_events == std::vector<int>{1, 1, 2, 3}));

    // Two valid crops each require their own device-to-CPU barrier before NN.
    vb::CropReq crops[2] = {crop, vb::CropReq{0.02f, 0.02f, 0.95f, 0.85f, 2}};
    rga_calls.clear(); rga_rect_calls.clear(); stage2_events.clear(); reset_faults();
    vb::TensorView outs[2];
    assert(stage2->infer_crops(f, crops, 2, outs, err) == 0);
    assert((stage2_events == std::vector<int>{1, 1, 2, 3, 1, 1, 2, 3}));
    assert(rga_calls.size() == 4 && outs[0].data != nullptr && outs[1].data != nullptr);

    // A barrier failure on the second crop preserves the first RUN but makes
    // the full output array unusable and prevents the second RUN.
    rga_calls.clear(); rga_rect_calls.clear(); stage2_events.clear(); reset_faults();
    sync_from_fail_on_call = 2;
    outs[0] = vb::TensorView{}; outs[1] = vb::TensorView{};
    assert(stage2->infer_crops(f, crops, 2, outs, err) < 0);
    assert((stage2_events == std::vector<int>{1, 1, 2, 3, 1, 1, 2}));
    assert(outs[0].data == nullptr && outs[0].count == 0);
    assert(outs[1].data == nullptr && outs[1].count == 0);
    reset_faults();

    // A temporary DMA-BUF must be closed when either RGA pass fails.
    auto closed_temp_count = [&]() {
        size_t count = 0;
        for (int fd : close_fds)
            if (std::find(alloc_fds.begin(), alloc_fds.end(), fd) != alloc_fds.end()) ++count;
        return count;
    };
    const size_t closed_before = closed_temp_count();
    rga_calls.clear(); rga_rect_calls.clear(); reset_faults(); rga_fail_on_call = 1;
    assert(stage2->infer_crops(f, &crop, 1, &out, err) < 0);
    assert(rga_calls.size() == 1);
    assert(closed_temp_count() == closed_before + 1);
    assert(std::find(alloc_fds.begin(), alloc_fds.end(), close_fds.back()) != alloc_fds.end());
    rga_fail_on_call = 2;
    rga_calls.clear(); rga_rect_calls.clear();
    assert(stage2->infer_crops(f, &crop, 1, &out, err) < 0);
    assert(rga_calls.size() == 2);
    assert(closed_temp_count() == closed_before + 2);
    assert(std::find(alloc_fds.begin(), alloc_fds.end(), close_fds.back()) != alloc_fds.end());
    rga_fail_on_call = 0;

    // Stage 1 hybrid path must sync FROM_DEVICE between improcess and rknn_run.
    reset_trace(); reset_faults();
    double rga_ms = 0.0, rknn_ms = 0.0;
    assert(h->infer_nv12_fd(42, 1920, 1080, 1984, &rga_ms, &rknn_ms, err, 1088) == 0);
    assert((stage2_events == std::vector<int>{1, 2, 3}));
    assert(sync_from_calls == 1 && sync_to_calls == 0);
    reset_trace(); reset_faults(); sync_fail = true;
    assert(h->infer_nv12_fd(42, 1920, 1080, 1984, &rga_ms, &rknn_ms, err, 1088) == -2);
    assert((stage2_events == std::vector<int>{1, 2}));
    reset_faults();

    // Small-crop CPU NV12 fallback with real mmap-able files, non-zero offset,
    // padded stride/hstride, padded destination input_stride_, RGB and BGR.
    const int fw = 512, fh = 256, fstride = 576, fhstride = 288;
    const auto nv12 = make_striped_nv12(fw, fh, fstride, fhstride);
    const int nv12_fd = make_temp_nv12_fd(nv12);
    vb::FrameBuf nf;
    nf.mem = vb::Mem::DmaBuf; nf.fmt = vb::PixFmt::NV12; nf.dmabuf_fd = nv12_fd;
    nf.w = nf.full_w = fw; nf.h = nf.full_h = fh; nf.stride = fstride; nf.hstride = fhstride;
    const vb::CropReq small_crop{64.0f / fw, 32.0f / fh, 128.0f / fw, 160.0f / fh, 1};  // 64x128
    const vb::CropReq wide_crop{64.0f / fw, 32.0f / fh, 192.0f / fw, 160.0f / fh, 2};   // 128x128
    for (bool bgr : {false, true}) {
        fake_in_w = 72; fake_in_h = 32; fake_in_w_stride = 80;
        vb::Stage2Spec s2; s2.model_path = model; s2.in_w = 72; s2.in_h = 32; s2.bgr = bgr;
        err.clear(); auto m2 = vb::load_rknn_stage2_model(s2, 1, err); assert(m2);
        err.clear(); auto c2 = vb::make_rknn_stage2_context(m2, s2, err); assert(c2);
        // 1) w=64 (<68): bypass RGA completely, START->END->TO_DEVICE->run.
        reset_trace(); reset_faults();
        assert(c2->infer_crops(nf, &small_crop, 1, &out, err) == 0 && err.empty());
        assert(rga_calls.empty() && sync_to_calls == 1 && sync_from_calls == 0);
        assert((stage2_events == std::vector<int>{5, 6, 4, 3}));
        assert((sync_modes == std::vector<rknn_mem_sync_mode>{RKNN_MEMORY_SYNC_TO_DEVICE}));
        verify_crop_pixels(nv12, fstride, fhstride, 64, 32, 64, 128, 72, 32, 80, bgr);
        // 2) w=128 (>=68) healthy stub: take RGA path and sync FROM_DEVICE.
        reset_trace(); reset_faults();
        assert(c2->infer_crops(nf, &wide_crop, 1, &out, err) == 0 && err.empty());
        assert(rga_calls.size() == 1 && sync_from_calls == 1 && sync_to_calls == 0);
        assert((stage2_events == std::vector<int>{1, 2, 3}));
        assert((sync_modes == std::vector<rknn_mem_sync_mode>{RKNN_MEMORY_SYNC_FROM_DEVICE}));
        // 3) w=128 (>=68) with rga_fail=true: fall back to CPU crop, clear err, TO_DEVICE.
        reset_trace(); reset_faults(); rga_fail = true; err = "stale";
        assert(c2->infer_crops(nf, &wide_crop, 1, &out, err) == 0 && err.empty());
        assert(rga_calls.size() == 1 && sync_to_calls == 1 && sync_from_calls == 0);
        assert((stage2_events == std::vector<int>{1, 5, 6, 4, 3}));
        assert((sync_modes == std::vector<rknn_mem_sync_mode>{RKNN_MEMORY_SYNC_TO_DEVICE}));
        verify_crop_pixels(nv12, fstride, fhstride, 64, 32, 128, 128, 72, 32, 80, bgr);
    }
    // Exact RGA3 width threshold: w=66 -> CPU, w=68 -> RGA.
    fake_in_w = 72; fake_in_h = 32; fake_in_w_stride = 80;
    vb::Stage2Spec s_thr; s_thr.model_path = model; s_thr.in_w = 72; s_thr.in_h = 32;
    err.clear(); auto m_thr = vb::load_rknn_stage2_model(s_thr, 1, err); assert(m_thr);
    err.clear(); auto c_thr = vb::make_rknn_stage2_context(m_thr, s_thr, err); assert(c_thr);
    const vb::CropReq crop_66{64.0f / fw, 32.0f / fh, 130.0f / fw, 160.0f / fh, 1};
    const vb::CropReq crop_68{64.0f / fw, 32.0f / fh, 132.0f / fw, 160.0f / fh, 2};
    reset_trace(); reset_faults();
    assert(c_thr->infer_crops(nf, &crop_66, 1, &out, err) == 0 && rga_calls.empty());
    assert((stage2_events == std::vector<int>{5, 6, 4, 3}));
    reset_trace(); reset_faults();
    assert(c_thr->infer_crops(nf, &crop_68, 1, &out, err) == 0 && rga_calls.size() == 1);
    assert((stage2_events == std::vector<int>{1, 2, 3}));

    // Independent hand-computed BT.601 limited-range golden solid swatches (RGB & BGR).
    struct GoldenSwatch { uint8_t y, u, v, r, g, b; };
    const GoldenSwatch swatches[] = {
        {16, 128, 128, 0, 0, 0},       // black
        {235, 128, 128, 255, 255, 255}, // white
        {81, 90, 240, 254, 0, 0},      // red
        {145, 54, 34, 0, 255, 1},      // green
        {41, 240, 110, 0, 0, 255},     // blue
    };
    for (bool bgr : {false, true}) {
        fake_in_w = 72; fake_in_h = 32; fake_in_w_stride = 80;
        vb::Stage2Spec sg; sg.model_path = model; sg.in_w = 72; sg.in_h = 32; sg.bgr = bgr;
        err.clear(); auto mg = vb::load_rknn_stage2_model(sg, 1, err); assert(mg);
        err.clear(); auto cg = vb::make_rknn_stage2_context(mg, sg, err); assert(cg);
        for (const auto& sw : swatches) {
            std::vector<uint8_t> solid(nv12.size(), 0);
            fill_nv12_solid(solid, fw, fh, fstride, fhstride, sw.y, sw.u, sw.v);
            const int sfd = make_temp_nv12_fd(solid);
            vb::FrameBuf sf; sf.mem = vb::Mem::DmaBuf; sf.fmt = vb::PixFmt::NV12; sf.dmabuf_fd = sfd;
            sf.w = sf.full_w = fw; sf.h = sf.full_h = fh; sf.stride = fstride; sf.hstride = fhstride;
            reset_trace(); reset_faults();
            assert(cg->infer_crops(sf, &small_crop, 1, &out, err) == 0);
            const uint8_t exp[3] = {bgr ? sw.b : sw.r, sw.g, bgr ? sw.r : sw.b};
            for (int y = 0; y < 32; ++y)
                for (int x = 0; x < 72; ++x) {
                    const uint8_t* p = captured_input.data() + static_cast<size_t>(y) * 80 * 3u + x * 3u;
                    assert(p[0] == exp[0] && p[1] == exp[1] && p[2] == exp[2]);
                }
            close(sfd);
        }
    }

    // DMA_BUF_IOCTL_SYNC failures must never be swallowed (START or END) and must stop pipeline.
    for (int e : {EINVAL, ENOTTY, EIO}) {
        reset_trace(); reset_faults(); inject_dmabuf_start_errno = e;
        assert(c_thr->infer_crops(nf, &small_crop, 1, &out, err) < 0 && out.data == nullptr);
        assert((stage2_events == std::vector<int>{5}));
        assert(err.find("START") != std::string::npos && err.find(std::to_string(e)) != std::string::npos);
        reset_trace(); reset_faults(); inject_dmabuf_end_errno = e;
        assert(c_thr->infer_crops(nf, &small_crop, 1, &out, err) < 0 && out.data == nullptr);
        assert((stage2_events == std::vector<int>{5, 6}));
        assert(err.find("END") != std::string::npos && err.find(std::to_string(e)) != std::string::npos);
    }
    // TO_DEVICE failure must prevent rknn_run and clear outputs.
    reset_trace(); reset_faults(); sync_to_fail = true;
    assert(c_thr->infer_crops(nf, &small_crop, 1, &out, err) < 0 && out.data == nullptr);
    assert((stage2_events == std::vector<int>{5, 6, 4}));

    // 4) Target input width < 68 bypasses RGA even for wide crops.
    reset_faults();
    fake_in_w = 64; fake_in_h = 32; fake_in_w_stride = 64;
    vb::Stage2Spec s_narrow; s_narrow.model_path = model; s_narrow.in_w = 64; s_narrow.in_h = 32;
    err.clear(); auto m_narrow = vb::load_rknn_stage2_model(s_narrow, 1, err); assert(m_narrow);
    err.clear(); auto c_narrow = vb::make_rknn_stage2_context(m_narrow, s_narrow, err); assert(c_narrow);
    reset_trace(); reset_faults();
    assert(c_narrow->infer_crops(nf, &wide_crop, 1, &out, err) == 0);
    assert(rga_calls.empty() && sync_to_calls == 1 && sync_from_calls == 0);
    assert((stage2_events == std::vector<int>{5, 6, 4, 3}));
    verify_crop_pixels(nv12, fstride, fhstride, 64, 32, 128, 128, 64, 32, 64, false);

    // 5) Negative cases: dmabuf_fd < 0, truncated file, and fstat failure on 1-byte file (no SIGBUS).
    nf.dmabuf_fd = -1; reset_trace(); reset_faults();
    assert(c_narrow->infer_crops(nf, &small_crop, 1, &out, err) < 0 && out.data == nullptr && stage2_events.empty());
    const std::vector<uint8_t> short_nv12(nv12.size() - 1, 0);
    const int short_fd = make_temp_nv12_fd(short_nv12);
    nf.dmabuf_fd = short_fd; reset_trace(); reset_faults();
    assert(c_narrow->infer_crops(nf, &small_crop, 1, &out, err) < 0 && out.data == nullptr && stage2_events.empty());
    close(short_fd);
    const int tiny_fd = make_temp_nv12_fd(std::vector<uint8_t>{0});
    nf.dmabuf_fd = tiny_fd; reset_trace(); reset_faults();
    inject_fstat_fd = tiny_fd; inject_fstat_errno = EIO;
    assert(c_narrow->infer_crops(nf, &small_crop, 1, &out, err) < 0 && out.data == nullptr);
    assert(inject_fstat_hits == 1 && stage2_events.empty());
    assert(err.find("fstat") != std::string::npos && err.find(std::to_string(EIO)) != std::string::npos);
    close(tiny_fd); close(nv12_fd);

    std::remove(model);
    std::puts("rknn snapshot fake contract: PASS");
}
