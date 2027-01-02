// Selection, geometry, per-crop failures and index mapping of stage2 embeddings.
#include "check.h"
#include "stage2.h"
#include "vb/post.h"
#include "vb/wire.h"

#include <cstring>
#include <limits>

using namespace vb;

namespace {

using States = std::map<uint32_t, Stage2TrackState>;

// Behaves like RKNN and TRT: one output buffer reused by every call, and all
// views of a call cleared on error. Values identify the crop they came from.
struct FakeStage2 final : Stage2Context {
    enum Mode { Device, Nan, Inf, Zero, Shape } mode = Device;
    uint32_t fail_id = 0;
    float buf[2] = {0, 0};
    int infer_crops(const FrameBuf&, const CropReq* c, size_t n, TensorView* o,
                    std::string& err) override {
        for (size_t i = 0; i < n; ++i) {
            const bool bad = c[i].track_id == fail_id;
            if (bad && mode == Device) {
                for (size_t j = 0; j < n; ++j) o[j] = TensorView{};
                err = "fake failure";
                return -1;
            }
            buf[0] = c[i].x0; buf[1] = 1.0f;
            if (bad && mode == Zero) buf[0] = buf[1] = 0.0f;
            if (bad && mode == Nan) buf[0] = std::nanf("");
            if (bad && mode == Inf) buf[1] = -std::numeric_limits<float>::infinity();
            o[i].data = buf; o[i].count = 2;
            o[i].dims = bad && mode == Shape ? std::vector<int64_t>{2} : std::vector<int64_t>{1, 2};
        }
        return 0;
    }
    int infer_rgb(const uint8_t*, int, int, int, TensorView*, std::string&) override { return -1; }
};

Detection det(uint32_t id, float cx, float score, float w = 0.1f, float h = 0.5f) {
    Detection d; d.track_id = id; d.cx = cx; d.cy = 0.5f; d.w = w; d.h = h; d.score = score;
    return d;
}

Stage2FilterConfig config(double gap = 1.0) {
    Stage2FilterConfig c; c.min_gap_s = gap; c.max_crops_per_frame = 4;
    c.min_crop_h = 32; c.min_crop_w = 16;
    return c;
}

FrameBuf frame(int w, int h) { FrameBuf f; f.w = w; f.h = h; return f; }

void test_mapping() {
    // alive = [missed, B, C, D, E] with rising scores, so picks run E, D, C, B
    // and D, the second call, fails.
    const size_t n_alive = 5;
    auto x0 = [](size_t i) { return 0.1f + 0.2f * i - 0.05f; };
    std::vector<EmbeddingCandidate> cands;
    for (size_t i = 1; i < n_alive; ++i)
        cands.push_back({i, det(10 + i, x0(i) + 0.05f, 0.5f + 0.1f * i)});
    for (auto mode : {FakeStage2::Device, FakeStage2::Nan, FakeStage2::Inf, FakeStage2::Zero,
                      FakeStage2::Shape}) {
        States st; auto f = frame(1000, 1000);
        auto picks = select_embedding_crops(cands, 1.0, config(), f, st);
        CHECK(picks.size() == 4);
        for (size_t i = 0; i < 4; ++i) CHECK(picks[i].alive_index == 4 - i);
        FakeStage2 ctx; ctx.fail_id = 13; ctx.mode = mode;
        std::vector<EmbeddingSample> got;
        CHECK(!run_embedding_crops(ctx, f, picks, 2, true, 1.0, st, got));
        CHECK(st[13].last_attempt_s == 1.0 && st[13].last_success_s < 0);
        CHECK(st[14].last_success_s == 1.0);

        WireFrameRec r; r.dets.resize(n_alive); r.monotonic_ms = 1000.0; r.embedding_dim = 2;
        for (auto& s : got) r.embeddings.push_back({s.alive_index, s.values});
        std::vector<uint8_t> rec;
        CHECK(wire_encode_vbr1(r, rec));
        const uint8_t* p = rec.data() + 8 + 64 + n_alive * 28 + 12;
        CHECK(rec.data() + rec.size() == p + 3 * 12);
        for (size_t want : {4, 2, 1}) {
            uint16_t idx; float v[2];
            std::memcpy(&idx, p, 2); std::memcpy(v, p + 4, 8); p += 12;
            CHECK(idx == want);
            CHECK_NEAR(v[0] / v[1], x0(want), 1e-5);   // the value is that box's own
            CHECK_NEAR(std::hypot(v[0], v[1]), 1.0, 1e-6);
        }
        // All fail: nothing is returned and nothing counts as a success.
        States fresh; got.clear();
        std::vector<EmbeddingPick> only{picks[1]};
        CHECK(!run_embedding_crops(ctx, f, only, 2, true, 1.0, fresh, got) && got.empty());
    }
}

void test_retry_and_order() {
    auto f = frame(1000, 1000);
    struct Case { double gap, after_failure, after_success; };
    for (Case k : {Case{0, 0, 0}, Case{0.1, 0.1, 0.1}, Case{1.0, 0.2, 1.0}}) {
        for (bool ok : {false, true}) {
            States st; FakeStage2 ctx; ctx.fail_id = ok ? 0 : 1;
            std::vector<EmbeddingCandidate> c{{0, det(1, 0.5f, 0.9f)}};
            std::vector<EmbeddingSample> got;
            auto first = select_embedding_crops(c, 8.0, config(k.gap), f, st);
            CHECK(run_embedding_crops(ctx, f, first, 2, true, 8.0, st, got) == ok);
            const double wait = ok ? k.after_success : k.after_failure;
            if (wait > 0)
                CHECK(select_embedding_crops(c, 8.0 + wait - 0.01, config(k.gap), f, st).empty());
            States exact = st;   // due on the dot, and still due a little later
            CHECK(select_embedding_crops(c, (80 + std::lround(wait * 10)) / 10.0, config(k.gap), f, exact).size() == 1);
            CHECK(select_embedding_crops(c, 8.0 + wait + 0.01, config(k.gap), f, st).size() == 1);
        }
    }
    // Frames exactly one gap apart are all sampled, whatever the clock's size.
    for (double start : {8.0, 100.0, 100000.0}) {
        for (double gap : {0.0, 0.1}) {
            States st; FakeStage2 ctx;
            std::vector<EmbeddingSample> got;
            for (int i = 0; i < 100; ++i) {
                const double t = start + i / 10.0;
                CHECK(run_embedding_crops(ctx, f, select_embedding_crops({{0, det(1, 0.5f, 0.9f)}}, t, config(gap), f, st),
                                          2, true, t, st, got));
            }
            CHECK(got.size() == 100);
        }
    }
    // One slot: new tracks first, by score; the failed one queues behind them.
    auto one = config(); one.max_crops_per_frame = 1;
    States st; st[1].last_attempt_s = 1.0;
    std::vector<EmbeddingCandidate> c{{0, det(1, 0.2f, 0.9f)}, {1, det(2, 0.5f, 0.3f)}, {2, det(3, 0.8f, 0.4f)}};
    CHECK(select_embedding_crops(c, 2.0, one, f, st)[0].alive_index == 2);
    CHECK(select_embedding_crops(c, 2.1, one, f, st)[0].alive_index == 1);
    CHECK(select_embedding_crops(c, 2.2, one, f, st)[0].alive_index == 0);
    // 0 is unlimited, as in select_crops.
    auto all = config(); all.max_crops_per_frame = 0;
    std::vector<EmbeddingCandidate> many;
    for (uint32_t i = 0; i < 20; ++i) many.push_back({i, det(i + 1, 0.5f, 0.5f)});
    States unlimited, four;
    CHECK(select_embedding_crops(many, 1.0, all, f, unlimited).size() == 20);
    CHECK(select_embedding_crops(many, 1.0, config(), f, four).size() == 4);
    // Equal scores keep the alive order.
    States tie;
    auto t = select_embedding_crops({{3, det(7, 0.2f, 0.5f)}, {5, det(8, 0.8f, 0.5f)}}, 1.0, config(), f, tie);
    CHECK(t.size() == 2 && t[0].alive_index == 3 && t[1].alive_index == 5);
}

size_t picks(const Detection& d, const Stage2FilterConfig& c, const FrameBuf& f, CropReq* r = nullptr) {
    States st;
    auto v = select_embedding_crops({{0, d}}, 1.0, c, f, st);
    if (r && !v.empty()) *r = v[0].req;
    return v.size();
}

void test_geometry() {
    auto f = frame(1920, 1080);
    // One axis at and just under its limit, at many positions.
    for (int x = 20; x < 1900; x += 7) {
        CHECK(picks(det(1, x / 1920.0f, 1, 16 / 1920.0f), config(), f) == 1);
        CHECK(picks(det(1, x / 1920.0f, 1, 15.9f / 1920), config(), f) == 0);
    }
    CHECK(picks(det(1, 0.5f, 1, 0.1f, 32.0f / 1080), config(), f) == 1);
    CHECK(picks(det(1, 0.5f, 1, 0.1f, 31.9f / 1080), config(), f) == 0);
    // Measured after expansion and after clipping at the image edge.
    auto wide = config(); wide.expand = 0.1f;
    CHECK(picks(det(1, 0.5f, 1, 14 / 1920.0f), wide, f) == 1);
    CHECK(picks(det(1, 0.0f, 1, 30 / 1920.0f), config(), f) == 0);
    // A triangular roi selects by the raw box's bottom centre and never trims.
    auto tri = config(); tri.roi_polygon = {0, 0, 0.5f, 1, 0, 1};
    CropReq r;
    CHECK(picks(det(1, 0.2f, 1), tri, f, &r) == 1);
    CHECK_NEAR(r.x0, 0.15f, 1e-6); CHECK_NEAR(r.x1, 0.25f, 1e-6);
    CHECK(picks(det(1, 0.45f, 1), tri, f) == 0);
    // roi_crop with an offset and odd edges: only held pixels count.
    auto crop = frame(101, 400); crop.full_w = crop.full_h = 1000;
    crop.crop_x0 = 300; crop.crop_y0 = 200;
    CHECK(picks(det(1, 0.31f, 1), config(), crop, &r) == 1);
    CHECK_NEAR(r.x0, 0.3f, 1e-6); CHECK_NEAR(r.x1, 0.36f, 1e-6);
    CHECK_NEAR(r.y0, 0.25f, 1e-6); CHECK_NEAR(r.y1, 0.6f, 1e-6);
    CHECK(picks(det(1, 0.26f, 1), config(), crop) == 0);               // 10 px held
    CHECK(picks(det(1, 0.391f, 1, 0.02f), config(), crop, &r) == 1);   // right edge 401
    CHECK_NEAR(r.x1, 0.401f, 1e-6);
    // A frame already scaled to the model canvas covers the whole source.
    auto canvas = frame(640, 640); canvas.full_w = 1920; canvas.full_h = 1080; canvas.letterboxed = true;
    CHECK(picks(det(1, 0.9f, 1), config(), canvas, &r) == 1);
    CHECK_NEAR(r.x1, 0.95f, 1e-6);
}

void test_values() {
    std::vector<float> v; std::string err;
    auto view = [](const std::vector<float>& x, std::vector<int64_t> dims) {
        TensorView t; t.data = x.data(); t.count = x.size(); t.dims = std::move(dims); return t;
    };
    const float big = std::numeric_limits<float>::max(), inf = std::numeric_limits<float>::infinity();
    const std::vector<float> a{3, 4}, zero{0, 0}, tiny{1e-9f, 0}, huge{big, big}, four{1, 2, 3, 4};
    CHECK(embedding_from(view(a, {1, 2}), 2, true, v, err)); CHECK_NEAR(v[0], 0.6, 1e-7);
    CHECK(embedding_from(view(a, {2, 1}), 2, false, v, err) && v == a);
    CHECK(embedding_from(view(huge, {1, 2}), 2, true, v, err)); CHECK_NEAR(v[1], std::sqrt(0.5), 1e-6);
    CHECK(!embedding_from(view(zero, {1, 2}), 2, true, v, err));
    CHECK(!embedding_from(view(tiny, {1, 2}), 2, true, v, err));
    CHECK(embedding_from(view(zero, {1, 2}), 2, false, v, err) && v == zero);
    for (float bad : {inf, -inf, std::nanf("")})
        for (bool l2 : {true, false}) {
            const std::vector<float> x{1, bad};
            CHECK(!embedding_from(view(x, {1, 2}), 2, l2, v, err));
        }
    CHECK(embedding_shape_ok(view(zero, {1, 2}), 2, err));
    CHECK(!embedding_shape_ok(view(four, {2, 2}), 4, err));
    CHECK(!embedding_shape_ok(view(four, {4}), 4, err));
    CHECK(!embedding_shape_ok(view(four, {1, 4, 1}), 4, err));
    CHECK(!embedding_shape_ok(view(a, {1, 2}), 3, err));
    CHECK(!embedding_shape_ok(view(four, {1, 2}), 2, err));   // count disagrees
    auto t = view(a, {1, 2}); t.dtype = 3; CHECK(!embedding_shape_ok(t, 2, err));
    t = view(a, {1, 2}); t.data = nullptr; CHECK(!embedding_shape_ok(t, 2, err));
}

}  // namespace

int main() {
    test_mapping();
    test_retry_and_order();
    test_geometry();
    test_values();
    std::puts("stage2 embedding: all checks passed");
    return 0;
}
