// Embedding streams through the real Runtime and ContextPool: configuration,
// both live-reconfigure paths, missed tracks, failures and the throttle.
#include "check.h"
#include "vb/backend.h"
#include "vb/decoder.h"
#include "vb/json.h"
#include "vb/letterbox.h"
#include "vb/runtime.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>

using namespace vb;

namespace {

void pause_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// What the next frame shows; time and content are under the test's control.
struct Script {
    std::mutex mu;
    bool ready = false;
    double t = 100.0;
    std::vector<Detection> dets;
    std::atomic<int> models{0};        // stage2 models created so far
    std::atomic<float> fail_x0{-1.0f}; // crops starting here fail
};

class Source final : public FrameSource {
    std::shared_ptr<Script> s_;
    std::vector<uint8_t> pixels_ = std::vector<uint8_t>(640 * 640 * 3);
    uint64_t seq_ = 0;
public:
    explicit Source(std::shared_ptr<Script> s) : s_(std::move(s)) {}
    bool open(std::string&) override { return true; }
    void close() override {}
    const char* decode_path() const override { return "script"; }
    int read(FrameBuf& f, int) override {
        {
            std::lock_guard<std::mutex> lk(s_->mu);
            if (s_->ready) {
                s_->ready = false;
                f.seq = ++seq_; f.wall_ms = f.t_mono_s = s_->t;
                f.w = f.h = f.full_w = f.full_h = 640; f.stride = 640 * 3;
                f.host = pixels_.data();
                return kReadFrame;
            }
        }
        pause_ms(1);
        return kReadTimeout;
    }
};

class Detector final : public InferenceContext {
    std::shared_ptr<Script> s_;
public:
    explicit Detector(std::shared_ptr<Script> s) : s_(std::move(s)) {}
    int infer(const FrameBuf* const*, size_t n, float, float, DetectionResult* out, std::string&) override {
        std::lock_guard<std::mutex> lk(s_->mu);
        for (size_t i = 0; i < n; ++i) {
            out[i].dets = s_->dets;
            out[i].geom = letterbox_fit(640, 640, 640, 640, Align::Center);
        }
        return 0;
    }
};

// model_path picks the output: "emb" a [1,2] vector, zero for the blank trial
// image; "wide" a [2,2] matrix; "text" two CTC classes.
class Model final : public Stage2Context {
    std::shared_ptr<Script> s_;
    std::string kind_;
    std::vector<float> buf_ = std::vector<float>(4);
    int run(float x0, TensorView* o) {
        buf_ = {x0, kind_ == "emb" ? 1.0f : 10.0f, 10.0f, 0.0f};
        if (x0 == 0) buf_ = {0, 0, 10, 10};
        o->data = buf_.data();
        o->count = kind_ == "emb" ? 2 : 4;
        o->dims = kind_ == "emb" ? std::vector<int64_t>{1, 2} : std::vector<int64_t>{2, 2};
        return 0;
    }
public:
    Model(std::shared_ptr<Script> s, std::string kind) : s_(std::move(s)), kind_(std::move(kind)) {}
    int infer_crops(const FrameBuf&, const CropReq* c, size_t n, TensorView* o, std::string& err) override {
        for (size_t i = 0; i < n; ++i) {
            if (std::fabs(c[i].x0 - s_->fail_x0) < 1e-3f) {
                for (size_t j = 0; j < n; ++j) o[j] = TensorView{};
                err = "scripted failure";
                return -1;
            }
            run(c[i].x0, &o[i]);
        }
        return 0;
    }
    int infer_rgb(const uint8_t*, int, int, int, TensorView* o, std::string&) override { return run(0, o); }
};

class TestBackend final : public Backend {
    std::shared_ptr<Script> s_;
public:
    explicit TestBackend(std::shared_ptr<Script> s) : s_(std::move(s)) {}
    const char* name() const override { return "script"; }
    Caps caps() const override { return {}; }
    std::pair<int, int> model_hw() const override { return {640, 640}; }
    std::string model_sha256() const override { return "test"; }
    std::unique_ptr<FrameSource> create_source(const StreamSpec&, std::string&) override { return std::make_unique<Source>(s_); }
    std::unique_ptr<InferenceContext> create_context(int, std::string&) override { return std::make_unique<Detector>(s_); }
    std::unique_ptr<Stage2Context> create_stage2(const Stage2Spec& spec, std::string& err) override {
        ++s_->models;
        if (spec.model_path == "missing") { err = "no such model"; return nullptr; }
        return std::make_unique<Model>(s_, spec.model_path);
    }
};

Json embedding(Json extra = Json::object()) {
    Json c{{"model_path", "emb"}, {"input_hw", {2, 2}}, {"decoder", "embedding"}, {"dim", 2},
           {"color", "bgr"}, {"normalize", "none"}};
    c.update(extra);
    return c;
}
Json text(const char* model = "text") {
    return {{"model_path", model}, {"input_hw", {2, 2}}, {"charset", {"", "A"}}};
}

struct Rig {
    std::shared_ptr<Script> script = std::make_shared<Script>();
    Writer writer;
    std::unique_ptr<Runtime> rt;
    std::mutex mu;
    std::vector<WireFrameRec> frames;
    std::map<std::string, Json> replies;
    int next = 0;

    explicit Rig(bool tracking = true, bool report_lost = true) {
        RuntimeConfig cfg;
        cfg.tracker_enabled = tracking;
        cfg.report_lost = report_lost;
        cfg.contexts = 1;
        cfg.snapshot_ring = 0;
        writer.start([](const uint8_t*, size_t) {});
        rt = std::make_unique<Runtime>(std::make_unique<TestBackend>(script), cfg, writer);
        rt->on_frame_rec = [this](const WireFrameRec& r) { std::lock_guard<std::mutex> lk(mu); frames.push_back(r); };
        rt->on_reply_record = [this](const Json& j) { std::lock_guard<std::mutex> lk(mu); replies[j.value("req", std::string())] = j; };
        std::string err;
        CHECK(rt->start(err));
    }
    ~Rig() { rt->stop(); writer.stop(); }

    // Sends one control line; `meanwhile` runs until the reply is there.
    template <class F> Json request(Json line, F meanwhile) {
        const std::string req = "r" + std::to_string(++next);
        line["req"] = req;
        std::thread sender([&] { rt->handle_line(line); });
        Json reply;
        for (int i = 0; i < 5000 && reply.is_null(); ++i) {
            meanwhile();
            pause_ms(1);
            std::lock_guard<std::mutex> lk(mu);
            auto it = replies.find(req);
            if (it != replies.end()) reply = it->second;
        }
        sender.join();
        CHECK(!reply.is_null());
        return reply;
    }
    // "" when accepted, otherwise the error.
    static std::string outcome(const Json& r) { return r.at("ok").get<bool>() ? "" : r.at("error").get<std::string>(); }
    std::string add(uint32_t index, Json analyzers) {
        return outcome(request({{"op", "add"}, {"stream", {{"index", index}, {"id", "s" + std::to_string(index)}, {"url", "script://"}}},
                                {"analyzers", std::move(analyzers)}}, [] {}));
    }
    std::string add_stage2(uint32_t index, Json config) {
        return add(index, Json::array({{{"name", "stage2"}, {"config", std::move(config)}}}));
    }
    void push() { std::lock_guard<std::mutex> lk(script->mu); script->ready = true; }
    WireFrameRec step(double dt, std::vector<std::pair<float, float>> x_and_score) {
        double t;
        {
            std::lock_guard<std::mutex> lk(script->mu);
            t = script->t += dt;
            script->dets.clear();
            for (auto [cx, score] : x_and_score) {
                Detection d; d.cx = cx; d.cy = 0.5f; d.w = 0.1f; d.h = 0.5f; d.score = score;
                script->dets.push_back(d);
            }
            script->ready = true;
        }
        for (int i = 0; i < 5000; ++i) {
            { std::lock_guard<std::mutex> lk(mu); if (!frames.empty() && frames.back().wall_ms == t) return frames.back(); }
            pause_ms(1);
        }
        CHECK(!"no frame record");
        return {};
    }
    std::string reconfigure(bool with_frames, Json config) {
        return outcome(request({{"op", "configure_analyzer"}, {"stream_index", 0}, {"name", "stage2"}, {"config", std::move(config)}},
                               [&] { if (with_frames) push(); }));
    }
};

// Every embedding must carry the left edge of the detection it points at.
std::vector<size_t> indices(const WireFrameRec& r) {
    std::vector<size_t> out;
    for (const auto& e : r.embeddings) {
        CHECK(e.values.size() == 2);
        CHECK_NEAR(e.values[0], r.dets.at(e.det_index).cx - 0.05f, 1e-5);
        out.push_back(e.det_index);
    }
    return out;
}
using Idx = std::vector<size_t>;

void test_stream() {
    Rig rig;
    CHECK(rig.add_stage2(0, embedding()) == "");   // blank trial image gives a zero vector
    auto r = rig.step(0, {{.2f, .9f}, {.5f, .6f}, {.8f, .7f}});
    CHECK(indices(r) == (Idx{0, 2, 1}) && r.embedding_dim == 2);
    CHECK(r.monotonic_ms && *r.monotonic_ms == 100000.0);
    r = rig.step(.5, {{.2f, .9f}, {.5f, .6f}, {.8f, .7f}});
    CHECK(r.embeddings.empty() && *r.monotonic_ms == 100500.0);   // not due, clock still sent
    // First track missed, the others due in score order, the better one fails.
    rig.script->fail_x0 = .75f;
    r = rig.step(.6, {{.5f, .6f}, {.8f, .7f}});
    CHECK(r.dets.size() == 3 && indices(r) == Idx{1});
    r = rig.step(.1, {{.5f, .6f}, {.8f, .7f}});
    CHECK(r.embeddings.empty());                                  // retry not due yet
    rig.script->fail_x0 = -1.0f;
    r = rig.step(.15, {{.5f, .6f}, {.8f, .7f}});
    CHECK(indices(r) == Idx{2});
    r = rig.step(.1, {{.2f, .9f}, {.5f, .6f}, {.8f, .7f}});
    CHECK(indices(r) == Idx{0});                                  // seen again, sampled again
    // Everything fails: detections still arrive.
    rig.script->fail_x0 = .15f;
    r = rig.step(1.2, {{.2f, .9f}});
    CHECK(r.dets.size() == 3 && r.embeddings.empty() && r.monotonic_ms);
    CHECK(rig.rt->stream(0)->metrics.to_json(0).at("stage2_errors") == 2);
}

// Track A is missed, B and C are sampled in score order C, B. Leaving A out of
// the record moves every position by one; the vectors must follow their boxes.
void test_report_lost(bool report_lost) {
    Rig rig(true, report_lost);
    CHECK(rig.add_stage2(0, embedding()) == "");
    auto r = rig.step(0, {{.2f, .9f}, {.5f, .6f}, {.8f, .7f}});
    CHECK(indices(r) == (Idx{0, 2, 1}));
    const uint32_t b = r.dets[1].track_id, c = r.dets[2].track_id;
    const size_t first = report_lost ? 1 : 0;                      // position of B
    auto check = [&](const WireFrameRec& f, const Idx& want) {
        CHECK(f.dets.size() == first + 2);
        CHECK(f.dets[first].track_id == b && f.dets[first + 1].track_id == c);
        CHECK(indices(f) == want);
    };
    check(rig.step(1.1, {{.5f, .6f}, {.8f, .7f}}), {first + 1, first});
    rig.script->fail_x0 = .75f;                                    // C, picked first
    check(rig.step(1.1, {{.5f, .6f}, {.8f, .7f}}), {first});
    rig.script->fail_x0 = -1.0f;
    check(rig.step(.25, {{.5f, .6f}, {.8f, .7f}}), {first + 1});   // C again
}

void test_text_stream_is_unchanged() {
    Rig rig;
    CHECK(rig.add_stage2(0, text()) == "");
    auto r = rig.step(0, {{.2f, .9f}});
    CHECK(!r.monotonic_ms && r.embeddings.empty() && r.embedding_dim == 0);
}

void test_reconfigure(bool with_frames) {
    const std::string refused = "embedding cannot be changed on a live stream";
    {
        Rig rig;
        CHECK(rig.add_stage2(0, embedding()) == "");
        CHECK(indices(rig.step(0, {{.2f, .9f}})) == Idx{0});
        for (const Json& c : {text(), embedding({{"min_gap_s", 0}})})
            CHECK(rig.reconfigure(with_frames, c).find(refused) != std::string::npos);
        CHECK(rig.script->models == 1);                            // refused before loading
        CHECK(rig.step(.9, {{.2f, .9f}}).embeddings.empty());      // throttle kept
        CHECK(indices(rig.step(.2, {{.2f, .9f}})) == Idx{0});      // model kept
    }
    Rig rig;
    CHECK(rig.add_stage2(0, text()) == "");
    CHECK(rig.reconfigure(with_frames, embedding()).find(refused) != std::string::npos);
    CHECK(rig.script->models == 1);
    auto s = rig.rt->stream(0);
    const Stage2Context* before = s->stage2.get();
    CHECK(rig.reconfigure(with_frames, text("missing")).find("no such model") != std::string::npos);
    CHECK(s->stage2.get() == before);
    CHECK(rig.reconfigure(with_frames, text()) == "");
    CHECK(s->stage2.get() != before && rig.script->models == 3);
}

void test_configuration() {
    Rig rig;
    uint32_t index = 0;
    auto refused = [&](Json config, const char* why) {
        const std::string err = rig.add_stage2(index++, std::move(config));
        if (err.find(why) == std::string::npos) std::fprintf(stderr, "want '%s', got '%s'\n", why, err.c_str());
        return err.find(why) != std::string::npos;
    };
    for (const char* key : {"dim", "color"}) {
        Json c = embedding(); c.erase(key);
        CHECK(refused(c, "requires dim and color"));
    }
    for (const char* key : {"model_path", "input_hw"}) {
        Json c = embedding(), t = text(); c.erase(key); t.erase(key);
        const std::string err = rig.add_stage2(index++, c);
        CHECK(err.find("requires model_path and input_hw") != std::string::npos);
        CHECK(err.find("charset") == std::string::npos);   // which embedding refuses
        CHECK(refused(t, "requires model_path, input_hw and charset"));
    }
    for (const Json& bad : {Json(0), Json(2049), Json("2"), Json(2.5)}) CHECK(refused(embedding({{"dim", bad}}), "integer"));
    CHECK(refused(embedding({{"dim", 3}}), "must be float32 [1,3]"));
    CHECK(refused(embedding({{"model_path", "wide"}, {"dim", 4}}), "must be float32 [1,4]"));
    CHECK(refused(embedding({{"normalize", "max"}}), "normalize"));
    CHECK(refused(embedding({{"min_crop_hw", {32}}}), "min_crop_hw"));
    CHECK(refused(embedding({{"min_crop_hw", {1, 16}}}), "integer"));
    CHECK(refused(embedding({{"min_gap_s", 3601}}), "number"));
    CHECK(refused(embedding({{"fallback_cpu", true}}), "fallback_cpu"));
    const Json text_only{{"charset", {"", "A"}}, {"ctc_layout", "ct"}, {"pad_char", "_"},
                         {"prob_output", true}, {"max_per_track", 7}};
    for (const auto& [key, value] : text_only.items())
        CHECK(refused(embedding({{key, value}}), "does not apply to embedding"));
    const Json embedding_only{{"dim", 2}, {"normalize", "l2"}, {"min_crop_hw", {32, 16}}};
    for (const auto& [key, value] : embedding_only.items()) {
        Json c = text(); c[key] = value;
        CHECK(refused(c, "only applies to embedding"));
    }
    CHECK(refused({{"model_path", "text"}, {"input_hw", {2, 2}}, {"decoder", "other"}, {"charset", {"", "A"}}}, "decoder must be"));
    const Json stage2{{"name", "stage2"}, {"config", embedding()}};
    const Json vote{{"name", "text_vote"}, {"config", {{"source", "stage2"}}}};
    CHECK(rig.add(index++, Json::array({stage2, vote})).find("text_vote needs stage2") != std::string::npos);
    CHECK(rig.add(index++, Json::array({vote, stage2})).find("text_vote needs stage2") != std::string::npos);
    CHECK(rig.add_stage2(index++, embedding({{"fallback_cpu", false}, {"min_crop_hw", {2, 4096}}})) == "");

    Rig untracked(false);
    CHECK(untracked.add_stage2(0, embedding()).find("requires tracks") != std::string::npos);

    RuntimeConfig cfg;
    cfg.stage2_json = embedding().dump();
    Writer writer;
    Runtime rt(std::make_unique<TestBackend>(std::make_shared<Script>()), cfg, writer);
    std::string err;
    CHECK(!rt.start(err) && err.find("only available per stream") != std::string::npos);
}

}  // namespace

int main() {
    test_stream();
    test_report_lost(true);
    test_report_lost(false);
    test_text_stream_is_unchanged();
    test_reconfigure(true);
    test_reconfigure(false);
    test_configuration();
    std::puts("stage2 embedding stream: all checks passed");
    return 0;
}
