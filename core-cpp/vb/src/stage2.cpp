#include "stage2.h"

#include "vb/post.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace vb {

static bool in_polygon(float x, float y, const std::vector<float>& p) {
    if (p.size() < 6 || (p.size() & 1)) return false;
    bool inside = false;
    for (size_t i = 0, j = p.size() - 2; i < p.size(); j = i, i += 2) {
        float xi = p[i], yi = p[i + 1], xj = p[j], yj = p[j + 1];
        bool cross = ((yi > y) != (yj > y));
        if (cross && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
}

std::vector<CropReq> stage2_select_crops(const std::vector<Detection>& dets,
                                         double t, const Stage2FilterConfig& c,
                                         std::map<uint32_t, Stage2TrackState>& st) {
    struct Candidate { size_t i; float score; };
    std::vector<Candidate> v;
    for (size_t i = 0; i < dets.size(); ++i) {
        const Detection& d = dets[i];
        if (!std::isfinite(d.score) || !std::isfinite(d.cx) || !std::isfinite(d.cy) ||
            !std::isfinite(d.w) || !std::isfinite(d.h) || d.score < c.min_score ||
            d.w <= 0 || d.h <= 0) continue;
        if (!c.classes.empty() && std::find(c.classes.begin(), c.classes.end(), d.class_id) == c.classes.end()) continue;
        v.push_back({i, d.score});
    }
    std::stable_sort(v.begin(), v.end(), [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
    std::vector<CropReq> out;
    for (const Candidate& x : v) {
        const Detection& d = dets[x.i];
        float x0 = d.cx - d.w * (0.5f + c.expand), y0 = d.cy - d.h * (0.5f + c.expand);
        float x1 = d.cx + d.w * (0.5f + c.expand), y1 = d.cy + d.h * (0.5f + c.expand);
        x0 = std::max(c.roi[0], std::max(0.0f, x0)); y0 = std::max(c.roi[1], std::max(0.0f, y0));
        x1 = std::min(c.roi[2], std::min(1.0f, x1)); y1 = std::min(c.roi[3], std::min(1.0f, y1));
        if (!(x0 < x1 && y0 < y1)) continue;
        float bx = std::clamp(d.cx, 0.0f, 1.0f), by = std::clamp(d.cy + d.h * 0.5f, 0.0f, 1.0f);
        if (!c.roi_polygon.empty() && !in_polygon(bx, by, c.roi_polygon)) continue;
        Stage2TrackState& q = st[d.track_id];
        if (c.max_per_track > 0 && q.attempts >= static_cast<uint64_t>(c.max_per_track)) continue;
        if (c.min_gap_s > 0 && q.last_attempt_s > -1e20 && t - q.last_attempt_s < c.min_gap_s) continue;
        if (c.max_crops_per_frame > 0 && out.size() >= static_cast<size_t>(c.max_crops_per_frame)) break;
        CropReq r; r.x0 = x0; r.y0 = y0; r.x1 = x1; r.y1 = y1; r.track_id = d.track_id;
        out.push_back(r); ++q.attempts; q.last_attempt_s = t;
    }
    return out;
}

// Detection box to clipped source-normalized crop, or false when filtered out.
static bool embedding_crop(const Detection& d, const Stage2FilterConfig& c,
                           const FrameBuf& f, CropReq& r) {
    if (!std::isfinite(d.score) || !std::isfinite(d.cx) || !std::isfinite(d.cy) ||
        !std::isfinite(d.w) || !std::isfinite(d.h) || d.score < c.min_score ||
        d.w <= 0 || d.h <= 0) return false;
    if (!c.classes.empty() && std::find(c.classes.begin(), c.classes.end(), d.class_id) == c.classes.end()) return false;
    // The polygon selects by the raw box's bottom centre; it never trims a crop.
    const float bx = std::clamp(d.cx, 0.0f, 1.0f), by = std::clamp(d.cy + d.h * 0.5f, 0.0f, 1.0f);
    if (!c.roi_polygon.empty() && !in_polygon(bx, by, c.roi_polygon)) return false;
    const double fw = f.full_w > 0 ? f.full_w : f.w, fh = f.full_h > 0 ? f.full_h : f.h;
    double vx0 = 0, vy0 = 0, vx1 = 1, vy1 = 1;  // what this frame holds (roi_crop)
    if (!f.letterboxed) {
        vx0 = f.crop_x0 / fw; vx1 = (f.crop_x0 + f.w) / fw;
        vy0 = f.crop_y0 / fh; vy1 = (f.crop_y0 + f.h) / fh;
    }
    const double hw = d.w * (0.5 + c.expand), hh = d.h * (0.5 + c.expand);
    const double x0 = std::max(vx0, d.cx - hw), x1 = std::min(vx1, d.cx + hw);
    const double y0 = std::max(vy0, d.cy - hh), y1 = std::min(vy1, d.cy + hh);
    constexpr double kEpsPx = 0.01;  // float32 box round trip
    if ((x1 - x0) * fw + kEpsPx < c.min_crop_w || (y1 - y0) * fh + kEpsPx < c.min_crop_h) return false;
    r.x0 = static_cast<float>(x0); r.y0 = static_cast<float>(y0);
    r.x1 = static_cast<float>(x1); r.y1 = static_cast<float>(y1);
    r.track_id = d.track_id;
    return true;
}

std::vector<EmbeddingPick> select_embedding_crops(
    const std::vector<EmbeddingCandidate>& candidates, double t,
    const Stage2FilterConfig& c, const FrameBuf& f,
    std::map<uint32_t, Stage2TrackState>& st) {
    struct Due { EmbeddingPick pick; double last; float score; };
    std::vector<Due> due;
    const double retry_s = std::min(0.2, c.min_gap_s);
    // One ulp of slack: 8.1 - 8.0 is below 0.1 in double, and a track that is
    // exactly due must not wait for another frame.
    const double now = std::nextafter(t, std::numeric_limits<double>::infinity());
    for (const auto& x : candidates) {
        CropReq r;
        if (!embedding_crop(x.det, c, f, r)) continue;
        const Stage2TrackState& q = st[x.det.track_id];
        if (now < q.last_success_s + c.min_gap_s || now < q.last_attempt_s + retry_s) continue;
        due.push_back({{x.alive_index, r}, q.last_attempt_s, x.det.score});
    }
    std::stable_sort(due.begin(), due.end(), [](const Due& a, const Due& b) {
        return a.last != b.last ? a.last < b.last : a.score > b.score;
    });
    std::vector<EmbeddingPick> out;
    for (const Due& d : due) {
        if (c.max_crops_per_frame > 0 && out.size() >= static_cast<size_t>(c.max_crops_per_frame)) break;
        out.push_back(d.pick);
        st[d.pick.req.track_id].last_attempt_s = t;
    }
    return out;
}

bool run_embedding_crops(Stage2Context& ctx, const FrameBuf& f,
                         const std::vector<EmbeddingPick>& picks, int dim, bool l2,
                         double t, std::map<uint32_t, Stage2TrackState>& st,
                         std::vector<EmbeddingSample>& out) {
    bool ok = true;
    for (const auto& p : picks) {
        TensorView view;
        std::string err;
        EmbeddingSample sample{p.alive_index, {}};
        if (ctx.infer_crops(f, &p.req, 1, &view, err) != 0 ||
            !embedding_from(view, dim, l2, sample.values, err)) {
            ok = false;
            continue;
        }
        st[p.req.track_id].last_success_s = t;
        out.push_back(std::move(sample));
    }
    return ok;
}

} // namespace vb
