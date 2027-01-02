#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "vb/backend.h"

namespace vb {

struct Stage2FilterConfig {
    float min_score = 0.0f;
    int max_per_track = 0;       // 0 = unlimited
    double min_gap_s = 0.0;
    int max_crops_per_frame = 0; // 0 = unlimited
    float expand = 0.0f;
    float roi[4] = {0, 0, 1, 1};
    std::vector<float> roi_polygon; // x,y pairs in source-normalized coordinates
    std::vector<int32_t> classes;
    int min_crop_h = 0, min_crop_w = 0; // embedding only, source pixels
};

struct Stage2TrackState {
    uint64_t attempts = 0;
    double last_attempt_s = -1e30;
    double last_success_s = -1e30; // embedding only
};

// Selects candidates in stable descending score order. State is advanced only
// for candidates that are actually returned, so skipped detections do not
// consume a track's retry budget.
std::vector<CropReq> stage2_select_crops(const std::vector<Detection>& dets,
                                         double t_mono_s,
                                         const Stage2FilterConfig& cfg,
                                         std::map<uint32_t, Stage2TrackState>& state);

// Embedding selection. alive_index is the position in the tracker's full alive
// list, missed tracks included; it travels with the crop and the result.
struct EmbeddingCandidate { size_t alive_index; Detection det; };
struct EmbeddingPick { size_t alive_index; CropReq req; };
struct EmbeddingSample { size_t alive_index; std::vector<float> values; };

// Never-attempted tracks first, then oldest attempt, then score, then index.
// A track is due min_gap_s after its last success and min(0.2, min_gap_s)
// after its last attempt. Advances last_attempt_s for returned picks only.
std::vector<EmbeddingPick> select_embedding_crops(
    const std::vector<EmbeddingCandidate>& candidates, double t_mono_s,
    const Stage2FilterConfig& cfg, const FrameBuf& frame,
    std::map<uint32_t, Stage2TrackState>& state);

// One infer_crops(n=1) call per pick, because backends clear every output of a
// call when one crop fails. Each output is checked and copied before the next
// call reuses its buffer. Returns false when any pick failed.
bool run_embedding_crops(Stage2Context& ctx, const FrameBuf& frame,
                         const std::vector<EmbeddingPick>& picks, int dim, bool l2,
                         double t_mono_s, std::map<uint32_t, Stage2TrackState>& state,
                         std::vector<EmbeddingSample>& out);

} // namespace vb
