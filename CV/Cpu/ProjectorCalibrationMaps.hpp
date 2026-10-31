#pragma once

#include <CV/Cpu/ProjectorCalibration.hpp>
#include <halp/texture.hpp>

namespace cv
{
namespace procam_maps
{
using procam::Vec2;
using procam::Vec3;
//! Pairs every valid decoded camera pixel (u_proj, v_proj, confidence, valid)
//! with the camera-frame position under it (xyz, w = valid), moved to world,
//! and keeps an evenly spread subset of at most maxSamples.
inline void gatherCorrespondences(
    const float* decoded, int dw, int dh, const float* positions, int pw, int ph,
    const Eigen::Matrix4d& worldFromCamera, float minConfidence, int maxSamples,
    std::vector<Vec3>& X, std::vector<Vec2>& x)
{
  X.clear();
  x.clear();
  if(!decoded || !positions || dw <= 0 || dh <= 0 || pw <= 0 || ph <= 0)
    return;

  std::vector<std::pair<Vec3, Vec2>> all;
  all.reserve(std::size_t(dw) * dh / 4);
  for(int y = 0; y < dh; y++)
  {
    const int py = std::min(ph - 1, int((y + 0.5) * ph / dh));
    for(int xx = 0; xx < dw; xx++)
    {
      const float* d = decoded + (std::size_t(y) * dw + xx) * 4;
      if(!(d[3] > 0.5f) || !(d[2] >= minConfidence) || !std::isfinite(d[0])
         || !std::isfinite(d[1]))
        continue;
      const int px = std::min(pw - 1, int((xx + 0.5) * pw / dw));
      const float* p = positions + (std::size_t(py) * pw + px) * 4;
      if(!(p[3] > 0.f) || !(p[2] > 0.f) || !std::isfinite(p[0]) || !std::isfinite(p[1])
         || !std::isfinite(p[2]))
        continue;
      const Eigen::Vector4d w = worldFromCamera * Eigen::Vector4d(p[0], p[1], p[2], 1.);
      all.emplace_back(w.head<3>(), Vec2(d[0], d[1]));
    }
  }

  const std::size_t n = all.size();
  const std::size_t keep = maxSamples > 0 ? std::min<std::size_t>(n, maxSamples) : n;
  X.reserve(keep);
  x.reserve(keep);
  for(std::size_t k = 0; k < keep; k++)
  {
    const auto& c = all[keep == n ? k : (k * n) / keep];
    X.push_back(c.first);
    x.push_back(c.second);
  }
}
}

// Projector intrinsics and pose from a structured-light decode and a depth
// camera: the decoded map gives, per camera pixel, the projector pixel that lit
// it; the positions map gives the 3D point under that camera pixel.
struct ProjectorCalibrationMaps
{
  halp_meta(name, "Projector calibration (maps)");
  halp_meta(c_name, "cv_projector_calibration_maps");
  halp_meta(category, "Visuals/Computer Vision");
  halp_meta(author, "ossia score");
  halp_meta(
      description,
      "Projector intrinsics and pose from a decoded structured-light map (RGBA32F: "
      "u_proj, v_proj, confidence, valid) and a positions map (RGBA32F: xyz in the "
      "camera frame, w = valid) taken from the same camera, moved to world by World from "
      "camera. Reads both textures back on Solve, subsamples the valid pixels and runs "
      "the Projector calibration solver.");
  halp_meta(uuid, "a7d2e915-3c40-4b6f-8e21-5d9c0f7b3e48");

  struct
  {
    halp::texture_input<"Decoded", halp::rgba32f_texture> decoded;
    halp::texture_input<"Positions", halp::rgba32f_texture> positions;
    halp::val_port<"World from camera", std::array<float, 16>> world_from_camera{
        .value = procam::openCvToWorld};
    struct ImageSize
        : halp::xy_spinboxes_i32<"Projector size", halp::range{1, 65536, 1920}>
    {
      ImageSize() { value = {1920, 1080}; }
    } size;
    halp::hslider_f32<"Min confidence", halp::range{0.f, 1.f, 0.1f}> min_confidence;
    halp::spinbox_i32<"Samples", halp::irange{6, 1000000, 4000}> samples;
    halp::toggle<"Distortion"> distortion;
    halp::enum_t<ProjectorSolveMethod, "Method"> method;
    halp::hslider_f32<"RANSAC threshold", halp::range{0.1f, 100.f, 3.f}> threshold;
    halp::hslider_i32<"RANSAC iterations", halp::irange{1, 100000, 1000}> iterations;
    halp::impulse_button<"Solve"> solve;
    halp::toggle<"Continuous"> continuous;
  } inputs;

  ProjectorCalibrationOutputs outputs;

  void operator()() noexcept
  {
    if(!inputs.solve && !inputs.continuous)
      return;
    const auto& d = inputs.decoded.texture;
    const auto& p = inputs.positions.texture;

    std::vector<procam::Vec3> X;
    std::vector<procam::Vec2> x;
    procam_maps::gatherCorrespondences(
        d.bytes, d.width, d.height, p.bytes, p.width, p.height,
        procam::fromColumnMajor(inputs.world_from_camera.value),
        inputs.min_confidence.value, inputs.samples.value, X, x);

    outputs.world.value.resize(X.size());
    outputs.pixels.value.resize(x.size());
    for(std::size_t i = 0; i < X.size(); i++)
    {
      outputs.world.value[i] = {float(X[i].x()), float(X[i].y()), float(X[i].z())};
      outputs.pixels.value[i] = {float(x[i].x()), float(x[i].y())};
    }

    procam::Options opt;
    opt.distortion = inputs.distortion.value;
    opt.ransac = inputs.method.value == ProjectorSolveMethod::RANSAC;
    opt.ransacThreshold = inputs.threshold.value;
    opt.ransacIterations = inputs.iterations.value;
    outputs.publish(procam::solve(X, x, opt), inputs.size.value.x, inputs.size.value.y);
  }
};
}
