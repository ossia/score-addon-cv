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

  auto forEachPair = [&](auto&& f) {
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
        f(d, p);
      }
    }
  };

  std::size_t n = 0;
  forEachPair([&](const float*, const float*) { n++; });
  const std::size_t keep = maxSamples > 0 ? std::min<std::size_t>(n, maxSamples) : n;
  if(keep == 0)
    return;
  X.reserve(keep);
  x.reserve(keep);
  std::size_t i = 0, next = 0;
  forEachPair([&](const float* d, const float* p) {
    if(X.size() < keep && i++ == next)
    {
      const Eigen::Vector4d w = worldFromCamera * Eigen::Vector4d(p[0], p[1], p[2], 1.);
      X.push_back(w.head<3>());
      x.emplace_back(d[0], d[1]);
      next = (X.size() * n) / keep;
    }
  });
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
      "camera. Reads both textures back on Solve (every frame with Continuous), "
      "subsamples the valid pixels and runs the Projector calibration solver in the "
      "background.");
  halp_meta(uuid, "a7d2e915-3c40-4b6f-8e21-5d9c0f7b3e48");

  struct
  {
    struct : halp::texture_input<"Decoded", halp::rgba32f_texture>
    {
      bool request_readback{};
    } decoded;
    struct : halp::texture_input<"Positions", halp::rgba32f_texture>
    {
      bool request_readback{};
    } positions;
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

  struct worker
  {
    std::function<void(ProjectorSolveJob)> request;
    static std::function<void(ProjectorCalibrationMaps&)> work(ProjectorSolveJob job)
    {
      auto r = procam::solve(job.X, job.x, job.opt);
      return [job = std::move(job), r = std::move(r)](ProjectorCalibrationMaps& self) {
        self.m_busy = false;
        self.outputs.publish(job, r);
      };
    }
  } worker;

  void operator()() noexcept
  {
    if(inputs.solve)
      m_pending = true;
    const bool wanted = m_pending || inputs.continuous;
    inputs.decoded.request_readback = wanted;
    inputs.positions.request_readback = wanted;
    const auto& d = inputs.decoded.texture;
    const auto& p = inputs.positions.texture;
    if(!wanted || m_busy || !d.bytes || !p.bytes)
      return;
    m_pending = false;

    ProjectorSolveJob job;
    procam_maps::gatherCorrespondences(
        d.bytes, d.width, d.height, p.bytes, p.width, p.height,
        procam::fromColumnMajor(inputs.world_from_camera.value),
        inputs.min_confidence.value, inputs.samples.value, job.X, job.x);
    job.opt.distortion = inputs.distortion.value;
    job.opt.ransac = inputs.method.value == ProjectorSolveMethod::RANSAC;
    job.opt.ransacThreshold = inputs.threshold.value;
    job.opt.ransacIterations = inputs.iterations.value;
    job.width = inputs.size.value.x;
    job.height = inputs.size.value.y;
    if(worker.request)
    {
      m_busy = true;
      worker.request(std::move(job));
    }
    else
      worker::work(std::move(job))(*this);
  }

private:
  bool m_pending{};
  bool m_busy{};
};
}
