#pragma once

#include <CV/Support/ProjectorModel.hpp>
#include <halp/controls.hpp>
#include <halp/meta.hpp>

#include <array>
#include <tuple>
#include <vector>

namespace cv
{
enum class ProjectorSolveMethod
{
  LeastSquares,
  RANSAC
};

//! Outputs shared by the projector calibration objects.
struct ProjectorCalibrationOutputs
{
  //! fx, fy, cx, cy in pixels of the projector image.
  halp::val_port<"Intrinsics", std::array<float, 4>> intrinsics;
  //! k1 k2 p1 p2 k3 (OpenCV order).
  halp::val_port<"Distortion", std::array<float, 5>> distortion;
  //! Column-major, projector local frame (OpenCV) to world.
  halp::val_port<"World from projector", std::array<float, 16>> pose;
  halp::val_port<"Pose m0", std::array<float, 4>> m0;
  halp::val_port<"Pose m1", std::array<float, 4>> m1;
  halp::val_port<"Pose m2", std::array<float, 4>> m2;
  halp::val_port<"Pose m3", std::array<float, 4>> m3;
  halp::val_port<"Position", halp::xyz_type<float>> position;
  halp::val_port<"Resolution", halp::xy_type<float>> resolution;
  halp::val_port<"RMS", float> rms;
  halp::val_port<"Inliers", int> inliers;
  halp::val_port<"Valid", bool> valid;
  struct
  {
    halp_meta(name, "Inlier mask");
    std::vector<int> value;
  } inlier_mask;
  //! The correspondences the solver used, in world coordinates and projector pixels.
  struct
  {
    halp_meta(name, "World points");
    std::vector<std::array<float, 3>> value;
  } world;
  struct
  {
    halp_meta(name, "Projector pixels");
    std::vector<std::array<float, 2>> value;
  } pixels;

  void publish(const procam::Result& r, int width, int height)
  {
    resolution.value = {float(width), float(height)};
    valid.value = r.ok;
    inliers.value = r.inliers;
    rms.value = float(r.rms);
    inlier_mask.value = r.mask;
    if(!r.ok)
      return;
    const auto& m = r.model;
    intrinsics.value = {float(m.fx), float(m.fy), float(m.cx), float(m.cy)};
    distortion.value = {float(m.k1), float(m.k2), 0.f, 0.f, 0.f};
    pose.value = procam::toColumnMajor(m.worldFromLocal());
    for(int c = 0; c < 4; c++)
    {
      auto& col = c == 0 ? m0.value : c == 1 ? m1.value : c == 2 ? m2.value : m3.value;
      for(int k = 0; k < 4; k++)
        col[k] = pose.value[c * 4 + k];
    }
    const auto p = m.position();
    position.value = {float(p.x()), float(p.y()), float(p.z())};
  }
};

// Projector (or camera) intrinsics and pose from N >= 6 world points and the
// projector pixels that light them, the points not all on one plane: a
// normalised DLT gives K [R | t], Levenberg-Marquardt then refines fx, fy, cx,
// cy, the pose and optionally k1, k2 on the pixel reprojection error.
struct ProjectorCalibration
{
  halp_meta(name, "Projector calibration");
  halp_meta(c_name, "cv_projector_calibration");
  halp_meta(category, "Visuals/Computer Vision");
  halp_meta(author, "ossia score");
  halp_meta(
      description,
      "Projector intrinsics (fx, fy, cx, cy) and pose (world from projector) from N >= 6 "
      "3D world points and their 2D projector pixels, not all coplanar. DLT, then "
      "Levenberg-Marquardt refinement, optional radial distortion and RANSAC.");
  halp_meta(uuid, "4f0a3c62-1b7e-4d8a-9c55-7e2b8f61a9d3");

  struct
  {
    struct
    {
      halp_meta(name, "World points");
      std::vector<std::array<float, 3>> value;
    } world;
    struct
    {
      halp_meta(name, "Projector pixels");
      std::vector<std::array<float, 2>> value;
    } pixels;
    struct ImageSize : halp::xy_spinboxes_i32<"Image size", halp::range{1, 65536, 1920}>
    {
      ImageSize() { value = {1920, 1080}; }
    } size;
    halp::toggle<"Distortion"> distortion;
    halp::enum_t<ProjectorSolveMethod, "Method"> method;
    halp::hslider_f32<"RANSAC threshold", halp::range{0.1f, 100.f, 3.f}> threshold;
    halp::hslider_i32<"RANSAC iterations", halp::irange{1, 100000, 1000}> iterations;
  } inputs;

  ProjectorCalibrationOutputs outputs;

  void operator()() noexcept
  {
    const auto& W = inputs.world.value;
    const auto& P = inputs.pixels.value;
    const auto key = std::make_tuple(
        W, P, inputs.distortion.value, inputs.method.value, inputs.threshold.value,
        inputs.iterations.value, inputs.size.value.x, inputs.size.value.y);
    if(m_solved && key == m_last)
      return;
    m_last = key;
    m_solved = true;

    std::vector<procam::Vec3> X;
    std::vector<procam::Vec2> x;
    const std::size_t n = std::min(W.size(), P.size());
    X.reserve(n);
    x.reserve(n);
    for(std::size_t i = 0; i < n; i++)
    {
      X.emplace_back(W[i][0], W[i][1], W[i][2]);
      x.emplace_back(P[i][0], P[i][1]);
    }

    outputs.world.value.assign(W.begin(), W.begin() + n);
    outputs.pixels.value.assign(P.begin(), P.begin() + n);

    procam::Options opt;
    opt.distortion = inputs.distortion.value;
    opt.ransac = inputs.method.value == ProjectorSolveMethod::RANSAC;
    opt.ransacThreshold = inputs.threshold.value;
    opt.ransacIterations = inputs.iterations.value;
    outputs.publish(
        procam::solve(X, x, opt), inputs.size.value.x, inputs.size.value.y);
  }

private:
  std::tuple<
      std::vector<std::array<float, 3>>, std::vector<std::array<float, 2>>, bool,
      ProjectorSolveMethod, float, int, int, int>
      m_last;
  bool m_solved{};
};
}
