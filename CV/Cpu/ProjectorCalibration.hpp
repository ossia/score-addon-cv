#pragma once

#include <CV/Support/ProjectorModel.hpp>
#include <halp/controls.hpp>
#include <halp/meta.hpp>

#include <array>
#include <functional>
#include <string>
#include <tuple>
#include <vector>

namespace cv
{
enum class ProjectorSolveMethod
{
  LeastSquares,
  RANSAC
};

//! What a projector calibration object hands its worker: the solve runs off
//! the processing thread.
struct ProjectorSolveJob
{
  std::vector<procam::Vec3> X;
  std::vector<procam::Vec2> x;
  procam::Options opt;
  int width{}, height{};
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
  halp::val_port<"Error", std::string> error;

  void publish(const ProjectorSolveJob& job, const procam::Result& r)
  {
    world.value.resize(job.X.size());
    pixels.value.resize(job.x.size());
    for(std::size_t i = 0; i < job.X.size(); i++)
      world.value[i] = {float(job.X[i].x()), float(job.X[i].y()), float(job.X[i].z())};
    for(std::size_t i = 0; i < job.x.size(); i++)
      pixels.value[i] = {float(job.x[i].x()), float(job.x[i].y())};
    resolution.value = {float(job.width), float(job.height)};
    error.value = r.error;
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

  struct worker
  {
    std::function<void(ProjectorSolveJob)> request;
    static std::function<void(ProjectorCalibration&)> work(ProjectorSolveJob job)
    {
      auto r = procam::solve(job.X, job.x, job.opt);
      return [job = std::move(job), r = std::move(r)](ProjectorCalibration& self) {
        self.m_busy = false;
        self.outputs.publish(job, r);
      };
    }
  } worker;

  void operator()() noexcept
  {
    const auto& W = inputs.world.value;
    const auto& P = inputs.pixels.value;
    const auto params = std::make_tuple(
        inputs.distortion.value, inputs.method.value, inputs.threshold.value,
        inputs.iterations.value, inputs.size.value.x, inputs.size.value.y);
    if(!m_solved || params != m_params || W != m_world || P != m_pixels)
    {
      m_params = params;
      m_world = W;
      m_pixels = P;
      m_solved = true;
      m_dirty = true;
    }
    if(!m_dirty || m_busy)
      return;
    m_dirty = false;

    ProjectorSolveJob job;
    const std::size_t n = std::min(m_world.size(), m_pixels.size());
    job.X.reserve(n);
    job.x.reserve(n);
    for(std::size_t i = 0; i < n; i++)
    {
      job.X.emplace_back(m_world[i][0], m_world[i][1], m_world[i][2]);
      job.x.emplace_back(m_pixels[i][0], m_pixels[i][1]);
    }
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
  std::vector<std::array<float, 3>> m_world;
  std::vector<std::array<float, 2>> m_pixels;
  std::tuple<bool, ProjectorSolveMethod, float, int, int, int> m_params;
  bool m_solved{};
  bool m_dirty{};
  bool m_busy{};
};
}
