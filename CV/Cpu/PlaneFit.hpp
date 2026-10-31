#pragma once

#include <CV/Support/PlaneFitting.hpp>
#include <CV/Support/ProjectorModel.hpp>
#include <halp/controls.hpp>
#include <halp/meta.hpp>
#include <halp/texture.hpp>

#include <array>
#include <functional>
#include <vector>

namespace cv
{
// Up to N planes (walls, floor, the faces of a corner) from a positions map or
// a point list, by sequential RANSAC with a least-squares refit. A plane is
// (n.xyz, d) with n . p + d = 0, n unit and turned toward the camera, as the
// ParametricSurface shader takes it.
struct PlaneFit
{
  halp_meta(name, "Plane fit");
  halp_meta(c_name, "cv_plane_fit");
  halp_meta(category, "Visuals/Computer Vision");
  halp_meta(author, "ossia score");
  halp_meta(
      description,
      "Up to N planes (n.xyz, d), n . p + d = 0, from a positions texture (RGBA32F, xyz "
      "in the camera frame, w = valid) moved to world by World from camera, or from a "
      "point list in world coordinates. Sequential RANSAC with a least-squares refit, "
      "in the background; normals face the camera.");
  halp_meta(uuid, "c3e85b1f-6d24-4a9e-b07c-2f1d8e4a6c95");

  struct
  {
    struct : halp::texture_input<"Positions", halp::rgba32f_texture>
    {
      bool request_readback{};
    } positions;
    struct
    {
      halp_meta(name, "Points");
      std::vector<std::array<float, 3>> value;
    } points;
    halp::val_port<"World from camera", std::array<float, 16>> world_from_camera{
        .value = procam::openCvToWorld};
    halp::spinbox_i32<"Max planes", halp::irange{1, 8, 4}> max_planes;
    halp::hslider_f32<"Threshold", halp::range{0.001f, 0.5f, 0.02f}> threshold;
    halp::spinbox_i32<"Iterations", halp::irange{10, 100000, 500}> iterations;
    halp::spinbox_i32<"Min inliers", halp::irange{3, 10000000, 200}> min_inliers;
    halp::spinbox_i32<"Samples", halp::irange{100, 10000000, 20000}> samples;
    halp::impulse_button<"Fit"> fit;
    halp::toggle<"Continuous"> continuous;
  } inputs;

  struct
  {
    struct
    {
      halp_meta(name, "Planes");
      std::vector<std::array<float, 4>> value;
    } planes;
    struct
    {
      halp_meta(name, "Inliers");
      std::vector<int> value;
    } inliers;
    halp::val_port<"Plane 0", std::array<float, 4>> plane0;
    halp::val_port<"Plane 1", std::array<float, 4>> plane1;
    halp::val_port<"Plane 2", std::array<float, 4>> plane2;
    halp::val_port<"Plane 3", std::array<float, 4>> plane3;
    halp::val_port<"Count", int> count;
  } outputs;

  struct Job
  {
    std::vector<Eigen::Vector3d> pts;
    Eigen::Vector3d viewpoint;
    planes::Options opt;
  };

  struct worker
  {
    std::function<void(Job)> request;
    static std::function<void(PlaneFit&)> work(Job job)
    {
      return [found = planes::fitPlanes(job.pts, job.viewpoint, job.opt)](PlaneFit& self) {
        self.m_busy = false;
        self.publish(found);
      };
    }
  } worker;

  void operator()() noexcept
  {
    if(inputs.fit)
      m_pending = true;
    const bool wanted = m_pending || inputs.continuous;
    const bool fromList = !inputs.points.value.empty();
    inputs.positions.request_readback = wanted && !fromList;
    const auto& t = inputs.positions.texture;
    if(!wanted || m_busy || (!fromList && !(t.bytes && t.width > 0 && t.height > 0)))
      return;
    m_pending = false;

    const Eigen::Matrix4d M = procam::fromColumnMajor(inputs.world_from_camera.value);
    Job job;
    job.viewpoint = M.topRightCorner<3, 1>();

    if(fromList)
    {
      job.pts.reserve(inputs.points.value.size());
      for(auto& p : inputs.points.value)
        job.pts.emplace_back(p[0], p[1], p[2]);
    }
    else
    {
      const std::size_t n = std::size_t(t.width) * t.height;
      auto usable = [&](const float* p) {
        return p[3] > 0.f && p[2] > 0.f && std::isfinite(p[0]) && std::isfinite(p[1])
               && std::isfinite(p[2]);
      };
      std::size_t valid = 0;
      for(std::size_t i = 0; i < n; i++)
        if(usable(t.bytes + i * 4))
          valid++;
      const std::size_t keep
          = std::min(valid, std::max<std::size_t>(1, inputs.samples.value));
      job.pts.reserve(keep);
      std::size_t k = 0, next = 0;
      for(std::size_t i = 0; i < n && job.pts.size() < keep; i++)
      {
        const float* p = t.bytes + i * 4;
        if(!usable(p) || k++ != next)
          continue;
        job.pts.push_back((M * Eigen::Vector4d(p[0], p[1], p[2], 1.)).head<3>());
        next = (job.pts.size() * valid) / keep;
      }
    }

    job.opt.maxPlanes = inputs.max_planes.value;
    job.opt.threshold = inputs.threshold.value;
    job.opt.iterations = inputs.iterations.value;
    job.opt.minInliers = inputs.min_inliers.value;
    if(worker.request)
    {
      m_busy = true;
      worker.request(std::move(job));
    }
    else
      worker::work(std::move(job))(*this);
  }

private:
  void publish(const std::vector<planes::Plane>& found)
  {
    outputs.planes.value.clear();
    outputs.inliers.value.clear();
    for(auto& p : found)
    {
      outputs.planes.value.push_back(
          {float(p.n.x()), float(p.n.y()), float(p.n.z()), float(p.d)});
      outputs.inliers.value.push_back(p.inliers);
    }
    const std::array<std::array<float, 4>*, 4> single{
        &outputs.plane0.value, &outputs.plane1.value, &outputs.plane2.value,
        &outputs.plane3.value};
    for(std::size_t i = 0; i < 4; i++)
      *single[i] = i < outputs.planes.value.size() ? outputs.planes.value[i]
                                                   : std::array<float, 4>{0.f, 0.f, 0.f, 0.f};
    outputs.count.value = int(found.size());
  }

  bool m_pending{};
  bool m_busy{};
};
}
