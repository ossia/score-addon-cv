// Projector calibration (DLT + Levenberg-Marquardt), its texture front-end and
// RANSAC plane fitting, against synthetic projectors in the conventions of
// immersive-analysis/CONVENTIONS.md (OpenCV local frame, pixel centres at
// integers, worldFromProjector column-major).
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <CV/Cpu/PlaneFit.hpp>
#include <CV/Cpu/ProjectorCalibration.hpp>
#include <CV/Cpu/ProjectorCalibrationMaps.hpp>

#include <cmath>
#include <numeric>
#include <random>
#include <vector>

using Catch::Approx;
using namespace cv;

namespace
{
procam::Model groundTruth(bool distortion = false)
{
  procam::Model m;
  m.fx = 1650.;
  m.fy = 1630.;
  m.cx = 980.;
  m.cy = 610.;
  if(distortion)
  {
    m.k1 = -0.08;
    m.k2 = 0.02;
  }
  // Projector at (0.4, 1.2, 2.5) in world (+Y up), looking roughly at -Z,
  // slightly down and to the left: worldFromProjector = T * Ry * Rx * diag(1,-1,-1).
  Eigen::Matrix3d flip = Eigen::Vector3d(1., -1., -1.).asDiagonal();
  Eigen::Matrix3d wR = (Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitY())
                        * Eigen::AngleAxisd(-0.1, Eigen::Vector3d::UnitX()))
                           .toRotationMatrix()
                       * flip;
  const Eigen::Vector3d pos(0.4, 1.2, 2.5);
  m.R = wR.transpose();
  m.t = -m.R * pos;
  return m;
}

// Points on two walls of a corner and the floor, in front of the projector.
std::vector<Eigen::Vector3d> cornerPoints(int n, uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(-1.5, 1.5), h(0., 2.4);
  std::vector<Eigen::Vector3d> pts;
  for(int i = 0; i < n; i++)
  {
    switch(i % 3)
    {
      case 0:
        pts.emplace_back(u(rng), h(rng), -1.5);
        break;
      case 1:
        pts.emplace_back(-1.5, h(rng), u(rng) - 0.2);
        break;
      default:
        pts.emplace_back(u(rng), 0., u(rng) - 0.2);
        break;
    }
  }
  return pts;
}

void project(
    const procam::Model& m, const std::vector<Eigen::Vector3d>& X,
    std::vector<Eigen::Vector3d>& Xin, std::vector<Eigen::Vector2d>& x, double noise,
    uint32_t seed)
{
  std::mt19937 rng(seed);
  std::normal_distribution<double> g(0., noise > 0. ? noise : 1.);
  for(auto& p : X)
  {
    Eigen::Vector2d px;
    if(!m.project(p, px) || px.x() < -0.5 || px.y() < -0.5 || px.x() > 1919.5
       || px.y() > 1079.5)
      continue;
    Xin.push_back(p);
    x.push_back(px + (noise > 0. ? Eigen::Vector2d(g(rng), g(rng)) : Eigen::Vector2d::Zero()));
  }
}

void checkModel(const procam::Model& got, const procam::Model& gt, double eps)
{
  CHECK(got.fx == Approx(gt.fx).epsilon(eps));
  CHECK(got.fy == Approx(gt.fy).epsilon(eps));
  CHECK(got.cx == Approx(gt.cx).margin(eps * 1000.));
  CHECK(got.cy == Approx(gt.cy).margin(eps * 1000.));
  CHECK((got.position() - gt.position()).norm() < eps * 10.);
  CHECK((got.R - gt.R).norm() < eps * 10.);
}
}

TEST_CASE("Procam: exact correspondences recover intrinsics and pose", "[procam]")
{
  const auto gt = groundTruth();
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> x;
  project(gt, cornerPoints(60, 1), X, x, 0., 0);
  REQUIRE(X.size() >= 20);

  const auto r = procam::solve(X, x);
  REQUIRE(r.ok);
  CHECK(r.rms < 1e-6);
  CHECK(r.inliers == int(X.size()));
  checkModel(r.model, gt, 1e-6);
}

TEST_CASE("Procam: noisy correspondences, LM beats the DLT", "[procam]")
{
  const auto gt = groundTruth();
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> x;
  project(gt, cornerPoints(400, 2), X, x, 0.5, 3);

  std::vector<int> all(X.size());
  std::iota(all.begin(), all.end(), 0);
  procam::Mat34 P;
  procam::Model dltOnly;
  REQUIRE(procam::dlt(X, x, all, P));
  REQUIRE(procam::decompose(P, dltOnly));
  const double dltRms = procam::rms(dltOnly, X, x, all);

  const auto r = procam::solve(X, x);
  REQUIRE(r.ok);
  CHECK(r.rms <= dltRms + 1e-9);
  CHECK(r.rms < 0.75);
  checkModel(r.model, gt, 5e-3);
}

TEST_CASE("Procam: radial distortion is estimated when asked", "[procam]")
{
  const auto gt = groundTruth(true);
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> x;
  project(gt, cornerPoints(500, 4), X, x, 0., 0);

  procam::Options plain;
  const auto without = procam::solve(X, x, plain);
  procam::Options opt;
  opt.distortion = true;
  const auto with = procam::solve(X, x, opt);
  REQUIRE(with.ok);
  CHECK(with.rms < 1e-3);
  CHECK(with.rms < without.rms);
  CHECK(with.model.k1 == Approx(gt.k1).margin(2e-3));
  CHECK(with.model.k2 == Approx(gt.k2).margin(5e-3));
  checkModel(with.model, gt, 1e-4);
}

TEST_CASE("Procam: RANSAC rejects gross outliers", "[procam]")
{
  const auto gt = groundTruth();
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> x;
  project(gt, cornerPoints(300, 5), X, x, 0.3, 6);
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> px(0., 1900.);
  std::vector<int> bad;
  for(std::size_t i = 0; i < X.size(); i += 5)
  {
    x[i] = {px(rng), px(rng) * 0.5};
    bad.push_back(int(i));
  }

  const auto ls = procam::solve(X, x);
  procam::Options opt;
  opt.ransac = true;
  opt.ransacThreshold = 3.;
  const auto r = procam::solve(X, x, opt);
  REQUIRE(r.ok);
  CHECK(r.rms < 1.);
  CHECK((!ls.ok || ls.rms > 10. * r.rms));
  for(int i : bad)
    CHECK(r.mask[i] == 0);
  CHECK(r.inliers >= int(X.size() - bad.size()) - 3);
  checkModel(r.model, gt, 5e-3);
}

TEST_CASE("Procam: coplanar and too few points are refused", "[procam]")
{
  const auto gt = groundTruth();
  std::vector<Eigen::Vector3d> plane;
  for(int i = 0; i < 30; i++)
    plane.emplace_back(-1. + 0.07 * i, 0.3 + 0.05 * (i % 7), -1.5);
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> x;
  project(gt, plane, X, x, 0., 0);
  CHECK_FALSE(procam::solve(X, x).ok);

  X.resize(5);
  x.resize(5);
  CHECK_FALSE(procam::solve(X, x).ok);
}

TEST_CASE("Procam: object outputs follow CONVENTIONS", "[procam]")
{
  const auto gt = groundTruth();
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> x;
  project(gt, cornerPoints(80, 8), X, x, 0., 0);

  ProjectorCalibration obj;
  for(std::size_t i = 0; i < X.size(); i++)
  {
    obj.inputs.world.value.push_back({float(X[i].x()), float(X[i].y()), float(X[i].z())});
    obj.inputs.pixels.value.push_back({float(x[i].x()), float(x[i].y())});
  }
  obj();
  REQUIRE(obj.outputs.valid.value);
  const auto& k = obj.outputs.intrinsics.value;
  CHECK(k[0] == Approx(gt.fx).epsilon(1e-3));
  CHECK(k[2] == Approx(gt.cx).margin(1.));

  // worldFromProjector maps the projector-local ray of pixel (u, v) through
  // the world point that projects there.
  const auto M = procam::fromColumnMajor(obj.outputs.pose.value);
  for(std::size_t i = 0; i < X.size(); i += 7)
  {
    const Eigen::Vector3d ray(
        (x[i].x() - k[2]) / k[0], (x[i].y() - k[3]) / k[1], 1.);
    const Eigen::Vector3d o = M.topRightCorner<3, 1>();
    const Eigen::Vector3d d = (M.topLeftCorner<3, 3>() * ray).normalized();
    const Eigen::Vector3d toP = X[i] - o;
    CHECK((toP - toP.dot(d) * d).norm() < 1e-3);
    CHECK(toP.dot(d) > 0.);
  }
  for(int c = 0; c < 4; c++)
  {
    const auto& col = c == 0   ? obj.outputs.m0.value
                      : c == 1 ? obj.outputs.m1.value
                      : c == 2 ? obj.outputs.m2.value
                               : obj.outputs.m3.value;
    for(int r = 0; r < 4; r++)
      CHECK(col[r] == obj.outputs.pose.value[c * 4 + r]);
  }
  CHECK(obj.outputs.pose.value[15] == 1.f);
  CHECK(obj.outputs.resolution.value.x == 1920.f);
}

TEST_CASE("Procam: correspondences from decoded and positions maps", "[procam]")
{
  // A depth camera with its own pinhole next to the projector, in the bench
  // orientation of CONVENTIONS (world = (x, -y, -z) of the camera frame).
  const auto gt = groundTruth();
  const int cw = 160, ch = 120;
  const double cfx = 140., cfy = 140., ccx = 79.5, ccy = 59.5;
  Eigen::Matrix4d worldFromCamera = procam::fromColumnMajor(procam::openCvToWorld);
  worldFromCamera.topRightCorner<3, 1>() = Eigen::Vector3d(0.3, 1.0, 2.4);
  const Eigen::Vector3d o = worldFromCamera.topRightCorner<3, 1>();

  std::vector<float> decoded(cw * ch * 4, 0.f), positions(cw * ch * 4, 0.f);
  for(int y = 0; y < ch; y++)
    for(int xx = 0; xx < cw; xx++)
    {
      const Eigen::Vector3d ray((xx - ccx) / cfx, (y - ccy) / cfy, 1.);
      const Eigen::Vector3d dirW = worldFromCamera.topLeftCorner<3, 3>() * ray;
      // Corner walls x = -1.5, z = -1.5 and floor y = 0, nearest hit.
      double best = 1e9;
      if(dirW.z() < 0.)
        best = std::min(best, (-1.5 - o.z()) / dirW.z());
      if(dirW.x() < 0.)
        best = std::min(best, (-1.5 - o.x()) / dirW.x());
      if(dirW.y() < 0.)
        best = std::min(best, -o.y() / dirW.y());
      if(best > 1e8)
        continue;
      const Eigen::Vector3d pw = o + best * dirW;
      const Eigen::Vector3d pc = best * ray;
      float* p = &positions[(y * cw + xx) * 4];
      p[0] = float(pc.x());
      p[1] = float(pc.y());
      p[2] = float(pc.z());
      p[3] = 1.f;
      Eigen::Vector2d px;
      if(gt.project(pw, px) && px.x() > 0 && px.y() > 0 && px.x() < 1919 && px.y() < 1079)
      {
        float* d = &decoded[(y * cw + xx) * 4];
        d[0] = float(std::round(px.x()));
        d[1] = float(std::round(px.y()));
        d[2] = 0.8f;
        d[3] = 1.f;
      }
    }

  ProjectorCalibrationMaps obj;
  obj.inputs.decoded.texture.bytes = decoded.data();
  obj.inputs.decoded.texture.width = cw;
  obj.inputs.decoded.texture.height = ch;
  obj.inputs.positions.texture.bytes = positions.data();
  obj.inputs.positions.texture.width = cw;
  obj.inputs.positions.texture.height = ch;
  obj.inputs.samples.value = 3000;
  obj.inputs.world_from_camera.value = procam::toColumnMajor(worldFromCamera);
  obj.inputs.min_confidence.value = 0.1f;
  obj.inputs.solve.value = halp::impulse_type{};
  obj();

  INFO("correspondences: " << obj.outputs.world.value.size());
  REQUIRE(obj.outputs.valid.value);
  CHECK(obj.outputs.world.value.size() > 500);
  CHECK(obj.outputs.rms.value < 0.6f);
  const auto& k = obj.outputs.intrinsics.value;
  CHECK(k[0] == Approx(gt.fx).epsilon(0.01));
  CHECK(k[1] == Approx(gt.fy).epsilon(0.01));
  CHECK(k[2] == Approx(gt.cx).margin(10.));
  CHECK(k[3] == Approx(gt.cy).margin(10.));
  CHECK(obj.outputs.position.value.x == Approx(0.4).margin(0.02));
  CHECK(obj.outputs.position.value.y == Approx(1.2).margin(0.02));
  CHECK(obj.outputs.position.value.z == Approx(2.5).margin(0.02));
}

TEST_CASE("PlaneFit: a corner's walls and floor", "[planefit]")
{
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> u(-1.4, 1.4), h(0., 2.4);
  std::normal_distribution<double> g(0., 0.003);
  std::vector<Eigen::Vector3d> pts;
  for(int i = 0; i < 3000; i++)
    pts.emplace_back(u(rng), h(rng), -1.5 + g(rng));
  for(int i = 0; i < 2000; i++)
    pts.emplace_back(-1.5 + g(rng), h(rng), u(rng));
  for(int i = 0; i < 1000; i++)
    pts.emplace_back(u(rng), g(rng), u(rng));
  for(int i = 0; i < 200; i++)
    pts.emplace_back(u(rng), h(rng), u(rng));

  planes::Options opt;
  opt.maxPlanes = 4;
  opt.threshold = 0.01;
  opt.minInliers = 300;
  const auto found = planes::fitPlanes(pts, Eigen::Vector3d(0., 1.6, 0.), opt);
  REQUIRE(found.size() == 3);

  CHECK(found[0].inliers >= 2900);
  CHECK(found[0].n.z() == Approx(1.).margin(0.01));
  CHECK(found[0].d == Approx(1.5).margin(0.01));
  CHECK(found[1].n.x() == Approx(1.).margin(0.01));
  CHECK(found[1].d == Approx(1.5).margin(0.01));
  CHECK(found[2].n.y() == Approx(1.).margin(0.01));
  CHECK(found[2].d == Approx(0.).margin(0.01));
  for(auto& p : found)
    CHECK(p.n.dot(Eigen::Vector3d(0., 1.6, 0.)) + p.d > 0.);
}

TEST_CASE("PlaneFit: object on a positions texture", "[planefit]")
{
  const int w = 64, h = 48;
  std::vector<float> positions(w * h * 4, 0.f);
  for(int y = 0; y < h; y++)
    for(int x = 0; x < w; x++)
    {
      float* p = &positions[(y * w + x) * 4];
      const float X = (x - 31.5f) / 30.f;
      const float Y = (y - 23.5f) / 30.f;
      p[0] = X * 2.f;
      p[1] = Y * 2.f;
      p[2] = 2.f + 0.5f * X;
      p[3] = 1.f;
    }

  PlaneFit obj;
  obj.inputs.positions.texture.bytes = positions.data();
  obj.inputs.positions.texture.width = w;
  obj.inputs.positions.texture.height = h;
  obj.inputs.max_planes.value = 2;
  obj.inputs.min_inliers.value = 100;
  obj.inputs.threshold.value = 0.01f;
  obj.inputs.fit.value = halp::impulse_type{};
  obj();

  REQUIRE(obj.outputs.planes.value.size() == 1);
  const auto& pl = obj.outputs.plane0.value;
  // Camera frame z = 2 + 0.25 x  ->  world (x, -y, -z): -zw = 2 + 0.25 xw.
  const Eigen::Vector3d n = Eigen::Vector3d(0.25, 0., 1.).normalized();
  CHECK(pl[0] == Approx(n.x()).margin(1e-3));
  CHECK(pl[1] == Approx(0.).margin(1e-3));
  CHECK(pl[2] == Approx(n.z()).margin(1e-3));
  CHECK(pl[3] == Approx(2. * n.z()).margin(1e-3));
  CHECK(obj.outputs.inliers.value[0] == w * h);

  obj.inputs.samples.value = 2000;
  obj.inputs.fit.value = halp::impulse_type{};
  obj();
  REQUIRE(obj.outputs.inliers.value.size() == 1);
  CHECK(obj.outputs.inliers.value[0] == 2000);
}

TEST_CASE("Procam: the solve runs on the worker, one at a time", "[procam]")
{
  const auto gt = groundTruth();
  std::vector<Eigen::Vector3d> X;
  std::vector<Eigen::Vector2d> x;
  project(gt, cornerPoints(80, 8), X, x, 0., 0);

  ProjectorCalibration obj;
  for(std::size_t i = 0; i < X.size(); i++)
  {
    obj.inputs.world.value.push_back({float(X[i].x()), float(X[i].y()), float(X[i].z())});
    obj.inputs.pixels.value.push_back({float(x[i].x()), float(x[i].y())});
  }
  std::vector<ProjectorSolveJob> jobs;
  obj.worker.request = [&](ProjectorSolveJob j) { jobs.push_back(std::move(j)); };

  obj();
  REQUIRE(jobs.size() == 1);
  CHECK(!obj.outputs.valid.value);
  obj();
  CHECK(jobs.size() == 1);

  obj.inputs.pixels.value[0][0] += 0.5f;
  obj();
  CHECK(jobs.size() == 1);

  ProjectorCalibration::worker::work(std::move(jobs[0]))(obj);
  CHECK(obj.outputs.valid.value);
  CHECK(obj.outputs.error.value.empty());
  CHECK(obj.outputs.intrinsics.value[0] == Approx(gt.fx).epsilon(1e-3));
  obj();
  REQUIRE(jobs.size() == 2);
  CHECK(jobs[1].x[0].x() == Approx(x[0].x() + 0.5).margin(1e-3));
  obj();
  CHECK(jobs.size() == 2);

  ProjectorCalibration::worker::work(std::move(jobs[1]))(obj);
  obj.inputs.world.value.resize(3);
  obj.inputs.pixels.value.resize(3);
  obj();
  REQUIRE(jobs.size() == 3);
  ProjectorCalibration::worker::work(std::move(jobs[2]))(obj);
  CHECK(!obj.outputs.valid.value);
  CHECK(!obj.outputs.error.value.empty());
}

TEST_CASE("Procam pose only: exact, noisy, outliers, coplanar", "[procam][pose]")
{
  const auto gt = groundTruth();
  procam::Model known = gt;
  known.R = procam::Mat3::Identity();
  known.t = procam::Vec3::Zero();

  auto poseErr = [&](const procam::Model& m) {
    return std::pair{(m.position() - gt.position()).norm(), (m.R - gt.R).norm()};
  };

  SECTION("exact")
  {
    std::vector<Eigen::Vector3d> X;
    std::vector<Eigen::Vector2d> x;
    project(gt, cornerPoints(60, 21), X, x, 0., 0);
    const auto r = procam::solvePose(X, x, known);
    REQUIRE(r.ok);
    CHECK(r.rms < 1e-6);
    const auto [dp, dr] = poseErr(r.model);
    CHECK(dp < 1e-6);
    CHECK(dr < 1e-6);
    CHECK(r.model.fx == gt.fx);
  }
  SECTION("noisy")
  {
    std::vector<Eigen::Vector3d> X;
    std::vector<Eigen::Vector2d> x;
    project(gt, cornerPoints(400, 22), X, x, 0.5, 23);
    const auto r = procam::solvePose(X, x, known);
    REQUIRE(r.ok);
    CHECK(r.rms < 0.75);
    const auto [dp, dr] = poseErr(r.model);
    CHECK(dp < 2e-3);
    CHECK(dr < 1e-3);
  }
  SECTION("outliers with RANSAC")
  {
    std::vector<Eigen::Vector3d> X;
    std::vector<Eigen::Vector2d> x;
    project(gt, cornerPoints(300, 24), X, x, 0.3, 25);
    std::mt19937 rng(26);
    std::uniform_real_distribution<double> px(0., 1900.);
    for(std::size_t i = 0; i < X.size(); i += 4)
      x[i] = {px(rng), px(rng) * 0.5};
    procam::Options opt;
    opt.ransac = true;
    opt.ransacThreshold = 3.;
    const auto r = procam::solvePose(X, x, known, opt);
    REQUIRE(r.ok);
    CHECK(r.rms < 1.);
    for(std::size_t i = 0; i < X.size(); i += 4)
      CHECK(r.mask[i] == 0);
    const auto [dp, dr] = poseErr(r.model);
    CHECK(dp < 3e-3);
    CHECK(dr < 2e-3);
  }
  SECTION("coplanar points")
  {
    std::vector<Eigen::Vector3d> plane;
    std::mt19937 rng(27);
    std::uniform_real_distribution<double> u(-1.4, 1.4), h(0.1, 2.3);
    for(int i = 0; i < 200; i++)
      plane.emplace_back(u(rng), h(rng), -1.5);
    std::vector<Eigen::Vector3d> X;
    std::vector<Eigen::Vector2d> x;
    project(gt, plane, X, x, 0.2, 28);
    REQUIRE(X.size() > 50);
    procam::Options opt;
    opt.ransac = true;
    opt.ransacThreshold = 3.;
    const auto r = procam::solvePose(X, x, known, opt);
    REQUIRE(r.ok);
    CHECK(r.rms < 0.4);
    const auto [dp, dr] = poseErr(r.model);
    CHECK(dp < 5e-3);
    CHECK(dr < 2e-3);
  }
}
