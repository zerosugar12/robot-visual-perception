// RGB-D grounding for ROS and offline evaluation.
#include <pybind11/pybind11.h>

#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {
using std::string;
using Terms = std::vector<string>;
using Point = std::array<double, 3>;
using Box = std::array<int, 4>;
using Detections = std::vector<std::pair<string, Box>>;

// Sample the central third of a proposal to limit background pixels.
template <typename T>
std::optional<double> median_depth(const py::buffer_info &depth, int x, int y, int w, int h) {
  const auto *data = static_cast<const char *>(depth.ptr);
  std::vector<double> valid;
  const auto count = static_cast<size_t>(w - 2 * (w / 3)) * (h - 2 * (h / 3));
  valid.reserve(count);
  for (int row = y + h / 3; row < y + h - h / 3; ++row) {
    for (int col = x + w / 3; col < x + w - w / 3; ++col) {
      T value;
      std::memcpy(&value, data + row * depth.strides[0] + col * depth.strides[1], sizeof(T));
      if (std::isfinite(value) && value > 0) valid.push_back(value);
    }
  }
  if (valid.empty() || valid.size() * 2 < count) return std::nullopt;
  auto mid = valid.begin() + valid.size() / 2;
  std::nth_element(valid.begin(), mid, valid.end());
  if (valid.size() % 2) return *mid;
  return (*mid + *std::max_element(valid.begin(), mid)) / 2;
}

std::optional<Point> project(py::buffer meters, const std::vector<double> &k, Box box) {
  const auto depth = meters.request();
  if (depth.ndim != 2 || k.size() < 6 || !(k[0] > 0 && k[4] > 0))
    throw py::value_error("Expected 2D depth and calibrated intrinsics");
  const auto [x, y, right, bottom] = box;
  if (x < 0 || y < 0 || right > depth.shape[1] || bottom > depth.shape[0] ||
      right <= x || bottom <= y) return std::nullopt;
  const int w = right - x, h = bottom - y;
  if (w < 4 || h < 4) return std::nullopt;
  std::optional<double> z;
  if (depth.format == py::format_descriptor<float>::format())
    z = median_depth<float>(depth, x, y, w, h);
  else if (depth.format == py::format_descriptor<double>::format())
    z = median_depth<double>(depth, x, y, w, h);
  else
    throw py::value_error("Depth must contain floating-point metres");
  if (!z) return std::nullopt;
  return Point{(x + w * .5 - k[2]) * *z / k[0], (y + h * .5 - k[5]) * *z / k[4], *z};
}

bool related(const Point &p, const string &relation, const std::vector<Point> &refs) {
  if (refs.size() != (relation == "between" ? 2u : 1u)) return false;
  const auto &a = refs[0];
  const double dx = p[0]-a[0], dy = p[1]-a[1], dz = p[2]-a[2];
  const double distance = std::hypot(dx, dy, dz);
  if (distance < .045) return false;
  if (relation == "between") {
    const auto &b = refs[1];
    const double x = b[0]-a[0], y = b[1]-a[1], z = b[2]-a[2];
    const double length = std::hypot(x, y, z);
    if (length < .1) return false;
    const double t = (dx*x + dy*y + dz*z) / (length*length);
    return .1 < t && t < .9 && std::hypot(dx-t*x, dy-t*y, dz-t*z) <= .10;
  }
  if (relation == "beside" || relation == "next to")
    return std::abs(dx) > .045 && std::abs(dz) < .20 && distance <= .50;
  if (relation == "left of") return dx < -.045;
  if (relation == "right of") return dx > .045;
  if (relation == "behind") return std::abs(dx) < .25 && dz > .08;
  if (relation == "in front of") return std::abs(dx) < .25 && dz < -.08;
  return false;
}

struct Region {
  string label;
  Box box;
  Point point;
};

py::tuple locate(py::object model, py::object image, py::buffer depth, const std::vector<double> &k,
                 const string &target, const Terms &references, const string &relation,
                 const string &selector) {
  if (references.size() != (relation.empty() ? 0u : relation == "between" ? 2u : 1u))
    throw py::value_error("Wrong number of references");
  auto detect = [&](const string &query, size_t *detected = nullptr,
                    size_t *projected = nullptr) {
    std::vector<Region> regions;
    for (const auto &[label, box] : model.attr("boxes")(image, query).cast<Detections>()) {
      if (detected) ++*detected;
      if (auto point = project(depth, k, box)) {
        if (projected) ++*projected;
        regions.push_back({label, box, *point});
      }
    }
    return regions;
  };
  std::map<string, std::vector<Region>> matches;
  size_t target_boxes = 0, target_points = 0;
  matches[target] = detect(target, &target_boxes, &target_points);
  if (matches.at(target).empty())
    return py::make_tuple(py::none(),
                          py::str(target_boxes ? "depth_invalid" : "not_found"));
  for (const auto &ref : references)
    if (!matches.count(ref)) matches[ref] = detect(ref);

  auto consistent = [&](const Region &r) {
    if (relation.empty()) return true;
    for (const auto &a : matches.at(references[0])) {
      if (relation != "between") {
        if (related(r.point, relation, {a.point})) return true;
      } else {
        for (const auto &b : matches.at(references[1]))
          if (related(r.point, relation, {a.point, b.point})) return true;
      }
    }
    return false;
  };
  auto rank = [&](const Region &r) {
    double x = (r.box[0] + r.box[2]) / 2.;
    if (selector == "leftmost") return x;
    if (selector == "rightmost") return -x;
    return std::hypot(r.point[0], r.point[1], r.point[2]);
  };
  const Region *best = nullptr;
  for (const auto &[query, regions] : matches) {
    if (query != target) continue;
    for (const auto &r : regions)
      if (consistent(r) && (!best || rank(r) < rank(*best))) best = &r;
  }
  if (!best) {
    const auto reason = !target_boxes ? "not_found"
                        : !target_points ? "depth_invalid"
                        : !relation.empty() ? "spatial_mismatch"
                        : "not_found";
    return py::make_tuple(py::none(), py::str(reason));
  }
  return py::make_tuple(py::cast(*best, py::return_value_policy::copy), py::str(""));
}
}  // namespace

PYBIND11_MODULE(pipeline, m) {
  m.def("project", &project);
  m.def("related", &related);
  py::class_<Region>(m, "Region")
      .def_readonly("label", &Region::label)
      .def_readonly("point", &Region::point)
      .def_property_readonly("box", [](const Region &r) {
        auto [x, y, right, bottom] = r.box;
        return Box{x, y, right-x, bottom-y};
      });
  m.def("locate", &locate, py::arg("model"), py::arg("image"), py::arg("depth"),
        py::arg("k"), py::arg("target"), py::arg("references"), py::arg("relation"),
        py::arg("selector"));
}
