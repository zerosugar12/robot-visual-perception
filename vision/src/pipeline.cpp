// Native pipeline shared by the ROS process and offline Python experiments.
#include <pybind11/pybind11.h>
#include "strip.hpp"

#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {
using std::string;
using vision::strip;
using Terms = std::vector<string>;
using Point = std::array<double, 3>;
using Box = std::array<int, 4>;
using Detections = std::vector<std::tuple<Box, double, string>>;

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

// Vocabulary and functional queries.
string lower(string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return text;
}

void append_unique(Terms &terms, const string &name) {
  if (std::find(terms.begin(), terms.end(), name) == terms.end()) terms.push_back(name);
}

Terms parse_terms(const string &target, const string &response) {
  static const std::regex separator("[,;\n]");
  static const std::regex bullet(R"(^(?:[-*]|[0-9]+[.)])\s*)");
  static const std::regex article("^(?:an?|the) ");
  static const std::regex noun("[a-z][a-z-]*(?: [a-z][a-z-]*){0,3}");
  const auto text = lower(response);
  Terms terms{target};
  for (std::sregex_token_iterator it(text.begin(), text.end(), separator, -1), end;
       it != end && terms.size() < 6; ++it) {
    auto name = std::regex_replace(strip(it->str()), bullet, "");
    name = std::regex_replace(strip(name, " .\""), article, "");
    if (name.size() <= 42 && std::regex_match(name, noun)) append_unique(terms, name);
  }
  return terms;
}

Terms scene_terms(const Terms &terms, const string &scene) {
  static const std::regex prefix("^(?:there is |there are |i see )");
  static const std::regex conjunction(" and ");
  auto phrases = std::regex_replace(lower(scene), prefix, "");
  const auto extra = parse_terms(terms.at(0), std::regex_replace(phrases, conjunction, ","));
  Terms result;
  for (const auto &term : terms) append_unique(result, term);
  for (const auto &term : extra) append_unique(result, term);
  if (result.size() > 9) result.resize(9);
  return result;
}

Terms detection_terms(const string &query, const string &scene) {
  if (query == "book") return {"book", "can", "soda can", "bottle"};
  return scene_terms({query}, scene);
}

bool reject_proposal(const string &query, const string &label) {
  return query == "book" && label != "book";
}

using Words = std::set<string>;
Words functional_terms(const string &query) {
  static const Words stop{"something","that","i","can","use","used","to","with","from",
                          "the","my","a","an","for"};
  Words result;
  if (query.rfind("something ", 0) != 0) return result;
  std::istringstream stream(query);
  for (string word; stream >> word;) if (!stop.count(word)) result.insert(word);
  return result;
}

Words words_in(const string &text) {
  static const std::regex word("[a-z]+");
  const auto s = lower(text);
  Words words;
  for (std::sregex_iterator it(s.begin(), s.end(), word), end; it != end; ++it)
    words.insert(it->str());
  return words;
}

bool purpose_matches(const string &query, const string &evidence) {
  auto words = words_in(evidence);
  for (auto negative : {"no","not","cannot","unclear","unknown","maybe","never"})
    if (words.count(negative)) return false;
  auto terms = functional_terms(query);
  for (const auto &term : terms) {
    auto stem = term.substr(0, term.find_last_not_of('e') + 1);
    if (!words.count(term) && !words.count(term+"ing") && !words.count(stem+"ing")) return false;
  }
  return !terms.empty();
}

// Detector boxes use xyxy. Verified regions expose xywh to the ROS service.
struct Region {
  Box box;
  py::object crop;
  Point point;
  double score;
  string label;
};

bool is_flat(int width, int height) { return width >= 2 * height; }

py::object crop_image(py::object rgb, Box box, int pad) {
  const auto [x, y, right, bottom] = box;
  return rgb[py::make_tuple(py::slice(std::max(0,y-pad), bottom+pad, 1),
                            py::slice(std::max(0,x-pad), right+pad, 1))];
}

py::object proposal_crop(py::object rgb, Box box, const string &query) {
  const int w = box[2]-box[0], h = box[3]-box[1], span = std::max(w,h);
  int pad = span / 8;
  if (query == "tissue box") pad = static_cast<int>(span * .4);
  else if (query == "book" && is_flat(w,h)) pad = span / 4;
  return crop_image(rgb, box, pad);
}

std::vector<Region> candidates(py::object rgb, py::buffer depth, const std::vector<double> &k,
                               const Detections &detections, const string &query) {
  std::vector<Region> regions;
  for (const auto &[box, score, label] : detections) {
    auto point = project(depth, k, box);
    if (!point) continue;
    const auto [x,y,r,b] = box;
    regions.push_back({{x,y,r-x,b-y}, proposal_crop(rgb,box,query), *point, score, label});
  }
  return regions;
}

bool overlaps_book(Box a, Box b) {
  const auto area = [](Box box) { return double(box[2]-box[0]) * (box[3]-box[1]); };
  double overlap = 1;
  for (int i : {0,1})
    overlap *= std::max(0, std::min(a[i+2],b[i+2]) - std::max(a[i],b[i]));
  const auto total = area(a) + area(b) - overlap;
  return total > 0 && overlap / total >= .5;
}

std::pair<double,double> rank_region(Box box, Point p, double score, const string &selector) {
  const double center = box[0] + box[2] / 2.;
  if (selector == "leftmost") return {center, 0};
  if (selector == "rightmost") return {-center, 0};
  return {std::hypot(p[0], p[1], p[2]), -score};
}

// VLM verification is based on the requested object, independent of the proposal label.
string normalize(const string &answer) {
  auto text = lower(strip(answer));
  text.erase(text.find_last_not_of(".!") + 1);
  return text;
}

bool grounded(const string &answer) { return normalize(answer) == "yes"; }

bool verify_object(py::object ask, py::object crop, const string &query, bool flat) {
  auto question = [&](const string &prompt) { return ask(crop, prompt).cast<string>(); };
  if (query.empty()) throw py::value_error("Specify a target");
  if (query != "book" && query != "can" && query != "tissue box") {
    const string article = string("aeiou").find(query[0]) == string::npos ? "a" : "an";
    return grounded(question("Is this " + article + " " + query + "? Answer yes or no."));
  }
  const auto prompt = flat && query == "book"
      ? "What is in the center of the image: a flat book, a tissue box, a drink can, "
        "a bottle, furniture, or none of these? Answer with the object name only."
      : "Which object is in the center: a book, a soda can, a bottle, a tissue box, "
        "furniture, or none of these? Answer with the object name only.";
  static const std::regex article("^(?:an?|the) ");
  const auto choice = std::regex_replace(normalize(question(prompt)), article, "");
  if (query == "book") return choice == "book" || (flat && choice == "flat book");
  if (query == "tissue box")
    return choice == query && (!flat || grounded(question("Is this a tissue box? Answer yes or no.")));
  if (choice == "can" || choice == "soda can") return true;
  auto description = lower(strip(question("What is the main object? Read any visible text and describe its shape.")));
  auto words = words_in(description);
  for (auto negative : {"not","no","maybe","bottle","cannot","unclear"})
    if (words.count(negative)) return false;
  static const std::regex can(R"(\bcan[.!]?$)");
  return std::regex_search(description, can) || (choice == "soda" && words.count("soda"));
}

class VisionPipeline {
 public:
  py::object grounder, ask, book_grounder = py::none();

  VisionPipeline(py::object detector, py::object verifier)
      : grounder(detector), ask(verifier) {}

  bool verify_crop(py::object crop, const string &query, bool flat = false) const {
    if (functional_terms(query).empty()) return verify_object(ask, crop, query, flat);
    auto purpose = ask(crop, "Find " + query + ". What is the object and what is its purpose?");
    if (!purpose_matches(query, purpose.cast<string>())) return false;
    return purpose_matches(query, ask(crop, "What can you do with this object?").cast<string>());
  }

  double score_image(py::object image, const string &target) const {
    const bool functional = !functional_terms(target).empty();
    const auto scene = functional ? ask(image, "List visible objects, separated by commas.").cast<string>() : "";
    auto terms = detection_terms(target, scene);
    double best = 0;
    for (const auto &[box, score, label] : detect(grounder, image, terms)) {
      if (functional) {
        auto crop = crop_image(image, box, 0);
        auto shape = crop.attr("shape").cast<std::vector<int>>();
        if (std::min(shape.at(0), shape.at(1)) < 4 || !verify_crop(crop, target)) continue;
      } else if (reject_proposal(target, label)) continue;
      best = std::max(best, score);
    }
    return best;
  }

  py::tuple locate(py::object image, py::buffer depth, const std::vector<double> &k,
                   const string &target, const Terms &references, const string &relation,
                   const string &selector, const string &scene) {
    if (!relation.empty() && references.size() != (relation == "between" ? 2u : 1u))
      throw py::value_error("Check the number of reference objects.");
    string evidence = scene;
    Terms queries{target};
    for (const auto &ref : references) append_unique(queries, ref);
    std::map<string, std::vector<Region>> verified;
    for (const auto &query : queries) {
      auto proposals = propose(image, query, scene);
      auto &matches = verified[query];
      for (const auto &region : candidates(image, depth, k, proposals, query)) {
        if (reject_proposal(query, region.label)) continue;
        auto description = ask(region.crop, "Describe the object and its colors briefly.").cast<string>();
        evidence += " " + description;
        const bool accepted = verify_crop(region.crop, query, is_flat(region.box[2], region.box[3]));
        std::cout << "Detector " << query << " (" << region.label << ") score=" << region.score
                  << ", verified=" << (accepted ? "True" : "False") << std::endl;
        if (accepted) matches.push_back(region);
      }
      if (matches.empty()) return py::make_tuple(py::none(), evidence);
    }
    const Region *best = nullptr;
    auto rank = [&](const Region &r) { return rank_region(r.box, r.point, r.score, selector); };
    auto matches_relation = [&](const Point &point) {
      if (relation.empty()) return true;
      for (const auto &a : verified.at(references[0])) {
        if (relation != "between") {
          if (related(point, relation, {a.point})) return true;
        } else {
          for (const auto &b : verified.at(references[1]))
            if (related(point, relation, {a.point, b.point})) return true;
        }
      }
      return false;
    };
    for (const auto &candidate : verified.at(target))
      if (matches_relation(candidate.point) && (!best || rank(candidate) < rank(*best)))
        best = &candidate;
    if (!best) return py::make_tuple(py::none(), evidence);
    return py::make_tuple(py::cast(*best, py::return_value_policy::copy), evidence);
  }

 private:
  static Detections detect(py::object model, py::object image, const Terms &terms) {
    return model.attr("detect")(image, py::tuple(py::cast(terms))).cast<Detections>();
  }

  Detections propose(py::object image, const string &query, const string &scene) {
    auto terms = detection_terms(query, scene);
    const auto start = std::chrono::steady_clock::now();
    auto boxes = detect(grounder, image, terms);
    std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "Detection for " << query << ": " << boxes.size() << " proposals in "
              << elapsed.count() << " s" << std::endl;
    if (query != "book") return boxes;
    auto models = py::module_::import("vision.detector");
    auto book = [](const auto &item) { return std::get<2>(item) == "book"; };
    if (!py::isinstance(grounder, models.attr("YoloWorldGrounder")) ||
        std::none_of(boxes.begin(), boxes.end(), book)) return boxes;
    // Confirm YOLO book proposals against an independent OWL-ViT box.
    if (book_grounder.is_none()) book_grounder = models.attr("Grounder")();
    auto refs = detect(book_grounder, image, terms);
    boxes.erase(std::remove_if(boxes.begin(), boxes.end(), [&](const auto &box) {
      return std::none_of(refs.begin(), refs.end(), [&](const auto &ref) {
        return book(ref) && overlaps_book(std::get<0>(box), std::get<0>(ref));
      });
    }), boxes.end());
    return boxes;
  }
};

class VisionRuntime {
 public:
  VisionRuntime(const string &model, int edge, const string &weights)
      : vlm_(py::module_::import("vision.vlm").attr("SmolVLM")(model, edge)),
        weights_(py::module_::import("pathlib").attr("Path")(weights)) {}

  py::object ask_rgb(py::object image, const string &question) const {
    return vlm_.attr("ask_rgb")(image, question);
  }

  std::shared_ptr<VisionPipeline> get_pipeline(const string &detector, double threshold) {
    if (detector != "owlvit" && detector != "yolo-world")
      throw py::value_error("Expected owlvit or yolo-world");
    if (threshold == 0) threshold = models_.attr("CONFIG")[detector.c_str()]["threshold"].cast<double>();
    if (!pipeline_ || detector != detector_ || threshold != threshold_) {
      auto model = detector == "owlvit" ? models_.attr("Grounder")(threshold)
                                        : models_.attr("YoloWorldGrounder")(threshold, weights_);
      pipeline_ = std::make_shared<VisionPipeline>(model, vlm_.attr("ask_rgb"));
      detector_ = detector;
      threshold_ = threshold;
    }
    return pipeline_;
  }

  double score(py::object image, const string &target, const string &detector, double threshold) {
    return get_pipeline(detector, threshold)->score_image(image, target);
  }

  py::tuple locate(py::object image, py::buffer depth, const std::vector<double> &k,
                   const string &target, const string &surface, const Terms &references,
                   const string &relation, const string &selector, const string &detector,
                   double threshold) {
    auto pipeline = get_pipeline(detector, threshold);
    auto scene = ask_rgb(image, "What objects are visible on the " + surface +
                         "? Describe them from left to right.").cast<string>();
    return pipeline->locate(image, depth, k, target, references, relation, selector, scene);
  }

 private:
  py::module_ models_ = py::module_::import("vision.detector");
  py::object vlm_, weights_;
  string detector_;
  double threshold_ = 0;
  std::shared_ptr<VisionPipeline> pipeline_;
};
template<class... Args>
auto as_tuple(Terms (*fn)(Args...)) {
  return [fn](Args... args) { return py::tuple(py::cast(fn(args...))); };
}
}  // namespace

// Keep the Python evaluation API available without starting a ROS node.
PYBIND11_MODULE(pipeline, m) {
  using namespace pybind11::literals;
  m.def("project", &project);
  m.def("parse_terms", as_tuple(&parse_terms));
  m.def("scene_terms", as_tuple(&scene_terms));
  m.def("detection_terms", as_tuple(&detection_terms));
  m.def("purpose_matches", &purpose_matches);
  m.def("reject_proposal", &reject_proposal);
  m.def("grounded", &grounded);
  m.def("is_flat", &is_flat);
  m.def("proposal_crop", &proposal_crop);
  m.def("verify_object", &verify_object, "ask"_a, "crop"_a, "query"_a, "flat"_a=false);
  m.def("candidates", &candidates, "rgb"_a, "depth"_a, "k"_a, "detections"_a, "query"_a="");
  m.def("related", [](py::object target, string relation, py::iterable refs) {
    std::vector<Point> points;
    for (auto ref : refs) points.push_back(ref.attr("point").cast<Point>());
    return related(target.attr("point").cast<Point>(), relation, points);
  });
  m.def("select_region", [](std::vector<py::object> matches, string selector) {
    if (matches.empty()) throw py::value_error("No regions");
    auto rank = [&](const py::object &r) {
      return rank_region(r.attr("box").cast<Box>(), r.attr("point").cast<Point>(),
                         r.attr("score").cast<double>(), selector);
    };
    return *std::min_element(matches.begin(), matches.end(),
        [&](const auto &a, const auto &b) { return rank(a) < rank(b); });
  });
  py::class_<Region>(m, "Region")
      .def_property_readonly("box", [](const Region &r) { return py::tuple(py::cast(r.box)); })
      .def_property_readonly("point", [](const Region &r) { return py::tuple(py::cast(r.point)); })
      .def_readonly("crop", &Region::crop)
      .def_readonly("score", &Region::score)
      .def_readonly("label", &Region::label);
  py::class_<VisionPipeline, std::shared_ptr<VisionPipeline>>(m, "VisionPipeline")
      .def(py::init<py::object,py::object>(), "grounder"_a, "ask"_a)
      .def_readwrite("book_grounder", &VisionPipeline::book_grounder)
      .def("verify_crop", &VisionPipeline::verify_crop, "crop"_a, "query"_a, "flat"_a=false)
      .def("score_image", &VisionPipeline::score_image)
      .def("locate", &VisionPipeline::locate, "image"_a, "meters"_a, "k"_a, "target"_a,
           "references"_a=Terms{}, "relation"_a="", "selector"_a="nearest", "scene"_a="");
  py::class_<VisionRuntime>(m, "VisionRuntime")
      .def(py::init<string,int,string>())
      .def("ask_rgb", &VisionRuntime::ask_rgb)
      .def("get_pipeline", &VisionRuntime::get_pipeline)
      .def("score", &VisionRuntime::score)
      .def("locate", &VisionRuntime::locate);
}
