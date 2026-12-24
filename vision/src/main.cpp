// Native pipeline shared by the ROS process and offline Python experiments.
#include <pybind11/stl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

namespace py = pybind11;
namespace {
using std::string;

string strip(const string &s, const string &chars = " \r\n\t") {
  const auto start = s.find_first_not_of(chars);
  if (start == string::npos) return {};
  return s.substr(start, s.find_last_not_of(chars) - start + 1);
}
}  // namespace

#ifdef VISION_PIPELINE_MODULE
#include <pybind11/pybind11.h>

#include <array>
#include <cstring>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <tuple>
#include <vector>

namespace {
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

#else  // ROS 2 executable
#include <pybind11/embed.h>

#include <vision/srv/ask.hpp>
#include <vision/srv/ask_image.hpp>
#include <vision/srv/locate.hpp>
#include <rclcpp/rclcpp.hpp>

#include <condition_variable>
#include <cstdlib>
#include <mutex>

using namespace std::chrono_literals;

namespace {
using namespace vision::srv;
using Image = sensor_msgs::msg::Image;
using Clock = std::chrono::steady_clock;

// Own the bytes even when inference retains a crop after the ROS callback.
py::bytes image_bytes(const Image &image, size_t bytes_per_pixel) {
  if (!image.width || !image.height || image.step < image.width * bytes_per_pixel ||
      image.data.size() != static_cast<size_t>(image.height) * image.step)
    throw std::invalid_argument("Invalid camera dimensions, row stride or data size");
  return py::bytes(reinterpret_cast<const char *>(image.data.data()), image.data.size());
}

py::object rgb_array(const Image &image) {
  if (image.encoding != "rgb8" && image.encoding != "bgr8")
    throw std::invalid_argument("Expected rgb8 or bgr8");
  auto numpy = py::module_::import("numpy");
  auto rgb = numpy.attr("ndarray")(py::make_tuple(image.height, image.width, 3), "uint8",
                                   image_bytes(image, 3), 0, py::make_tuple(image.step, 3, 1));
  return image.encoding == "rgb8" ? rgb : numpy.attr("flip")(rgb, 2).attr("copy")();
}

py::object depth_array(const Locate::Request &request) {
  const auto &rgb = request.image;
  const auto &depth = request.depth;
  const auto &info = request.info;
  if (depth.encoding != "32FC1" || depth.is_bigendian ||
      rgb.header.frame_id != depth.header.frame_id || rgb.header.frame_id != info.header.frame_id ||
      rgb.width != depth.width || rgb.width != info.width ||
      rgb.height != depth.height || rgb.height != info.height ||
      !(info.k[0] > 0 && info.k[4] > 0) ||
      !std::all_of(info.k.begin(), info.k.end(), [](double x) { return std::isfinite(x); }))
    throw std::invalid_argument("Expected registered RGB-D with 32FC1 depth and matching intrinsics");
  return py::module_::import("numpy").attr("ndarray")(
      py::make_tuple(depth.height, depth.width), "<f4", image_bytes(depth, 4), 0, py::make_tuple(depth.step, 4));
}

class VisionNode final : public rclcpp::Node {
 public:
  VisionNode() : Node("vision") {
    auto defaults = py::module_::import("vision.detector").attr("DEFAULTS").cast<py::dict>();
    auto model = declare_parameter("model", defaults["model"].cast<string>());
    auto edge = declare_parameter("image_size", defaults["image_size"].cast<int>());
    auto weights = declare_parameter("yolo_weights", defaults["yolo_weights"].cast<string>());
    RCLCPP_INFO(get_logger(), "Loading %s for CUDA FP16 inference", model.c_str());
    runtime_ = py::module_::import("vision.pipeline").attr("VisionRuntime")(model, edge, weights);

    // The default service group serializes inference. Camera callbacks stay independent.
    camera_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    rclcpp::SubscriptionOptions options;
    options.callback_group = camera_group_;
    camera_ = create_subscription<Image>("image", rclcpp::SensorDataQoS().keep_last(1),
        [this](Image::ConstSharedPtr frame) {
          std::lock_guard<std::mutex> lock(mutex_);
          latest_ = frame;
          received_ = Clock::now();
          frames_.notify_one();
        }, options);
    ask_ = create_service<Ask>("/vision/ask",
        [this](Ask::Request::SharedPtr req, Ask::Response::SharedPtr res) {
          answer(req->question, nullptr, *res);
        });
    ask_image_ = create_service<AskImage>("/vision/ask_image",
        [this](AskImage::Request::SharedPtr req, AskImage::Response::SharedPtr res) {
          answer(req->question, &req->image, *res);
        });
    locate_ = create_service<Locate>("/vision/locate",
        [this](Locate::Request::SharedPtr req, Locate::Response::SharedPtr res) {
          locate(*req, *res);
        });
    RCLCPP_INFO(get_logger(), "Ready: /vision/ask, /vision/ask_image, /vision/locate");
  }

 private:
  py::object runtime_;
  std::mutex mutex_;
  std::condition_variable frames_;
  Image::ConstSharedPtr latest_;
  Clock::time_point received_;
  rclcpp::CallbackGroup::SharedPtr camera_group_;
  rclcpp::Subscription<Image>::SharedPtr camera_;
  rclcpp::Service<Ask>::SharedPtr ask_;
  rclcpp::Service<AskImage>::SharedPtr ask_image_;
  rclcpp::Service<Locate>::SharedPtr locate_;

  template<class Response>
  void answer(const std::string &text, const Image *image, Response &res) {
    const auto question = strip(text);
    const auto length = std::count_if(question.begin(), question.end(),
        [](unsigned char c) { return (c & 0xc0) != 0x80; });
    if (length == 0 || length > 500) {
      res.answer = "Enter a question of 1–500 characters.";
      return;
    }
    Image::ConstSharedPtr snapshot;
    if (!image) {
      std::unique_lock<std::mutex> lock(mutex_);
      if (!frames_.wait_for(lock, 5s, [&] { return latest_ && Clock::now() - received_ <= 3s; })) {
        res.answer = "No recent RGB frame. Check Gazebo and the camera topic.";
        return;
      }
      snapshot = latest_;
      image = snapshot.get();
    }
    py::gil_scoped_acquire gil;
    try {
      res.answer = runtime_.attr("ask_rgb")(rgb_array(*image), question).cast<std::string>();
      res.success = !res.answer.empty();
      if (!res.success) res.answer = "The model returned an empty answer.";
    } catch (const std::exception &e) {
      res.answer = std::string("Vision failed: ") + e.what();
      RCLCPP_ERROR(get_logger(), "%s", e.what());
    }
  }

  void locate(const Locate::Request &req, Locate::Response &res) {
    py::gil_scoped_acquire gil;
    try {
      auto target = strip(req.target);
      if (target.empty()) throw std::invalid_argument("Specify a target");
      auto image = rgb_array(req.image);
      if (req.score_only) {
        res.score = runtime_.attr("score")(image, target, req.detector, req.threshold).cast<double>();
      } else {
        auto result = runtime_.attr("locate")(image, depth_array(req), req.info.k, target,
            req.surface, req.references, req.relation, req.selector, req.detector, req.threshold)
            .cast<py::tuple>();
        res.evidence = result[1].cast<std::string>();
        auto region = result[0];
        if (!region.is_none()) {
          res.point = region.attr("point").cast<decltype(res.point)>();
          res.box = region.attr("box").cast<decltype(res.box)>();
          res.score = region.attr("score").cast<double>();
          res.found = true;
        }
      }
      res.success = true;
    } catch (const std::exception &e) {
      res.error = e.what();
      RCLCPP_ERROR(get_logger(), "%s", e.what());
    }
  }
};
}  // namespace

int main(int argc, char **argv) {
  // Model downloads are handled separately by scripts/download_models.py.
  setenv("HF_HUB_OFFLINE", "1", 0);
  rclcpp::init(argc, argv);
  const char *python = std::getenv("ATHOMESIM_PYTHON");
  if (!python || !*python) python = VISION_PYTHON;
  py::scoped_interpreter interpreter(false, 1, &python, false);
  int status = 0;
  try {
    auto node = std::make_shared<VisionNode>();
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 2);
    executor.add_node(node);
    py::gil_scoped_release release;
    executor.spin();
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    status = 1;
  }
  if (rclcpp::ok()) rclcpp::shutdown();
  return status;
}
#endif  // VISION_PIPELINE_MODULE
