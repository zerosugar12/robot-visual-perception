#include <pybind11/embed.h>
#include "strip.hpp"

#include <pybind11/stl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include <vision/srv/ask.hpp>
#include <vision/srv/ask_image.hpp>
#include <vision/srv/locate.hpp>
#include <rclcpp/rclcpp.hpp>

#include <condition_variable>
#include <cstdlib>
#include <mutex>

namespace py = pybind11;
using namespace std::chrono_literals;

namespace {
using namespace vision::srv;
using vision::strip;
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
    auto model = declare_parameter("model", defaults["model"].cast<std::string>());
    auto edge = declare_parameter("image_size", defaults["image_size"].cast<int>());
    auto weights = declare_parameter("yolo_weights", defaults["yolo_weights"].cast<std::string>());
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
