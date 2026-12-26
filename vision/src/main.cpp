#include <pybind11/embed.h>
#include "strip.hpp"

#include <pybind11/stl.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include <vision/srv/ask.hpp>
#include <vision/srv/locate.hpp>
#include <vision/srv/ground_rgb.hpp>
#include <rclcpp/rclcpp.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/highgui.hpp>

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

// Copy bytes for Python.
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
    throw std::invalid_argument("Use aligned RGB-D, 32FC1 depth, and camera intrinsics");
  return py::module_::import("numpy").attr("ndarray")(
      py::make_tuple(depth.height, depth.width), "<f4", image_bytes(depth, 4), 0, py::make_tuple(depth.step, 4));
}

class VisionNode final : public rclcpp::Node {
 public:
  VisionNode() : Node("vision") {
    show_camera_ = declare_parameter("show_camera", false);
    auto defaults = py::module_::import("vision.florence_inference").attr("DEFAULTS").cast<py::dict>();
    auto model = declare_parameter("model", defaults["model"].cast<std::string>());
    auto edge = declare_parameter("image_size", defaults["image_size"].cast<int>());
    RCLCPP_INFO(get_logger(), "Loading Florence-2 from %s", model.c_str());
    runtime_ = py::module_::import("vision.florence_inference").attr("Florence")(model, edge);
    locate_fn_ = py::module_::import("vision.pipeline").attr("locate");

    // Keep camera callbacks separate from inference.
    camera_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    rclcpp::SubscriptionOptions options;
    options.callback_group = camera_group_;
    camera_ = create_subscription<Image>("image", rclcpp::SensorDataQoS().keep_last(1),
        [this](Image::ConstSharedPtr frame) {
          {
            std::lock_guard<std::mutex> lock(mutex_);
            latest_ = frame;
            received_ = Clock::now();
          }
          frames_.notify_one();
        }, options);
    // All calls into Florence-2 share one worker.
    inference_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
    ground_ = create_service<GroundRgb>("/vision/ground_rgb",
        [this](GroundRgb::Request::SharedPtr req, GroundRgb::Response::SharedPtr res) {
          ground_rgb(*req, *res);
        }, rclcpp::ServicesQoS(), inference_group_);
    ask_ = create_service<Ask>("/vision/ask",
        [this](Ask::Request::SharedPtr req, Ask::Response::SharedPtr res) {
          answer(req->question, *res);
        }, rclcpp::ServicesQoS(), inference_group_);
    locate_target_ = create_service<Locate>("/vision/locate_target",
        [this](Locate::Request::SharedPtr req, Locate::Response::SharedPtr res) {
          locate(*req, *res);
        }, rclcpp::ServicesQoS(), inference_group_);
    RCLCPP_INFO(get_logger(), "Ready: /vision/ask, /vision/locate_target, /vision/ground_rgb");
  }

  void run(rclcpp::Executor &executor) {
    rclcpp::executors::SingleThreadedExecutor inference;
    inference.add_callback_group(inference_group_, get_node_base_interface());
    auto worker = std::async(std::launch::async, [&] {
      try {
        inference.spin();
      } catch (...) {
        if (rclcpp::ok()) rclcpp::shutdown();
        throw;
      }
    });
    try {
      run_camera(executor);
    } catch (...) {
      if (rclcpp::ok()) rclcpp::shutdown();
      inference.cancel();
      worker.wait();
      throw;
    }
    inference.cancel();
    worker.get();
  }

 private:
  void run_camera(rclcpp::Executor &executor) {
    if (!show_camera_) {
      executor.spin();
      return;
    }

    // HighGUI stays on the main thread while ROS processes frames and services.
    auto spinning = std::async(std::launch::async, [&] { executor.spin(); });
    constexpr auto title = "Robot POV";
    try {
      cv::namedWindow(title, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
      cv::resizeWindow(title, 480, 480);
      Image::ConstSharedPtr displayed;
      while (rclcpp::ok() && spinning.wait_for(0ms) != std::future_status::ready) {
        Image::ConstSharedPtr frame;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          frame = latest_;
        }
        if (frame && frame != displayed) {
          cv::imshow(title, cv_bridge::toCvShare(frame, "bgr8")->image);
          displayed = frame;
        }
        const int key = cv::waitKey(20);
        if (key == 27 || key == 'q' || cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) < 1)
          break;
      }
      cv::destroyAllWindows();
    } catch (const cv::Exception &e) {
      RCLCPP_WARN(get_logger(), "Robot POV closed: %s", e.what());
    }
    spinning.get();
  }

  py::object runtime_, locate_fn_;
  std::mutex mutex_;
  std::condition_variable frames_;
  Image::ConstSharedPtr latest_;
  bool show_camera_ = false;
  Clock::time_point received_;
  rclcpp::CallbackGroup::SharedPtr camera_group_, inference_group_;
  rclcpp::Service<GroundRgb>::SharedPtr ground_;
  rclcpp::Subscription<Image>::SharedPtr camera_;
  rclcpp::Service<Ask>::SharedPtr ask_;
  rclcpp::Service<Locate>::SharedPtr locate_target_;

  template<class Response>
  void answer(const std::string &text, Response &res) {
    const auto question = strip(text);
    const auto length = std::count_if(question.begin(), question.end(),
        [](unsigned char c) { return (c & 0xc0) != 0x80; });
    if (length == 0 || length > 500) {
      res.answer = "Enter a question of 1–500 characters.";
      return;
    }
    Image::ConstSharedPtr snapshot;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (!frames_.wait_for(lock, 5s, [&] { return latest_ && Clock::now() - received_ <= 3s; })) {
        res.answer = "No recent RGB frame.";
        return;
      }
      snapshot = latest_;
    }
    py::gil_scoped_acquire gil;
    try {
      res.answer = runtime_.attr("ask_rgb")(rgb_array(*snapshot), question).cast<std::string>();
      res.success = !res.answer.empty();
      if (!res.success) res.answer = "Empty model answer.";
    } catch (const std::exception &e) {
      res.answer = std::string("Vision failed: ") + e.what();
      RCLCPP_ERROR(get_logger(), "%s", e.what());
    }
  }

  void ground_rgb(const GroundRgb::Request &req, GroundRgb::Response &res) {
    py::gil_scoped_acquire gil;
    try {
      const auto target = strip(req.target);
      if (target.empty()) throw std::invalid_argument("Specify a target");
      const auto image = rgb_array(req.image);
      const auto started = Clock::now();
      auto boxes = runtime_.attr("candidates")(image, target).cast<py::list>();
      res.inference_seconds = std::chrono::duration<double>(Clock::now() - started).count();
      res.candidates = boxes.size();
      if (!boxes.empty()) {
        const auto checking = Clock::now();
        res.confirmed = !runtime_.attr("verify")(image, boxes).cast<py::list>().empty();
        res.caption_seconds = std::chrono::duration<double>(Clock::now() - checking).count();
      }
      res.success = true;
    } catch (const std::exception &e) {
      res.error = e.what();
      RCLCPP_ERROR(get_logger(), "[VISION] RGB grounding failed: %s", e.what());
    }
  }

  void locate(const Locate::Request &req, Locate::Response &res) {
    py::gil_scoped_acquire gil;
    try {
      auto target = strip(req.target);
      if (target.empty()) throw std::invalid_argument("Specify a target");
      auto image = rgb_array(req.image);
      auto result = locate_fn_(runtime_, image, depth_array(req), req.info.k, target,
                               req.references, req.relation, req.selector).cast<py::tuple>();
      res.reason = result[1].cast<std::string>();
      auto region = result[0];
      if (!region.is_none()) {
        res.point = region.attr("point").cast<decltype(res.point)>();
        res.box = region.attr("box").cast<decltype(res.box)>();
        res.found = true;
      }
      res.success = true;
    } catch (const std::exception &e) {
      res.error = e.what();
      res.reason = "service_error";
      RCLCPP_ERROR(get_logger(), "%s", e.what());
    }
  }
};
}  // namespace

int main(int argc, char **argv) {
  // Load local weights.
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
    node->run(executor);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    status = 1;
  }
  if (rclcpp::ok()) rclcpp::shutdown();
  return status;
}
