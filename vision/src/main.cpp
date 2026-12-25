#include <pybind11/embed.h>
#include "strip.hpp"

#include <pybind11/stl.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <vision/srv/ask.hpp>
#include <vision/srv/ask_image.hpp>
#include <vision/srv/locate.hpp>
#include <rclcpp/rclcpp.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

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
    annotated_ = create_publisher<Image>("/vision/annotated_image", rclcpp::SensorDataQoS().keep_last(1));
    camera_ = create_subscription<Image>("image", rclcpp::SensorDataQoS().keep_last(1),
        [this](Image::ConstSharedPtr frame) {
          {
            std::lock_guard<std::mutex> lock(mutex_);
            latest_ = frame;
            received_ = Clock::now();
          }
          frames_.notify_one();
          publish_live_frame(frame);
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

  void run(rclcpp::Executor &executor) {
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
      while (rclcpp::ok() && spinning.wait_for(0ms) != std::future_status::ready) {
        Image::ConstSharedPtr frame;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          frame = std::exchange(preview_frame_, nullptr);
        }
        if (frame) cv::imshow(title, cv_bridge::toCvShare(frame, "bgr8")->image);
        const int key = cv::waitKey(20);
        if (key == 27 || key == 'q' || cv::getWindowProperty(title, cv::WND_PROP_VISIBLE) < 1)
          break;
      }
      cv::destroyAllWindows();
    } catch (const cv::Exception &e) {
      RCLCPP_WARN(get_logger(), "Robot POV closed: %s", e.what());
    }
    show_camera_ = false;
    spinning.get();
  }

 private:
  py::object runtime_, locate_fn_;
  std::mutex mutex_;
  std::condition_variable frames_;
  Image::ConstSharedPtr latest_, preview_frame_;
  std::atomic_bool show_camera_{false};
  Clock::time_point received_;
  rclcpp::CallbackGroup::SharedPtr camera_group_;
  rclcpp::Subscription<Image>::SharedPtr camera_;
  rclcpp::Publisher<Image>::SharedPtr annotated_;
  rclcpp::Service<Ask>::SharedPtr ask_;
  rclcpp::Service<AskImage>::SharedPtr ask_image_;
  rclcpp::Service<Locate>::SharedPtr locate_;

  struct Track {
    cv::Mat appearance;
    cv::Rect box;
    cv::Size frame_size;
    std::string frame_id;
    std::string label;
  };
  std::mutex track_mutex_;
  std::optional<Track> track_;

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
        res.answer = "No recent RGB frame.";
        return;
      }
      snapshot = latest_;
      image = snapshot.get();
    }
    py::gil_scoped_acquire gil;
    try {
      res.answer = runtime_.attr("ask_rgb")(rgb_array(*image), question).cast<std::string>();
      res.success = !res.answer.empty();
      if (!res.success) res.answer = "Empty model answer.";
    } catch (const std::exception &e) {
      res.answer = std::string("Vision failed: ") + e.what();
      RCLCPP_ERROR(get_logger(), "%s", e.what());
    }
  }

  void start_track(const Image &frame, const Locate::Response &res, const std::string &target) {
    try {
      auto source = cv_bridge::toCvCopy(frame, "bgr8");
      const auto size = source->image.size();
      const auto box = cv::Rect(res.box[0], res.box[1], res.box[2], res.box[3]) &
                       cv::Rect(0, 0, size.width, size.height);
      if (box.empty()) return;
      std::lock_guard<std::mutex> lock(track_mutex_);
      track_ = Track{source->image(box).clone(), box, size, frame.header.frame_id, target};
    } catch (const std::exception &e) {
      RCLCPP_WARN(get_logger(), "Tracking start failed: %s", e.what());
    }
  }

  // Match the original crop near its last position.
  bool update_track(const cv::Mat &image) {
    auto &track = *track_;
    const int margin = std::max({track.box.width, track.box.height, 24});
    const auto search = cv::Rect(track.box.x - margin, track.box.y - margin,
                                 track.box.width + 2 * margin, track.box.height + 2 * margin) &
                        cv::Rect(0, 0, image.cols, image.rows);
    cv::Mat scores;
    cv::matchTemplate(image(search), track.appearance, scores, cv::TM_SQDIFF_NORMED);
    double difference;
    cv::Point offset;
    cv::minMaxLoc(scores, &difference, nullptr, &offset);
    if (!(difference <= 0.12)) return false;
    track.box.x = search.x + offset.x;
    track.box.y = search.y + offset.y;
    return true;
  }

  static void draw_track(cv::Mat &image, const Track &track) {
    const auto &box = track.box;
    const auto &label = track.label;
    const cv::Scalar green(35, 220, 35);
    cv::rectangle(image, box, green, 4, cv::LINE_AA);
    const auto text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.85, 2, nullptr);
    const cv::Point origin{
        std::min(box.x + 4, std::max(0, image.cols - text_size.width - 4)),
        box.y >= text_size.height + 10 ? box.y - 7
                                      : std::min(image.rows - 1, box.y + text_size.height + 8)};
    cv::putText(image, label, origin, cv::FONT_HERSHEY_SIMPLEX, 0.85, cv::Scalar(), 5, cv::LINE_AA);
    cv::putText(image, label, origin, cv::FONT_HERSHEY_SIMPLEX, 0.85, green, 2, cv::LINE_AA);
  }

  void output_frame(const Image::ConstSharedPtr &frame) {
    if (show_camera_) {
      std::lock_guard<std::mutex> lock(mutex_);
      preview_frame_ = frame;
    }
    if (annotated_->get_subscription_count() > 0) annotated_->publish(*frame);
  }

  void publish_live_frame(const Image::ConstSharedPtr &frame) {
    if (!show_camera_ && annotated_->get_subscription_count() == 0) return;
    {
      std::lock_guard<std::mutex> lock(track_mutex_);
      if (track_) {
        try {
          auto source = cv_bridge::toCvShare(frame, "bgr8");
          if (track_->frame_id == frame->header.frame_id &&
              track_->frame_size == source->image.size() && update_track(source->image)) {
            cv_bridge::CvImage rendered(frame->header, "bgr8", source->image.clone());
            draw_track(rendered.image, *track_);
            output_frame(rendered.toImageMsg());
            return;
          }
        } catch (const std::exception &e) {
          RCLCPP_WARN(get_logger(), "Tracking update failed: %s", e.what());
        }
        track_.reset();
      }
    }
    output_frame(frame);
  }

  void locate(const Locate::Request &req, Locate::Response &res) {
    py::gil_scoped_acquire gil;
    try {
      auto target = strip(req.target);
      if (target.empty()) throw std::invalid_argument("Specify a target");
      {
        std::lock_guard<std::mutex> lock(track_mutex_);
        track_.reset();
      }
      auto image = rgb_array(req.image);
      auto result = locate_fn_(runtime_, image, depth_array(req), req.info.k, target,
                               req.references, req.relation, req.selector).cast<py::tuple>();
      for (auto observation : result[1]) {
        res.labels.push_back(observation.attr("label").cast<std::string>());
        auto xyz = observation.attr("point").cast<std::array<double, 3>>();
        auto &point = res.positions.emplace_back();
        point.x = xyz[0];
        point.y = xyz[1];
        point.z = xyz[2];
      }
      auto region = result[0];
      if (!region.is_none()) {
        res.point = region.attr("point").cast<decltype(res.point)>();
        res.box = region.attr("box").cast<decltype(res.box)>();
        res.found = true;
        start_track(req.image, res, target);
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
