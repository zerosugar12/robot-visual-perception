#include <ament_index_cpp/get_package_share_directory.hpp>
#include <vision/srv/locate.hpp>
#include <vision/srv/ground_rgb.hpp>
#include <boost/program_options.hpp>
#include <message_filters/subscriber.hpp>
#include <message_filters/time_synchronizer.hpp>
#include <nav2_msgs/action/compute_path_to_pose.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace vision::search {
using namespace std::chrono_literals;
using std::string;
using Clock = std::chrono::steady_clock;
using Navigate = nav2_msgs::action::NavigateToPose;
using Plan = nav2_msgs::action::ComputePathToPose;
using Locate = vision::srv::Locate;
using GroundRgb = vision::srv::GroundRgb;
using Image = sensor_msgs::msg::Image;
using Info = sensor_msgs::msg::CameraInfo;
using Odom = nav_msgs::msg::Odometry;
using ResultCode = rclcpp_action::ResultCode;

struct Pose { double x, y, yaw; };
struct Point { double x, y, z; };
struct Bounds {
  double min_x, min_y, max_x, max_y;
  bool contains(Point p) const {
    return p.x >= min_x && p.x <= max_x && p.y >= min_y && p.y <= max_y;
  }
};
struct Target {
  Point point;
  std::array<int32_t, 4> box;
};
struct Travel {
  bool reached = false;
  std::optional<Target> found;
};
struct View {
  std::string room;
  Pose pose;
  std::optional<Bounds> bounds;
};
struct Mission {
  std::string intent, target, room = "house", relation, selector;
  std::vector<std::string> references;
  std::optional<Bounds> bounds;
  std::string describe() const;
};

using Views = std::map<std::string, View>;
using History = std::set<std::string>;

class MotionWatch {
 public:
  bool stalled(double distance_remaining, int seconds);
 private:
  double best_ = std::numeric_limits<double>::infinity();
  std::optional<int> since_;
};

class TaskNode;

class TaskManager {
 public:
  explicit TaskManager(Views views);
  Mission understand(std::string command) const;
  std::optional<std::string> preview(const Mission &) const;
  int execute(TaskNode &, const Mission &) const;
 private:
  Views views_;

  std::vector<std::string> available(const Mission &, const History &) const;
  Travel approach(TaskNode &, const Mission &, const View &, const string &) const;
  std::optional<std::string> plan_view(TaskNode &, const Mission &, const History &) const;

  template<class Distance>
  std::optional<std::string> next_view(const Mission &, const History &, Distance) const;
};

struct Options {
  std::string text;
  bool preview = false;
  double inference_hz = 2.0;
};

geometry_msgs::msg::PoseStamped goal_pose(Pose p) {
  geometry_msgs::msg::PoseStamped goal;
  goal.header.frame_id = "map";
  goal.pose.position.x = p.x;
  goal.pose.position.y = p.y;
  goal.pose.orientation.z = std::sin(p.yaw / 2);
  goal.pose.orientation.w = std::cos(p.yaw / 2);
  return goal;
}

class TaskNode final : public rclcpp::Node {
 public:
  explicit TaskNode(double inference_hz)
      : Node("object_search"), probe_period_(1. / inference_hz), tf_(get_clock()), listener_(tf_),
        rgb_(this, "/camera/image", rmw_qos_profile_sensor_data),
        depth_(this, "/camera/depth_image", rmw_qos_profile_sensor_data),
        sync_(rgb_, depth_, 4) {
    nav_ = rclcpp_action::create_client<Navigate>(this, "navigate_to_pose");
    paths_ = rclcpp_action::create_client<Plan>(this, "compute_path_to_pose");
    vision_ = create_client<Locate>("/vision/locate_target");
    ground_ = create_client<GroundRgb>("/vision/ground_rgb");
    live_rgb_ = create_subscription<Image>("/camera/image", rclcpp::SensorDataQoS().keep_last(1),
        [this](Image::ConstSharedPtr frame) {
          if (latest_rgb_ && frame->header.frame_id == latest_rgb_->header.frame_id &&
              frame->header.stamp == latest_rgb_->header.stamp) return;
          latest_rgb_ = std::move(frame);
          rgb_received_ = Clock::now();
          ++rgb_serial_;
        });
    calibration_ = create_subscription<Info>("/camera/camera_info", rclcpp::SensorDataQoS(),
        [this](Info::ConstSharedPtr info) { info_ = info; });
    odom_ = create_subscription<Odom>("/odom", rclcpp::SensorDataQoS().keep_last(1),
        [this](const Odom &odom) {
          const auto stamp = rclcpp::Time(odom.header.stamp).nanoseconds();
          const auto &twist = odom.twist.twist;
          const bool stopped = std::hypot(twist.linear.x, twist.linear.y) < 0.025 &&
                               std::abs(twist.angular.z) < 0.07;
          if (!stopped || stamp < odom_stamp_ || stamp - odom_stamp_ > 250'000'000)
            still_since_.reset();
          if (stopped && !still_since_) still_since_ = stamp;
          odom_stamp_ = stamp;
          last_odom_ = Clock::now();
        });
    sync_.registerCallback([this](const Image::ConstSharedPtr &rgb, const Image::ConstSharedPtr &depth, const auto &...) {
      frame_ = rgb;
      meters_ = depth;
      rgbd_received_ = Clock::now();
    });
    executor_.add_node(get_node_base_interface());
  }

  void wait_until_ready() {
    if (!vision_->wait_for_service(30s) || !ground_->wait_for_service(10s))
      throw std::runtime_error("Vision services unavailable.");
    if (!nav_->wait_for_action_server(45s)) throw std::runtime_error("Nav2 unavailable");
    wait([&] { return tf_.canTransform("map", "base_link", tf2::TimePointZero); },
         30s, "Localization is not ready");
    if (!paths_->wait_for_action_server(15s)) throw std::runtime_error("Nav2 path planner unavailable");
  }

  Point position() {
    auto t = tf_.lookupTransform("map", "base_link", tf2::TimePointZero).transform.translation;
    return {t.x, t.y, t.z};
  }

  std::optional<double> path_length(const View &view, Point start) {
    const auto started = Clock::now();
    ++plan_requests_;
    Plan::Goal goal;
    goal.goal = goal_pose(view.pose);
    auto pending = paths_->async_send_goal(goal);
    auto handle = await(pending, 6s, "Path planner unavailable");
    if (!handle) {
      planning_seconds_ += seconds_since(started);
      return std::nullopt;
    }
    auto result = paths_->async_get_result(handle);
    if (!spin_until([&] { return ready(result); }, 10s)) {
      paths_->async_cancel_goal(handle);
      throw std::runtime_error("Path planning timed out");
    }
    auto response = result.get();
    planning_seconds_ += seconds_since(started);
    if (response.code != ResultCode::SUCCEEDED) return std::nullopt;
    const auto &points = response.result->path.poses;
    if (points.empty()) return std::nullopt;
    const auto &last = points.back().pose.position;
    if (std::hypot(last.x - view.pose.x, last.y - view.pose.y) > 0.2) return std::nullopt;
    // Include endpoint gaps so straight-line distance is a lower bound.
    const auto &first = points.front().pose.position;
    double length = std::hypot(first.x - start.x, first.y - start.y) +
                    std::hypot(last.x - view.pose.x, last.y - view.pose.y);
    for (size_t i = 1; i < points.size(); ++i) {
      const auto &a = points[i-1].pose.position;
      const auto &b = points[i].pose.position;
      length += std::hypot(b.x - a.x, b.y - a.y);
    }
    return length;
  }

  Travel navigate(Pose p, bool transit, const Mission &mission, const string &viewpoint) {
    auto leg_deadline = Clock::now() + 180s;
    std::optional<Point> rejected_at;
    do {
      auto started = Clock::now();
      ++goal_epoch_;
      probe_outcome_.clear();
      state_ = State::Sending;
      Navigate::Goal goal;
      goal.pose = goal_pose(p);
      struct Progress {
        MotionWatch watch;
        std::optional<Point> position;
        bool reached = false, stalled = false;
      };
      auto progress = std::make_shared<Progress>();
      rclcpp_action::Client<Navigate>::SendGoalOptions options;
      options.feedback_callback = [progress, p, transit](auto, auto feedback) {
        const auto &current = feedback->current_pose;
        if (current.header.frame_id != "map") return;
        const auto &pos = current.pose.position;
        progress->position = Point{pos.x, pos.y, pos.z};
        progress->stalled = progress->watch.stalled(
            feedback->distance_remaining, feedback->navigation_time.sec);
        progress->reached = transit && std::hypot(pos.x - p.x, pos.y - p.y) <= 0.14;
      };
      std::cout << "[NAV2] Navigating to " << viewpoint << (transit ? " (transit)" : "") << std::endl;
      auto pending = nav_->async_send_goal(goal, options);
      auto handle = await(pending, 10s, "No response from Nav2");
      if (!handle) throw std::runtime_error("Nav2 rejected the goal.");
      auto result = nav_->async_get_result(handle);
      state_ = State::Navigating;
      bool candidate = false;
      try {
        // One event loop dispatches camera, action and service callbacks.
        // Neither a model request nor a navigation result blocks callbacks.
        while (rclcpp::ok() && !ready(result) && !progress->reached &&
               !progress->stalled && Clock::now() < leg_deadline) {
          if (poll_probe()) {
            const auto &here = progress->position;
            const bool in_scope = mission.room == "house" ||
                                  (here && mission.bounds && mission.bounds->contains(*here));
            const bool moved = !rejected_at || (here &&
                std::hypot(here->x - rejected_at->x, here->y - rejected_at->y) >= 0.30);
            if (in_scope && moved) {
              if (here) std::cout << "[NAV2] Detection distance: "
                                  << std::hypot(here->x - p.x, here->y - p.y) << " m" << std::endl;
              candidate = true;
              break;
            }
            std::cout << "[VISION] Candidate deferred" << std::endl;
          }
          const auto &here = progress->position;
          // Let Nav2 finish the last metre without competing with Florence-2
          // inference or spamming probes while aligning at the viewpoint.
          const bool final_approach = here &&
              std::hypot(here->x - p.x, here->y - p.y) < 1.0;
          if (!final_approach) schedule_probe(mission);
          executor_.spin_once(20ms);
        }
      } catch (...) {
        state_ = State::Canceling;
        if (rclcpp::ok() && !ready(result)) cancel_goal(handle, result);
        throw;
      }
      if (!rclcpp::ok()) throw std::runtime_error("Interrupted");

      const bool reached_transit = progress->reached;
      if (!ready(result)) {
        state_ = State::Canceling;
        cancel_goal(handle, result);
      }
      const auto status = result.get().code;
      navigation_seconds_ += seconds_since(started);
      state_ = State::Idle;
      if (!candidate)
        return {status == ResultCode::SUCCEEDED || (reached_transit && status == ResultCode::CANCELED),
                std::nullopt};
      // The goal completed before cancellation took effect. The caller performs
      // the single final RGB-D scan at the reached viewpoint.
      if (status == ResultCode::SUCCEEDED) return {true, std::nullopt};

      if (auto target = observe(mission)) return {true, *target};
      std::cout << "[VISION] Final verification failed" << std::endl;
      if (status != ResultCode::CANCELED || reached_transit) return {reached_transit, std::nullopt};
      rejected_at = position();
      if (Clock::now() >= leg_deadline ||
          !path_length(View{mission.room, p, mission.bounds}, *rejected_at)) break;
      std::cout << "[NAV2] Resuming previous goal to " << viewpoint << std::endl;
    } while (Clock::now() < leg_deadline);
    return {};
  }

  std::optional<Target> observe(const Mission &m, bool initial = false) {
    state_ = State::Stabilizing;
    // Finish any in-flight RGB request without reusing its result.
    wait([&] { poll_probe(); return !probe_; }, 180s, "RGB inference did not finish");
    constexpr int64_t stable_ns = 150'000'000;
    const auto started = Clock::now();
    still_since_.reset();
    frame_.reset();
    const auto stable_frame = [&] {
      const auto now = Clock::now();
      if (!frame_ || !info_ || !still_since_ || now - last_odom_ > 300ms ||
          now - rgbd_received_ > 350ms)
        return false;
      const auto stable_at = *still_since_ + stable_ns;
      return odom_stamp_ >= stable_at && rclcpp::Time(frame_->header.stamp).nanoseconds() >= stable_at;
    };
    const bool stopped = spin_until(stable_frame, 5s);
    odom_seconds_ += seconds_since(started);
    if (!stopped) {
      RCLCPP_WARN(get_logger(), "[NAV2] No stable RGB-D frame");
      state_ = State::Idle;
      return std::nullopt;
    }
    std::cout << "[NAV2] Robot stopped" << std::endl;
    auto request = make_request(m);
    request->image = *frame_;
    request->depth = *meters_;
    request->info = *info_;
    const auto &header = request->image.header;
    const auto stamp = rclcpp::Time(header.stamp);
    std::optional<geometry_msgs::msg::TransformStamped> transform;
    if (tf_.canTransform("map", header.frame_id, stamp))
      transform = tf_.lookupTransform("map", header.frame_id, stamp);
    state_ = State::Verifying;
    std::cout << "[VISION] " << (initial ? "Initial" : "Final")
              << " grounding: " << m.target << std::endl;
    const auto inference_started = Clock::now();
    const auto response = locate(request);
    final_verification_seconds_ += seconds_since(inference_started);
    ++observations_;
    if (!response->found) {
      if (response->reason == "depth_invalid")
        std::cout << "[LOCALIZATION] Depth invalid" << std::endl;
      else if (response->reason == "spatial_mismatch")
        std::cout << "[VISION] Spatial mismatch" << std::endl;
      else
        std::cout << "[VISION] Target not detected" << std::endl;
      state_ = State::Idle;
      return std::nullopt;
    }
    state_ = State::Localizing;
    // Resolve the transform for the verified image, even if TF arrived after RGB-D.
    const auto tf_started = Clock::now();
    const bool tf_ready = transform || spin_until([&] {
      return tf_.canTransform("map", header.frame_id, stamp);
    }, 4s);
    tf_seconds_ += seconds_since(tf_started);
    if (!tf_ready) {
      RCLCPP_WARN(get_logger(), "[LOCALIZATION] TF unavailable");
      state_ = State::Idle;
      return std::nullopt;
    }
    if (!transform) transform = tf_.lookupTransform("map", header.frame_id, stamp);
    geometry_msgs::msg::PointStamped camera, map;
    camera.header = header;
    camera.point.x = response->point[0];
    camera.point.y = response->point[1];
    camera.point.z = response->point[2];
    tf2::doTransform(camera, map, *transform);
    const Point point{map.point.x, map.point.y, map.point.z};
    state_ = State::Idle;
    if (m.bounds && !m.bounds->contains(point)) {
      std::cout << "[SEARCH] Target outside requested room" << std::endl;
      return std::nullopt;
    }
    return Target{point, response->box};
  }

  void print_timing(Clock::time_point started, size_t visited) {
    state_ = State::Done;
    std::cout << std::fixed << std::setprecision(2)
              << "Timing (s): total=" << seconds_since(started)
              << " planning=" << planning_seconds_ << " (" << plan_requests_ << " requests)"
              << " navigation=" << navigation_seconds_
              << " odometry_wait=" << odom_seconds_
              << " tf_wait=" << tf_seconds_
              << " rgb_inference=" << inference_seconds_
              << " candidate_caption=" << caption_seconds_
              << " final_verification=" << final_verification_seconds_
              << "\nCounts: navigation_frames=" << navigation_frames_
              << " navigation_detections=" << navigation_detections_
              << " navigation_fps=" << (navigation_seconds_ > 0 ? navigation_frames_ / navigation_seconds_ : 0)
              << " final_scans=" << observations_ << " visited_viewpoints=" << visited << '\n';
  }

 private:
  enum class State { Idle, Sending, Navigating, Canceling, Stabilizing, Verifying, Localizing, Done };
  struct Probe {
    rclcpp::Client<GroundRgb>::FutureAndRequestId future;
    uint64_t epoch;
    Clock::time_point captured;
  };

  void schedule_probe(const Mission &mission) {
    const auto now = Clock::now();
    if (state_ != State::Navigating || probe_ || !latest_rgb_ || rgb_serial_ == submitted_rgb_ ||
        now < next_probe_ || now - rgb_received_ > 350ms) return;
    auto req = std::make_shared<GroundRgb::Request>();
    req->target = mission.target;
    req->image = *latest_rgb_;
    submitted_rgb_ = rgb_serial_;
    next_probe_ = now + std::chrono::duration_cast<Clock::duration>(probe_period_);
    probe_.emplace(Probe{ground_->async_send_request(req), goal_epoch_, rgb_received_});
  }

  bool poll_probe() {
    if (!probe_) return false;
    if (!ready(probe_->future)) {
      if (Clock::now() - probe_->captured > 180s) {
        ground_->remove_pending_request(probe_->future);
        probe_.reset();
        throw std::runtime_error("RGB inference timed out");
      }
      return false;
    }
    auto result = probe_->future.get();
    const auto active = state_ == State::Navigating && probe_->epoch == goal_epoch_;
    const auto fresh = Clock::now() - probe_->captured <= 8s;
    probe_.reset();
    if (!result->success) throw std::runtime_error(result->error);
    inference_seconds_ += result->inference_seconds;
    caption_seconds_ += result->caption_seconds;
    if (!active) return false;
    ++navigation_frames_;
    if (!fresh) {
      if (probe_outcome_ != "Stale result discarded") {
        std::cout << "[VISION] State=NAVIGATING | Stale result discarded" << std::endl;
        probe_outcome_ = "Stale result discarded";
      }
      return false;
    }
    if (result->confirmed) {
      ++navigation_detections_;
      std::cout << "[VISION] State=NAVIGATING | Candidate detected and confirmed" << std::endl;
      probe_outcome_.clear();
      return true;
    }
    const string outcome =
        result->candidates ? "Candidate rejected by caption" : "Target not detected";
    if (outcome != probe_outcome_) {
      std::cout << "[VISION] State=NAVIGATING | " << outcome << std::endl;
      probe_outcome_ = outcome;
    }
    return false;
  }

  template<class Handle, class Result>
  void cancel_goal(const Handle &handle, Result &result) {
    std::cout << "[NAV2] Canceling navigation" << std::endl;
    bool accepted = false;
    try {
      auto cancellation = nav_->async_cancel_goal(handle);
      auto ack = await(cancellation, 5s, "Nav2 cancel timed out");
      accepted = std::any_of(ack->goals_canceling.begin(), ack->goals_canceling.end(),
          [&](const auto &entry) { return entry.goal_id.uuid == handle->get_goal_id(); });
    } catch (const rclcpp_action::exceptions::UnknownGoalHandleError &) {
      if (!ready(result)) throw;
    }
    if (accepted) std::cout << "[NAV2] Cancellation acknowledged" << std::endl;
    if (!spin_until([&] { return ready(result); }, 8s))
      throw std::runtime_error(accepted ? "Nav2 did not stop after cancellation"
                                        : "Nav2 did not acknowledge cancellation");
    std::cout << "[NAV2] Goal terminated" << std::endl;
  }

  static double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
  }
  State state_ = State::Idle;
  const std::chrono::duration<double> probe_period_;
  Clock::time_point next_probe_{}, rgb_received_{}, rgbd_received_{};
  Image::ConstSharedPtr latest_rgb_;
  uint64_t rgb_serial_ = 0, submitted_rgb_ = 0, goal_epoch_ = 0;
  std::optional<Probe> probe_;
  string probe_outcome_;
  double planning_seconds_ = 0, navigation_seconds_ = 0, odom_seconds_ = 0, tf_seconds_ = 0;
  double inference_seconds_ = 0, caption_seconds_ = 0, final_verification_seconds_ = 0;
  size_t plan_requests_ = 0, observations_ = 0, navigation_frames_ = 0, navigation_detections_ = 0;
  rclcpp::executors::SingleThreadedExecutor executor_;
  tf2_ros::Buffer tf_;
  tf2_ros::TransformListener listener_;
  message_filters::Subscriber<Image> rgb_, depth_;
  message_filters::TimeSynchronizer<Image, Image> sync_;
  rclcpp::Subscription<Info>::SharedPtr calibration_;
  rclcpp::Subscription<Odom>::SharedPtr odom_;
  rclcpp::Subscription<Image>::SharedPtr live_rgb_;
  rclcpp::Client<GroundRgb>::SharedPtr ground_;
  std::optional<int64_t> still_since_;
  int64_t odom_stamp_ = 0;
  Clock::time_point last_odom_;
  Info::ConstSharedPtr info_;
  Image::ConstSharedPtr frame_, meters_;
  rclcpp_action::Client<Navigate>::SharedPtr nav_;
  rclcpp_action::Client<Plan>::SharedPtr paths_;
  rclcpp::Client<Locate>::SharedPtr vision_;

  template<class Future>
  static bool ready(Future &future) { return future.wait_for(0s) == std::future_status::ready; }

  template<class Predicate>
  bool spin_until(Predicate done, std::chrono::seconds timeout) {
    const auto end = Clock::now() + timeout;
    while (rclcpp::ok() && !done()) {
      if (Clock::now() >= end) return false;
      executor_.spin_once(100ms);
    }
    if (!rclcpp::ok()) throw std::runtime_error("Interrupted");
    return true;
  }

  template<class Predicate>
  void wait(Predicate done, std::chrono::seconds timeout, const char *error) {
    if (!spin_until(done, timeout)) throw std::runtime_error(error);
  }

  template<class Future>
  auto await(Future &future, std::chrono::seconds timeout, const char *error)
      -> std::decay_t<decltype(future.get())> {
    wait([&] { return ready(future); }, timeout, error);
    return future.get();
  }

  Locate::Request::SharedPtr make_request(const Mission &m) const {
    auto request = std::make_shared<Locate::Request>();
    request->target = m.target;
    request->references = m.references;
    request->relation = m.relation;
    request->selector = m.selector;
    return request;
  }

  Locate::Response::SharedPtr locate(Locate::Request::SharedPtr request) {
    auto pending = vision_->async_send_request(request);
    auto result = await(pending, 180s, "Vision service timed out");
    if (!result->success) throw std::runtime_error(result->error);
    return result;
  }
};

Views load_views(const string &path) {
  Views views;
  const auto rooms = YAML::LoadFile(path);
  for (const auto &room : rooms) {
    std::optional<Bounds> bounds;
    if (const auto node = room.second["_bounds"]) {
      const auto b = node.as<std::vector<double>>();
      if (b.size() != 4 || !(b[0] < b[2] && b[1] < b[3]))
        throw std::invalid_argument("Invalid room bounds");
      bounds = Bounds{b[0], b[1], b[2], b[3]};
    }
    for (const auto &place : room.second) {
      const auto name = place.first.as<string>();
      if (name == "_bounds") continue;
      const auto data = place.second;
      const auto pose = data["pose"].as<std::vector<double>>();
      if (pose.size() != 3 || views.count(name))
        throw std::invalid_argument("Invalid or duplicate viewpoint: " + name);
      views.emplace(name, View{room.first.as<string>(), {pose[0], pose[1], pose[2]}, bounds});
    }
  }
  return views;
}

bool MotionWatch::stalled(double distance_remaining, int seconds) {
  if (!std::isfinite(distance_remaining)) return false;
  // Reset only on real progress toward the goal. Nav2 recovery spin/backup
  // moves the base but does not reduce distance_remaining, so it cannot hide
  // a planner/controller loop behind the old 0.10 m displacement check.
  if (!since_ || distance_remaining < best_ - 0.10) {
    best_ = distance_remaining;
    since_ = seconds;
  }
  return seconds - *since_ >= 40;
}

string Mission::describe() const {
  string text = intent + " " + (selector.empty() ? "" : selector + " ") + target;
  if (!relation.empty()) text += " " + relation + " " + references.at(0);
  if (references.size() == 2) text += " and " + references[1];
  return text + " in " + room;
}

TaskManager::TaskManager(Views views) : views_(std::move(views)) {}

namespace {
std::vector<string> split(const string &text, const std::regex &separator) {
  return {std::sregex_token_iterator(text.begin(), text.end(), separator, -1),
          std::sregex_token_iterator()};
}

void validate_name(const string &name) {
  static const std::regex valid(R"([\w'-]+(?: [\w'-]+){0,10})");
  static const std::regex forbidden(R"((^| )(and|or|beside|behind|between)( |$))");
  static const std::regex incomplete("a|an|the|it|something");
  if (!std::regex_match(name, valid) || std::regex_search(name, forbidden) ||
      std::regex_match(name, incomplete) ||
      (name.rfind("something ", 0) != 0 && (" " + name + " ").find(" with ") != string::npos))
    throw std::invalid_argument("Use one target and valid references.");
}
}  // namespace

Mission TaskManager::understand(string command) const {
  static const std::regex excluded(
      R"(\b(not|no|never|don|cancel|stop|avoid|count|many|color|colour|instead|without)\b)");
  static const std::regex request(
      R"((?:please )?(?:go to (?:the )?([^,]+),? (?:and )?)?)"
      R"((find|locate|look for|search(?: (?:the )?(.+?))? for|get|bring|fetch|retrieve))"
      R"( (?:me )?(?:(?:a|an|the) )?(.+?)(?:,? and bring it to me)?)");
  if (command.size() > 400) throw std::invalid_argument("Command too long");
  std::transform(command.begin(), command.end(), command.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  command = std::regex_replace(command, std::regex(R"(\s+)"), " ");
  command = std::regex_replace(command, std::regex("^[ .!]+|[ .!]+$"), "");
  std::smatch match;
  if (std::regex_search(command, excluded) || !std::regex_match(command, match, request))
    throw std::invalid_argument("Try 'Find a mug.'");

  Mission mission;
  const string verb = match[2];
  mission.intent = (verb == "get" || verb == "bring" || verb == "fetch" || verb == "retrieve" ||
                    std::regex_search(command, std::regex("and bring it to me$"))) ? "fetch" : "find";
  std::vector<string> places{match[1], match[3]};
  string phrase = match[4];
  static const std::regex selector("^(nearest|closest|leftmost|rightmost) ");
  if (std::regex_search(phrase, match, selector)) {
    mission.selector = match[1];
    phrase = match.suffix().str();
  }

  // Split spatial relations before locations to preserve "in front of".
  static const std::regex relation(
      " (beside|next to|to the left of|to the right of|left of|right of|in front of|behind|between) (?:the |an? )?");
  if (std::regex_search(phrase, match, relation)) {
    mission.target = match.prefix();
    mission.relation = match[1];
    if (mission.relation.rfind("to the ", 0) == 0) mission.relation.erase(0, 7);
    phrase = match.suffix().str();
    if (std::regex_search(phrase, relation))
      throw std::invalid_argument("Only one spatial relation is supported.");
  }

  // "turn on" and "switch on" describe a function, not a location.
  static const std::regex location(" (in|from(?! in | on | at )|on|near|at) (?:the )?");
  string object = phrase;
  for (std::sregex_iterator it(phrase.begin(), phrase.end(), location), end; it != end; ++it) {
    auto prefix = phrase.substr(0, it->position());
    if ((*it)[1] == "on" && std::regex_search(prefix, std::regex("(turn|switch)$"))) continue;
    object = prefix;
    auto suffix = it->suffix().str();
    for (const auto &place : split(suffix, location)) places.push_back(place);
    break;
  }
  if (mission.relation.empty()) {
    mission.target = object;
  } else {
    mission.references = split(object, std::regex(" and (?:the |an? )?"));
    if (mission.references.size() != (mission.relation == "between" ? 2u : 1u))
      throw std::invalid_argument("Wrong number of reference objects.");
    for (const auto &ref : mission.references) validate_name(ref);
  }
  validate_name(mission.target);
  for (auto place : places) {
    if (place.empty() || place == "house") continue;
    if (views_.count(place)) place = views_.at(place).room;
    else if (place == "kitchen counter") place = "kitchen";
    else if (std::none_of(views_.begin(), views_.end(),
                          [&](const auto &item) { return item.second.room == place; }))
      throw std::invalid_argument("Unknown search location: " + place);
    if (mission.room != "house" && mission.room != place)
      throw std::invalid_argument("Choose one room or the whole house.");
    mission.room = place;
  }
  if (mission.room != "house") {
    for (const auto &[name, view] : views_) {
      if (view.room == mission.room) {
        mission.bounds = view.bounds;
        break;
      }
    }
  }
  return mission;
}

std::vector<string> TaskManager::available(const Mission &m, const History &history) const {
  std::vector<string> names;
  for (const auto &[name, view] : views_)
    if (!history.count(name) && (m.room == "house" || m.room == view.room))
      names.push_back(name);
  return names;
}

template<class Distance>
std::optional<string> TaskManager::next_view(const Mission &m, const History &history,
                                           Distance distance) const {
  std::optional<string> best;
  double shortest = 0;
  for (const auto &name : available(m, history)) {
    auto length = distance(views_.at(name));
    if (length && (!best || *length < shortest)) {
      best = name;
      shortest = *length;
    }
  }
  return best;
}

std::optional<string> TaskManager::preview(const Mission &m) const {
  return next_view(m, {}, [](const View &view) {
    return std::optional{std::hypot(view.pose.x + 2.5, view.pose.y + 0.5)};
  });
}

Travel TaskManager::approach(TaskNode &robot, const Mission &mission, const View &view,
                             const string &name) const {
  const auto start = robot.position();
  constexpr double pi = 3.141592653589793;
  std::vector<Pose> turns;
  if (view.room == "bedroom" && start.y < 0.2) {
    if (start.x > 0.12) turns.push_back({0.55, -0.50, pi});
    if (start.x > -2.38) turns.push_back({-2.69, -0.50, pi / 2});
    turns.push_back({-2.69, 0.85, 0});
  }
  if (view.room == "kitchen") {
    if (start.x < 0 && start.y < 0) turns.push_back({0.55, -0.46, 0});
    if (start.x < 1.1 && start.y < 1.55 && view.pose.x > 1.0)
      turns.push_back({0.62, 1.92, 1.57});
  }
  for (auto pose : turns) {
    auto step = robot.navigate(pose, true, mission, name);
    if (step.found || !step.reached) return step;
  }
  return robot.navigate(view.pose, false, mission, name);
}

std::optional<string> TaskManager::plan_view(TaskNode &robot, const Mission &m,
                                            const History &history) const {
  const auto start = robot.position();
  std::vector<std::pair<double, string>> candidates;
  for (const auto &name : available(m, history)) {
    const auto &pose = views_.at(name).pose;
    candidates.emplace_back(std::hypot(pose.x - start.x, pose.y - start.y), name);
  }
  std::sort(candidates.begin(), candidates.end());
  std::optional<std::pair<double, string>> best;
  for (const auto &[minimum, name] : candidates) {
    if (best && minimum > best->first) break;
    if (auto length = robot.path_length(views_.at(name), start)) {
      auto route = std::make_pair(*length, name);
      if (!best || route < *best) best = route;
    }
  }
  return best ? std::optional{best->second} : std::nullopt;
}

int TaskManager::execute(TaskNode &robot, const Mission &m) const {
  const auto started = Clock::now();
  size_t visited = 0;
  auto found = [&](const Target &target, const string &where) {
    const auto &p = target.point;
    std::cout << std::fixed << std::setprecision(3)
              << "[SEARCH] Found " << m.target << " at " << where
              << " | bbox [" << target.box[0] << ", " << target.box[1]
              << ", " << target.box[2] << ", " << target.box[3] << "]"
              << " | XYZ (" << p.x << ", " << p.y << ", " << p.z << ") m\n";
    if (m.intent == "fetch") std::cout << "Pickup unavailable.\n";
    robot.print_timing(started, visited);
    return 0;
  };

  // A scoped request only inspects viewpoints in the specified room.
  if (m.room == "house") {
    std::cout << "Checking current view" << std::endl;
    if (auto p = robot.observe(m, true)) return found(*p, "current view");
  }
  History history;
  const auto scoped = available(m, {});
  while (auto name = plan_view(robot, m, history)) {
    history.insert(*name);
    const auto &view = views_.at(*name);
    auto travel = approach(robot, m, view, *name);
    if (travel.found) return found(*travel.found, "en route to " + *name);
    if (!travel.reached) {
      const auto position = robot.position();
      if (std::hypot(position.x - view.pose.x, position.y - view.pose.y) > 0.22) {
        std::cout << "Navigation failed." << std::endl;
        continue;
      }
      // The goal orientation can time out even when the viewpoint is visible.
      std::cout << "Checking from near " << *name << std::endl;
    }
    ++visited;
    if (auto p = robot.observe(m)) return found(*p, *name);
  }
  std::cout << "Target not found. Checked " << visited << "/" << scoped.size() << " viewpoints.\n";
  robot.print_timing(started, visited);
  return 2;
}

int run(int argc, char **argv) {
  namespace po = boost::program_options;
  Options opts;
  po::options_description cli("Find objects with Nav2 and Florence-2");
  cli.add_options()
      ("help,h", "Show usage")
      ("text", po::value(&opts.text)->required(), "English command")
      ("plan-only", po::bool_switch(&opts.preview), "Preview without moving")
      ("inference-hz", po::value(&opts.inference_hz)->default_value(2.0),
       "Maximum RGB inference dispatch rate during navigation");
  po::variables_map args;
  po::store(po::parse_command_line(argc, argv, cli), args);
  if (args.count("help")) { std::cout << cli << '\n'; return 0; }
  po::notify(args);
  const auto root = ament_index_cpp::get_package_share_directory("vision");
  TaskManager manager(load_views(root + "/config/viewpoints.yaml"));
  auto mission = manager.understand(opts.text);
  std::cout << "Command: " << opts.text << "\nPlan: " << mission.describe() << std::endl;
  if (opts.preview) {
    std::cout << "First viewpoint from spawn: "
              << manager.preview(mission).value_or("None") << '\n';
    return 0;
  }
  rclcpp::init(0, nullptr);
  if (!(opts.inference_hz > 0 && opts.inference_hz <= 30.0))
    throw std::invalid_argument("--inference-hz must be greater than 0 and at most 30");
  TaskNode node(opts.inference_hz);
  node.wait_until_ready();
  return manager.execute(node, mission);
}
}  // namespace vision::search

int main(int argc, char **argv) {
  int code = 1;
  try {
    code = vision::search::run(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
  }
  if (rclcpp::ok()) rclcpp::shutdown();
  return code;
}
