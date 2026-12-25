#include "tasks/strategy.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <vision/srv/locate.hpp>
#include <boost/program_options.hpp>
#include <semantic_mapping/srv/object_map.hpp>
#include <message_filters/subscriber.hpp>
#include <message_filters/time_synchronizer.hpp>
#include <nav2_msgs/action/compute_path_to_pose.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include <chrono>
#include <cmath>
#include <future>
#include <iostream>

namespace tasks {
using namespace std::chrono_literals;
using ObjectMap = semantic_mapping::srv::ObjectMap;
using Clock = std::chrono::steady_clock;
using Navigate = nav2_msgs::action::NavigateToPose;
using Plan = nav2_msgs::action::ComputePathToPose;
using Locate = vision::srv::Locate;
using Image = sensor_msgs::msg::Image;
using Info = sensor_msgs::msg::CameraInfo;
using ResultCode = rclcpp_action::ResultCode;

struct Options {
  std::string text;
  bool preview = false;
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

class TaskNode final : public rclcpp::Node, public Robot {
 public:
  TaskNode()
      : Node("tasks_search"), tf_(get_clock()), listener_(tf_),
        rgb_(this, "/camera/image", rmw_qos_profile_sensor_data),
        depth_(this, "/camera/depth_image", rmw_qos_profile_sensor_data),
        sync_(rgb_, depth_, 4) {
    nav_ = rclcpp_action::create_client<Navigate>(this, "navigate_to_pose");
    paths_ = rclcpp_action::create_client<Plan>(this, "compute_path_to_pose");
    vision_ = create_client<Locate>("/vision/locate");
    calibration_ = create_subscription<Info>("/camera/camera_info", rclcpp::SensorDataQoS(),
        [this](Info::ConstSharedPtr info) { info_ = info; });
    sync_.registerCallback([this](const Image::ConstSharedPtr &rgb, const Image::ConstSharedPtr &depth, const auto &...) {
      frame_ = rgb;
      meters_ = depth;
    });
    executor_.add_node(get_node_base_interface());
    memory_ = create_client<ObjectMap>("/semantic_map/objects_query");
  }

  void wait_until_ready() {
    if (!vision_->wait_for_service(30s)) throw std::runtime_error("Start the vision service first.");
    if (!memory_->wait_for_service(10s)) throw std::runtime_error("Semantic map unavailable");
    if (!nav_->wait_for_action_server(45s)) throw std::runtime_error("Nav2 unavailable");
    wait([&] { return tf_.canTransform("map", "base_link", tf2::TimePointZero); },
         30s, "Localization is not ready");
    if (!paths_->wait_for_action_server(15s)) throw std::runtime_error("Nav2 path planner unavailable");
  }

  Point position() override {
    auto t = tf_.lookupTransform("map", "base_link", tf2::TimePointZero).transform.translation;
    return {t.x, t.y, t.z};
  }

  std::optional<double> path_length(const View &view) override {
    Plan::Goal goal;
    goal.goal = goal_pose(view.pose);
    auto pending = paths_->async_send_goal(goal);
    auto handle = await(pending, 6s, "Path planner unavailable");
    if (!handle) return std::nullopt;
    auto result = paths_->async_get_result(handle);
    if (!spin_until([&] { return ready(result); }, 10s)) {
      paths_->async_cancel_goal(handle);
      throw std::runtime_error("Path computation timed out");
    }
    auto response = result.get();
    if (response.code != ResultCode::SUCCEEDED) return std::nullopt;
    const auto &points = response.result->path.poses;
    if (points.empty()) return std::nullopt;
    const auto &last = points.back().pose.position;
    if (std::hypot(last.x - view.pose.x, last.y - view.pose.y) > 0.2) return std::nullopt;
    double length = 0;
    for (size_t i = 1; i < points.size(); ++i) {
      const auto &a = points[i-1].pose.position;
      const auto &b = points[i].pose.position;
      length += std::hypot(b.x - a.x, b.y - a.y);
    }
    return length;
  }

  bool navigate(Pose p, bool transit) override {
    Navigate::Goal goal;
    goal.pose = goal_pose(p);
    struct Progress { MotionWatch watch; bool reached = false, stalled = false; };
    auto progress = std::make_shared<Progress>();
    rclcpp_action::Client<Navigate>::SendGoalOptions options;
    options.feedback_callback = [progress, p, transit](auto, auto feedback) {
      const auto &current = feedback->current_pose;
      if (current.header.frame_id != "map") return;
      const auto &pos = current.pose.position;
      progress->stalled = progress->watch.stalled(pos.x, pos.y, feedback->navigation_time.sec);
      progress->reached = transit && std::hypot(pos.x - p.x, pos.y - p.y) <= 0.14;
    };
    auto pending = nav_->async_send_goal(goal, options);
    auto handle = await(pending, 10s, "No response from Nav2");
    if (!handle) throw std::runtime_error("Nav2 rejected the goal.");
    auto result = nav_->async_get_result(handle);
    const bool finished = spin_until([&] {
      return ready(result) || progress->reached || progress->stalled;
    }, 180s);
    if (!finished || progress->stalled)
      RCLCPP_WARN(get_logger(), "Canceling navigation after timeout or stalled motion");
    const bool reached = progress->reached;
    if (!ready(result)) {
      auto cancel = nav_->async_cancel_goal(handle);
      await(cancel, 5s, "No response to navigation cancellation");
    }
    auto status = await(result, 8s, "Nav2 did not stop after cancellation").code;
    return status == ResultCode::SUCCEEDED || (reached && status == ResultCode::CANCELED);
  }

  Scores semantic_scores(const Mission &m) override {
    auto map = query_map(std::make_shared<ObjectMap::Request>());
    Scores scores;
    auto noun = [](const std::string &s) { return s.substr(s.rfind(' ') + 1); };
    for (size_t i = 0; i < map->labels.size(); ++i) {
      const auto &label = map->labels[i];
      double value = label == m.target ? 3 : noun(label) == noun(m.target) ? 2 : 0;
      for (const auto &ref : m.references)
        if (noun(label) == noun(ref)) value = std::max(value, 1.);
      if (value > 0) {
        auto &score = scores[map->viewpoints[i]];
        score = std::max(score, value);
        std::cout << "Semantic hint: " << label << " at " << map->viewpoints[i] << std::endl;
      }
    }
    return scores;
  }

  std::optional<Point> observe(const Mission &m, const std::string &name, const View &view) override {
    const auto after = Clock::now() + 600ms;
    wait([&] { return Clock::now() >= after; }, 3s, "Camera wait failed");
    frame_.reset();
    wait([&] { return frame_ && info_; }, 12s, "No synchronized RGB-D and CameraInfo");
    // Freeze the frame and its transform before inference spins the executor again.
    auto request = make_request(m);
    request->image = *frame_;
    request->depth = *meters_;
    request->info = *info_;
    const auto &header = request->image.header;
    auto transform = tf_.lookupTransform("map", header.frame_id, rclcpp::Time(header.stamp),
                                         rclcpp::Duration::from_seconds(6));
    const auto response = locate(request);
    auto to_map = [&](const geometry_msgs::msg::Point &p) {
      geometry_msgs::msg::PointStamped camera, map;
      camera.header = header;
      camera.point = p;
      tf2::doTransform(camera, map, transform);
      return map.point;
    };
    auto update = std::make_shared<ObjectMap::Request>();
    update->viewpoint = name;
    update->room = view.room;
    update->surface = view.surface;
    update->labels = response->labels;
    for (const auto &point : response->positions) update->positions.push_back(to_map(point));
    query_map(update);
    if (!response->found) return std::nullopt;
    geometry_msgs::msg::Point target;
    target.x = response->point[0];
    target.y = response->point[1];
    target.z = response->point[2];
    const auto point = to_map(target);
    return Point{point.x, point.y, point.z};
  }

 private:
  rclcpp::Client<ObjectMap>::SharedPtr memory_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  tf2_ros::Buffer tf_;
  tf2_ros::TransformListener listener_;
  message_filters::Subscriber<Image> rgb_, depth_;
  message_filters::TimeSynchronizer<Image, Image> sync_;
  rclcpp::Subscription<Info>::SharedPtr calibration_;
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

  ObjectMap::Response::SharedPtr query_map(ObjectMap::Request::SharedPtr req) {
    auto pending = memory_->async_send_request(req);
    auto result = await(pending, 10s, "Semantic map timeout");
    if (!result->success) throw std::runtime_error(result->error);
    return result;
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

int run(int argc, char **argv) {
  namespace po = boost::program_options;
  Options opts;
  po::options_description cli("Task Manager semantic object search");
  cli.add_options()
      ("help,h", "Show usage")
      ("text", po::value(&opts.text)->required(), "English command")
      ("plan-only", po::bool_switch(&opts.preview), "Preview without ROS or robot motion");
  po::variables_map args;
  po::store(po::parse_command_line(argc, argv, cli), args);
  if (args.count("help")) { std::cout << cli << '\n'; return 0; }
  po::notify(args);
  const auto root = ament_index_cpp::get_package_share_directory("tasks");
  TaskManager manager(load_views(root + "/config/semantic_map.yaml"));
  auto mission = manager.understand(opts.text);
  std::cout << "Command: " << opts.text << "\nPlan: " << mission.describe() << std::endl;
  if (opts.preview) {
    std::cout << "Preview (cold start, straight-line distance from spawn): "
              << manager.preview(mission).value_or("None") << '\n';
    return 0;
  }
  rclcpp::init(0, nullptr);
  TaskNode node;
  node.wait_until_ready();
  return manager.execute(node, mission);
}
}  // namespace tasks

int main(int argc, char **argv) {
  int code = 1;
  try {
    code = tasks::run(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
  }
  if (rclcpp::ok()) rclcpp::shutdown();
  return code;
}
