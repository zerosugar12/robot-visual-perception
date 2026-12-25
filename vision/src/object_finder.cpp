#include <ament_index_cpp/get_package_share_directory.hpp>
#include <vision/srv/locate.hpp>
#include <boost/program_options.hpp>
#include <message_filters/subscriber.hpp>
#include <message_filters/time_synchronizer.hpp>
#include <nav2_msgs/action/compute_path_to_pose.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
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
using Image = sensor_msgs::msg::Image;
using Info = sensor_msgs::msg::CameraInfo;
using ResultCode = rclcpp_action::ResultCode;

struct Pose { double x, y, yaw; };
struct Point { double x, y, z; };
struct View {
  std::string room;
  Pose pose;
};
struct Mission {
  std::string intent, target, room = "apartment", relation, selector;
  std::vector<std::string> references;
  std::string describe() const;
};

using Views = std::map<std::string, View>;
using History = std::set<std::string>;

class MotionWatch {
 public:
  bool stalled(double x, double y, int seconds);
 private:
  double x_{}, y_{};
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
  bool approach(TaskNode &, const View &) const;

  template<class Distance>
  std::optional<std::string> next_view(const Mission &, const History &, Distance) const;
};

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

class TaskNode final : public rclcpp::Node {
 public:
  TaskNode()
      : Node("object_search"), tf_(get_clock()), listener_(tf_),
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
  }

  void wait_until_ready() {
    if (!vision_->wait_for_service(30s)) throw std::runtime_error("Vision unavailable.");
    if (!nav_->wait_for_action_server(45s)) throw std::runtime_error("Nav2 unavailable");
    wait([&] { return tf_.canTransform("map", "base_link", tf2::TimePointZero); },
         30s, "Localization is not ready");
    if (!paths_->wait_for_action_server(15s)) throw std::runtime_error("Nav2 path planner unavailable");
  }

  Point position() {
    auto t = tf_.lookupTransform("map", "base_link", tf2::TimePointZero).transform.translation;
    return {t.x, t.y, t.z};
  }

  std::optional<double> path_length(const View &view) {
    Plan::Goal goal;
    goal.goal = goal_pose(view.pose);
    auto pending = paths_->async_send_goal(goal);
    auto handle = await(pending, 6s, "Path planner unavailable");
    if (!handle) return std::nullopt;
    auto result = paths_->async_get_result(handle);
    if (!spin_until([&] { return ready(result); }, 10s)) {
      paths_->async_cancel_goal(handle);
      throw std::runtime_error("Path planning timed out");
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

  bool navigate(Pose p, bool transit) {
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
      RCLCPP_WARN(get_logger(), "Navigation timed out or stalled");
    const bool reached = progress->reached;
    if (!ready(result)) {
      auto cancel = nav_->async_cancel_goal(handle);
      await(cancel, 5s, "Nav2 cancel timed out");
    }
    auto status = await(result, 8s, "Nav2 did not stop").code;
    return status == ResultCode::SUCCEEDED || (reached && status == ResultCode::CANCELED);
  }

  std::optional<Point> observe(const Mission &m) {
    const auto after = Clock::now() + 600ms;
    wait([&] { return Clock::now() >= after; }, 3s, "Camera wait failed");
    frame_.reset();
    wait([&] { return frame_ && info_; }, 12s, "No synced RGB-D frames or camera info");
    // Use the transform at capture time.
    auto request = make_request(m);
    request->image = *frame_;
    request->depth = *meters_;
    request->info = *info_;
    const auto &header = request->image.header;
    auto transform = tf_.lookupTransform("map", header.frame_id, rclcpp::Time(header.stamp),
                                         rclcpp::Duration::from_seconds(6));
    const auto response = locate(request);
    if (!response->found) return std::nullopt;
    geometry_msgs::msg::PointStamped camera, map;
    camera.header = header;
    camera.point.x = response->point[0];
    camera.point.y = response->point[1];
    camera.point.z = response->point[2];
    tf2::doTransform(camera, map, transform);
    return Point{map.point.x, map.point.y, map.point.z};
  }

 private:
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
    for (const auto &place : room.second) {
      const auto name = place.first.as<string>();
      const auto data = place.second;
      const auto pose = data["pose"].as<std::vector<double>>();
      if (pose.size() != 3 || views.count(name))
        throw std::invalid_argument("Invalid or duplicate viewpoint: " + name);
      views.emplace(name, View{room.first.as<string>(), {pose[0], pose[1], pose[2]}});
    }
  }
  return views;
}

bool MotionWatch::stalled(double x, double y, int seconds) {
  if (!since_ || std::hypot(x - x_, y - y_) >= 0.10) {
    x_ = x;
    y_ = y;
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
    if (place.empty() || place == "apartment") continue;
    if (views_.count(place)) place = views_.at(place).room;
    else if (place == "kitchen counter") place = "kitchen";
    else if (std::none_of(views_.begin(), views_.end(),
                          [&](const auto &item) { return item.second.room == place; }))
      throw std::invalid_argument("Unknown search location: " + place);
    if (mission.room != "apartment" && mission.room != place)
      throw std::invalid_argument("Choose one room or the whole apartment.");
    mission.room = place;
  }
  return mission;
}

std::vector<string> TaskManager::available(const Mission &m, const History &history) const {
  std::vector<string> names;
  for (const auto &[name, view] : views_)
    if (!history.count(name) && (m.room == "apartment" || m.room == view.room))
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

bool TaskManager::approach(TaskNode &robot, const View &view) const {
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
  for (auto pose : turns)
    if (!robot.navigate(pose, true)) return false;
  return robot.navigate(view.pose, false);
}

int TaskManager::execute(TaskNode &robot, const Mission &m) const {
  History history;
  const auto scoped = available(m, {});
  size_t visited = 0;
  while (true) {
    auto name = next_view(m, history, [&](const View &view) { return robot.path_length(view); });
    if (!name) break;
    history.insert(*name);
    const auto &view = views_.at(*name);
    std::cout << "Navigating to " << *name << std::endl;
    if (!approach(robot, view)) {
      std::cout << "Navigation failed." << std::endl;
      continue;
    }
    ++visited;
    if (auto p = robot.observe(m)) {
      std::cout << "Found " << m.target << " at " << *name
                << ". Map position (m): (" << p->x << ", " << p->y << ", " << p->z << ").\n";
      if (m.intent == "fetch") std::cout << "Pickup unavailable.\n";
      return 0;
    }
  }
  std::cout << "Target not found. Checked " << visited << "/" << scoped.size() << " viewpoints.\n";
  return 2;
}

int run(int argc, char **argv) {
  namespace po = boost::program_options;
  Options opts;
  po::options_description cli("Find objects with Nav2 and Florence-2");
  cli.add_options()
      ("help,h", "Show usage")
      ("text", po::value(&opts.text)->required(), "English command")
      ("plan-only", po::bool_switch(&opts.preview), "Preview without moving");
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
  TaskNode node;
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
