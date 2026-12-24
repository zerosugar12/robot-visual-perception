#include "tasks/strategy.hpp"

#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace tasks {
using std::string;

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
      views[name] = {room.first.as<string>(), data["surface"].as<string>(),
                     {pose[0], pose[1], pose[2]}};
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
  return text + " in " + room + ": choose a reachable viewpoint, inspect scene, "
         "ground candidates, verify, localize and report. If inconclusive, select "
         "another view. Pickup and delivery unavailable.";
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
    throw std::invalid_argument("Specify one target and complete reference names.");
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
    throw std::invalid_argument("Expected an affirmative request to find or fetch one object.");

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
      throw std::invalid_argument("Check the number of reference objects.");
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
      throw std::invalid_argument("Specify one search room or the whole apartment.");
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

std::optional<string> TaskManager::next_view(const Mission &m, const History &history,
                                              const Scores &distances, const Scores &scores) const {
  auto names = available(m, history);
  double longest = 0;
  for (const auto &name : names)
    if (distances.count(name)) longest = std::max(longest, distances.at(name));
  if (longest == 0) longest = 1;
  std::optional<std::tuple<double, double, string>> best;
  for (const auto &name : names) {
    if (!distances.count(name)) continue;
    const double d = distances.at(name);
    const double score = scores.count(name) ? scores.at(name) : 0;
    auto rank = std::make_tuple(d / longest - 2 * score, d, name);
    if (!best || rank < *best) best = rank;
  }
  if (!best) return std::nullopt;
  return std::get<2>(*best);
}

std::optional<string> TaskManager::preview(const Mission &m) const {
  Scores distances;
  for (const auto &[name, view] : views_)
    distances[name] = std::hypot(view.pose.x + 2.5, view.pose.y + 0.5);
  return next_view(m, {}, distances);
}

bool TaskManager::approach(Robot &robot, const View &view) const {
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

int TaskManager::execute(Robot &robot, const Mission &m) const {
  History history;
  Scores scores;
  const auto scoped = available(m, {});
  for (const auto &name : scoped)
    if (auto score = robot.score_image(m, name)) scores[name] = *score;
  size_t visited = 0;
  while (true) {
    Scores distances;
    for (const auto &name : available(m, history))
      if (auto d = robot.path_length(views_.at(name))) distances[name] = *d;
    auto name = next_view(m, history, distances, scores);
    if (!name) break;
    history.insert(*name);
    const auto &view = views_.at(*name);
    std::cout << "Navigating to " << *name << std::endl;
    if (!approach(robot, view)) {
      std::cout << "Navigation failed." << std::endl;
      continue;
    }
    ++visited;
    if (auto p = robot.observe(m, *name, view)) {
      std::cout << "Simulated " << m.target << " detected at " << *name
                << ". Surface in map (m): (" << p->x << ", " << p->y << ", " << p->z << ").\n";
      if (m.intent == "fetch") std::cout << "Partial execution only. No arm available for pickup or delivery.\n";
      return 0;
    }
  }
  std::cout << "No confirmed target. Reached " << visited << "/" << scoped.size() << " scoped views.\n";
  return 2;
}
}  // namespace tasks
