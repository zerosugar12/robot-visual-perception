#pragma once

#include <string>

namespace vision {
inline std::string strip(const std::string &s, const std::string &chars = " \r\n\t") {
  const auto start = s.find_first_not_of(chars);
  if (start == std::string::npos) return {};
  return s.substr(start, s.find_last_not_of(chars) - start + 1);
}
}  // namespace vision
