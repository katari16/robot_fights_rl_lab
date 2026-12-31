// Observation contract for the masked G1 policy.
#ifndef OBSERVATION_CONFIG_HPP
#define OBSERVATION_CONFIG_HPP
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct ObservationConfig {
  std::string name;
  bool enabled;
  ObservationConfig(const std::string& n, bool e) : name(n), enabled(e) {}
};
struct EncoderConfig {
  int dimension = 64;
  bool use_fp16 = false;
  std::vector<ObservationConfig> encoder_observations;
};
struct FullObservationConfig {
  std::vector<ObservationConfig> observations;
  EncoderConfig encoder;
};

// Parses the scalar/list subset used by observations.yaml. Unknown settings
// fail explicitly so configuration mistakes cannot silently change control.
class ObservationConfigParser {
 public:
  static FullObservationConfig ParseFullConfig(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open observation config: " + path);
    FullObservationConfig config;
    enum class Section { None, Policy, Encoder, Reference };
    Section section = Section::None;
    std::string line;
    while (std::getline(input, line)) {
      line = Trim(line.substr(0, line.find('#')));
      if (line.empty()) continue;
      if (line == "observations:") { section = Section::Policy; continue; }
      if (line == "encoder:") { section = Section::Encoder; continue; }
      if (line == "encoder_observations:" && section == Section::Encoder) {
        section = Section::Reference; continue;
      }
      const auto colon = line.find(':');
      if (colon == std::string::npos) throw std::runtime_error("Invalid config line: " + line);
      const std::string key = Trim(line.substr(0, colon));
      const std::string value = Trim(line.substr(colon + 1));
      if (section == Section::Policy || section == Section::Reference) {
        auto& observations = section == Section::Policy
            ? config.observations : config.encoder.encoder_observations;
        if (key == "- name" && !value.empty()) observations.emplace_back(value, true);
        else if (key == "enabled" && !observations.empty()) observations.back().enabled = Bool(value);
        else throw std::runtime_error("Invalid observation setting: " + line);
      } else if (section == Section::Encoder) {
        if (key == "dimension") config.encoder.dimension = std::stoi(value);
        else if (key == "use_fp16") config.encoder.use_fp16 = Bool(value);
        else throw std::runtime_error("Unknown encoder setting: " + key);
      } else throw std::runtime_error("Setting outside config section: " + line);
    }
    if (config.observations.empty() || config.encoder.encoder_observations.empty())
      throw std::runtime_error("Policy and encoder observations are required");
    return config;
  }
 private:
  static std::string Trim(const std::string& value) {
    const auto first = value.find_first_not_of(" \t\r\"'");
    if (first == std::string::npos) return "";
    return value.substr(first, value.find_last_not_of(" \t\r\"'") - first + 1);
  }
  static bool Bool(const std::string& value) {
    if (value == "true") return true;
    if (value == "false") return false;
    throw std::runtime_error("Expected true or false, got: " + value);
  }
};
#endif
