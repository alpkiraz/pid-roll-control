// Usage: pid_cli DT KP KI KD D_FILTER_TAU OUTPUT_LIMIT ANTI_WINDUP  < input.csv  > output.csv
// OUTPUT_LIMIT: a number, or "inf" for no limit.  ANTI_WINDUP: 0 or 1.
// Input lines:  setpoint,measurement
// Output lines: torque command
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "pid.hpp"

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "usage: pid_cli DT KP KI KD D_FILTER_TAU OUTPUT_LIMIT ANTI_WINDUP < input.csv\n";
        return 2;
    }
    const double dt = std::strtod(argv[1], nullptr);
    Pid pid(std::strtod(argv[2], nullptr), std::strtod(argv[3], nullptr),
            std::strtod(argv[4], nullptr), std::strtod(argv[5], nullptr),
            std::strtod(argv[6], nullptr), std::atoi(argv[7]) != 0);

    std::cout << std::setprecision(17);
    std::string line;
    while (std::getline(std::cin, line)) {
        double sp = 0.0, meas = 0.0;
        if (std::sscanf(line.c_str(), "%lf,%lf", &sp, &meas) != 2) continue;
        std::cout << pid.update(sp, meas, dt) << '\n';
    }
    return 0;
}
