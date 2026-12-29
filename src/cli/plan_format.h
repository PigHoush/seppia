#pragma once

#include "engine/options.h"
#include "mem/plan.h"

#include <iostream>
#include <string>

namespace seppia::cli {

std::string format_plan(const mem::MemoryPlan& plan, bool as_json = false);

int run_plan_options(const Options& options, bool as_json, const engine::PlanHardware& hw,
                     std::ostream& out = std::cout, std::ostream& err = std::cerr);

int run_plan(int argc, char** argv, const engine::PlanHardware& hw, std::ostream& out = std::cout,
             std::ostream& err = std::cerr);

}  // namespace seppia::cli
