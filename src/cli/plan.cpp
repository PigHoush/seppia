#include "cli/args.h"
#include "cli/commands.h"
#include "cli/plan_format.h"

#include "core/os.h"
#include "engine/live.h"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace seppia::cli {

int run_gpu_plan_dry_run(const Options& options, bool as_json,
                         const std::filesystem::path& json_out_path) {
    const engine::PlanHardware hw = engine::probe_live_hardware(options);
    if (json_out_path.empty()) {
        return run_plan_options(options, as_json, hw);
    }
    std::ostringstream ss;
    const int rc = run_plan_options(options, true, hw, ss, std::cerr);
    const std::string payload = ss.str();
    if (!payload.empty()) {
        if (json_out_path.has_parent_path()) {
            std::filesystem::create_directories(json_out_path.parent_path());
        }
        std::filesystem::path tmp_path = json_out_path;
        tmp_path += ".tmp." + std::to_string(os::process_id());
        std::FILE* fp = os::open_file_write(tmp_path);
        if (fp == nullptr) {
            throw std::runtime_error("cannot write " + os::path_utf8(json_out_path));
        }
        os::AtomicFile out(tmp_path, fp);
        if (std::fwrite(payload.data(), 1, payload.size(), out.file()) != payload.size()) {
            throw std::runtime_error("write failed for " + os::path_utf8(json_out_path));
        }
        out.commit(json_out_path, true);
    }
    return rc;
}

int cmd_plan(int argc, char** argv) {
    PlanFlags flags;
    ArgParser ap("seppia plan",
                 "Dry-run GPU/RAM/NVMe memory planner (reads checkpoint headers only).");
    add_flags(ap, flags);
    try {
        ap.parse_or_throw(argc, argv);
    } catch (const HelpRequested& h) {
        std::cout << ap.help(h.all);
        return 0;
    } catch (const ArgError& e) {
        std::cerr << ap.usage() << "seppia plan: error: " << e.what() << "\n";
        return 2;
    }
    try {
        const Options opt = build_engine_options(ap, flags.engine);
        const engine::PlanHardware hw = engine::probe_live_hardware(opt);
        return run_plan_options(opt, flags.as_json, hw);
    } catch (const std::exception& e) {
        std::cerr << "seppia plan: error: " << e.what() << "\n";
        return 2;
    }
}

}  // namespace seppia::cli
