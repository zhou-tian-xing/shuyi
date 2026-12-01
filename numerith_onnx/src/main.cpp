// numerith_onnx_engine: protocol-v2 front end for the ONNX score network.
//
// stdout is the protocol channel: nothing but `=`, `?` and `info` lines is ever
// written there.  Diagnostics go to stderr.
#include "protocol.h"

#include <windows.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string utf8(const std::wstring& text) {
    if (text.empty()) return {};
    const int length = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                                           nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<std::size_t>(length), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), length,
                        nullptr, nullptr);
    return out;
}

std::string exeDirectory() {
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length =
            GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0) return {};
        if (length < buffer.size()) {
            buffer.resize(length);
            break;
        }
        buffer.resize(buffer.size() * 2);
    }
    return utf8(std::filesystem::path(buffer).parent_path().wstring());
}

bool isFile(const std::string& path) {
    std::error_code error;
    return !path.empty() && std::filesystem::is_regular_file(std::filesystem::path(path), error);
}

std::string findModel() {
    if (const char* fromEnv = std::getenv("NUMERITH_ONNX_MODEL")) {
        if (isFile(fromEnv)) return fromEnv;
    }
    std::vector<std::string> candidates;
    const std::string exeDir = exeDirectory();
    if (!exeDir.empty()) {
        candidates.push_back((std::filesystem::path(exeDir) / "model" / "numerith_fp32.onnx").string());
        candidates.push_back(
            (std::filesystem::path(exeDir).parent_path() / "model" / "numerith_fp32.onnx").string());
    }
    candidates.push_back("numerith_fp32.onnx");
    candidates.push_back("model/numerith_fp32.onnx");
    candidates.push_back("numerith_onnx/model/numerith_fp32.onnx");
#ifdef NUMERITH_ONNX_SOURCE_DIR
    candidates.push_back(std::string(NUMERITH_ONNX_SOURCE_DIR) + "/model/numerith_fp32.onnx");
#endif
    for (const std::string& candidate : candidates) {
        if (isFile(candidate)) return candidate;
    }
    return {};
}

void usage() {
    std::cerr
        << "usage: numerith_onnx_engine [options]\n"
        << "  --model <path>     ONNX score model (default: model/numerith_fp32.onnx)\n"
        << "  --runtime <dir>    directory containing onnxruntime.dll\n"
        << "  --visits <n>       default visit budget (default 64)\n"
        << "  --cpuct <value>    PUCT constant in score/10 units (default 0.25)\n"
        << "  --a <value>        A value (default 0.5 for nopass)\n"
        << "  --ruleset <name>   classic, blocking or nopass (default nopass)\n"
        << "  --threads <n>      ONNX Runtime intra-op threads\n"
        << "  --help\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model = findModel();
    std::string runtimeDir;
    numerith::ScoreMctsConfig config;
    int visits = 64;
    int threads = 0;
    numerith::OnnxBackend backend = numerith::OnnxBackend::Auto;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            usage();
            return 0;
        } else if (arg == "--model") {
            model = next("--model");
        } else if (arg == "--runtime") {
            runtimeDir = next("--runtime");
        } else if (arg == "--visits") {
            visits = std::stoi(next("--visits"));
        } else if (arg == "--cpuct") {
            config.cpuct = std::stod(next("--cpuct"));
        } else if (arg == "--a") {
            config.aValue = std::stod(next("--a"));
        } else if (arg == "--threads") {
            threads = std::stoi(next("--threads"));
        } else if (arg == "--backend" || arg == "--provider") {
            const std::string value = next("--backend");
            if (value == "cuda") backend = numerith::OnnxBackend::Cuda;
            else if (value == "cpu") backend = numerith::OnnxBackend::Cpu;
            else if (value == "auto" || value == "onnx") backend = numerith::OnnxBackend::Auto;
            else {
                std::cerr << "unknown backend: " << value << "\n";
                return 2;
            }
        } else if (arg == "--ruleset") {
            const std::string value = next("--ruleset");
            if (!shuyi::parseRuleset(value, config.ruleset)) {
                std::cerr << "unknown ruleset: " << value << "\n";
                return 2;
            }
        } else {
            std::cerr << "unknown option: " << arg << "\n";
            usage();
            return 2;
        }
    }

    if (model.empty()) {
        std::cerr << "no ONNX model found; pass --model <path> or use `set_model` in the "
                     "protocol\n";
    }

    numerith::ProtocolSession session(model, runtimeDir, config, threads, backend);
    session.setDefaultVisits(visits);
    std::string line;
    while (!session.finished() && std::getline(std::cin, line)) {
        session.handle(line);
    }
    return 0;
}
