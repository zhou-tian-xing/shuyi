#include "discovery.h"

#include "engine_client.h"

#include <windows.h>

#include <cstring>

namespace {

std::wstring widenAnsi(const std::string& text) {
    if (text.empty()) return std::wstring();
    const int length = MultiByteToWideChar(CP_ACP, 0, text.c_str(), -1, nullptr, 0);
    if (length <= 1) return std::wstring();
    std::wstring wide(static_cast<std::size_t>(length - 1), L'\0');
    MultiByteToWideChar(CP_ACP, 0, text.c_str(), -1, wide.data(), length);
    return wide;
}

std::vector<std::wstring> g_pathsTried;

std::vector<std::wstring> collectCandidates(const char* environmentVariable,
                                            const std::vector<std::wstring>& relativePaths,
                                            std::vector<std::wstring>* tried) {
    std::vector<std::wstring> paths;
    const auto push = [&](const std::wstring& path) {
        if (path.empty()) return;
        // The same binary is reachable through a junction, `..`, and the build
        // root; comparing raw strings would list (and probe) it twice.
        wchar_t full[MAX_PATH * 2]{};
        const DWORD length = GetFullPathNameW(path.c_str(), static_cast<DWORD>(MAX_PATH * 2), full,
                                              nullptr);
        const std::wstring normalized =
            (length > 0 && length < MAX_PATH * 2) ? std::wstring(full, length) : path;
        if (tried) tried->push_back(normalized);
        for (const std::wstring& seen : paths) {
            if (_wcsicmp(seen.c_str(), normalized.c_str()) == 0) return;
        }
        if (GetFileAttributesW(normalized.c_str()) != INVALID_FILE_ATTRIBUTES) {
            paths.push_back(normalized);
        }
    };

    if (environmentVariable && *environmentVariable) {
        char env[MAX_PATH * 2]{};
        const DWORD envLength = GetEnvironmentVariableA(environmentVariable, env, sizeof(env));
        if (envLength > 0 && envLength < sizeof(env)) {
            push(widenAnsi(std::string(env, envLength)));
        }
    }

    const std::wstring exeDir = engineClientDirectory();
    char cwd[MAX_PATH]{};
    const bool haveCwd = GetCurrentDirectoryA(MAX_PATH, cwd) > 0;
    const std::wstring cwdDir = haveCwd ? widenAnsi(std::string(cwd)) : std::wstring();
    for (const std::wstring& relative : relativePaths) {
        if (!exeDir.empty()) push(exeDir + relative);
        if (!cwdDir.empty()) push(cwdDir + relative);
    }
    return paths;
}

} // namespace

std::vector<std::wstring> engineCandidates() {
    g_pathsTried.clear();
    return collectCandidates(
        "SHUYI_ENGINE",
        {L"\\shuyi_engine.exe", L"\\..\\build-cuda\\shuyi_engine.exe",
         L"\\..\\build-cuda\\Release\\shuyi_engine.exe", L"\\..\\build\\shuyi_engine.exe",
         L"\\..\\build\\Release\\shuyi_engine.exe", L"\\build-cuda\\shuyi_engine.exe",
         L"\\build\\shuyi_engine.exe"},
        &g_pathsTried);
}

std::vector<std::wstring> onnxEngineCandidates() {
    return collectCandidates(
        "SHUYI_ONNX_ENGINE",
        {L"\\numerith_onnx_engine.exe",
         L"\\..\\numerith_onnx\\build\\numerith_onnx_engine.exe",
         L"\\..\\numerith_onnx\\build\\Release\\numerith_onnx_engine.exe",
         L"\\numerith_onnx\\build\\numerith_onnx_engine.exe",
         L"\\build\\numerith_onnx_engine.exe"},
        nullptr);
}

std::vector<std::wstring> probEngineCandidates() {
    return collectCandidates(
        "SHUYI_PROB_ENGINE",
        {L"\\shuyi_prob_engine.exe", L"\\..\\build\\shuyi_prob\\shuyi_prob_engine.exe",
         L"\\..\\build\\prob_direct\\shuyi_prob_engine.exe",
         L"\\..\\build\\shuyi_prob_engine.exe",
         L"\\build\\shuyi_prob\\shuyi_prob_engine.exe",
         L"\\build\\prob_direct\\shuyi_prob_engine.exe", L"\\build\\shuyi_prob_engine.exe"},
        nullptr);
}

const std::vector<std::wstring>& enginePathsTried() { return g_pathsTried; }

std::wstring engineClientDirectory() {
    char buffer[MAX_PATH]{};
    const DWORD length = GetModuleFileNameA(nullptr, buffer, MAX_PATH);
    if (length == 0 || length >= MAX_PATH) return std::wstring();
    std::string path(buffer, length);
    const std::size_t slash = path.find_last_of("/\\");
    const std::string dir = slash == std::string::npos ? std::string() : path.substr(0, slash);
    return widenAnsi(dir);
}

EngineProbe probeEngine(const std::wstring& path) {
    EngineProbe info;
    EngineClient probe;
    if (!probe.start(path, nullptr)) return info;
    std::string reply;
    if (!probe.command("capabilities", &reply, 10000)) {
        probe.stop();
        return info;
    }
    probe.stop();
    if (reply.rfind("= ", 0) != 0) return info;
    info.answered = true;
    info.raw = reply;
    const auto field = [&](const char* prefix) -> std::string {
        const std::size_t at = reply.find(prefix);
        if (at == std::string::npos) return {};
        std::size_t end = at + std::strlen(prefix);
        while (end < reply.size() && reply[end] != ' ') ++end;
        return reply.substr(at + std::strlen(prefix), end - (at + std::strlen(prefix)));
    };
    info.engine = field("engine=");
    info.backend = reply.find("cuda=1") != std::string::npos ? "cuda" : "cpu";
    info.visitBudget = reply.find("visits=1") != std::string::npos;
    info.proto = field("proto=");
    // The key is the command, the value is the model: an engine old enough to
    // predate both has neither, and one with a model that has no head answers
    // ownership=0 rather than leaving the key out.
    info.ownershipCommand = reply.find("ownership=") != std::string::npos;
    info.ownershipHead = field("ownership=") == "1";
    info.display = field("display=");
    info.modes = field("modes=");
    info.mode = field("mode=");
    return info;
}
