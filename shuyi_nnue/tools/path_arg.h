// Model paths that survive a non-ASCII repository name.
//
// The repository lives under `F:\projects\数弈`.  A path that reaches a program
// through a Windows parent (Python, the pipeline, a .bat) arrives in the ANSI
// code page, while the same path typed in a UTF-8 shell arrives as UTF-8.  The
// two are indistinguishable byte-wise, so the tools try the UTF-8 reading first
// and fall back to converting from the ANSI code page -- the same policy as
// `shuyi::fopenUtf8` plus the conversion `shuyi::Utf8Args` does, chosen by which
// one actually opens the file.
#pragma once

#include "shuyi_nnue/net.h"

#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace shuyi::nnue::tools {

inline std::string ansiToUtf8(const std::string& text) {
#if defined(_WIN32)
    if (text.empty()) return text;
    const int wideLength = MultiByteToWideChar(CP_ACP, 0, text.c_str(), -1, nullptr, 0);
    if (wideLength <= 1) return text;
    std::wstring wide(static_cast<std::size_t>(wideLength - 1), L'\0');
    MultiByteToWideChar(CP_ACP, 0, text.c_str(), -1, wide.data(), wideLength);
    const int utf8Length =
        WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (utf8Length <= 1) return text;
    std::string out(static_cast<std::size_t>(utf8Length - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, out.data(), utf8Length, nullptr, nullptr);
    return out;
#else
    return text;
#endif
}

// Loads `path`, retrying through the ANSI -> UTF-8 conversion when the direct
// reading does not open.  Returns false and fills `error` only if both fail.
inline bool loadNet(Net& net, const std::string& path, std::string& error) {
    if (net.load(path, &error)) return true;
    const std::string converted = ansiToUtf8(path);
    if (converted != path && net.load(converted, &error)) return true;
    return false;
}

}  // namespace shuyi::nnue::tools
