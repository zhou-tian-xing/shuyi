#include "numerith/onnx_net.h"

#include <windows.h>

#include "onnxruntime_c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace numerith {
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

std::wstring wide(const std::string& text) {
    if (text.empty()) return {};
    const int length = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
                                           nullptr, 0);
    std::wstring out(static_cast<std::size_t>(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), length);
    return out;
}

std::string absolutePath(const std::string& path) {
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(path, error);
    return error ? path : absolute.string();
}

std::string exeDirectory() {
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, buffer.data(),
                                                static_cast<DWORD>(buffer.size()));
        if (length == 0) return {};
        if (length < buffer.size()) {
            buffer.resize(length);
            break;
        }
        buffer.resize(buffer.size() * 2);
    }
    return utf8(std::filesystem::path(buffer).parent_path().wstring());
}

std::vector<std::string> dllCandidates(const std::string& runtimeDir, const std::string& modelPath) {
    std::vector<std::string> roots;
    const auto add = [&](const std::string& root) {
        if (!root.empty()) roots.push_back(root);
    };
    add(runtimeDir);
    const std::string modelDir =
        modelPath.empty() ? std::string{} : std::filesystem::path(modelPath).parent_path().string();
    if (!modelDir.empty()) {
        add((std::filesystem::path(modelDir).parent_path() / "runtime").string());
        add(modelDir);
    }
    const std::string exeDir = exeDirectory();
    add(exeDir);
    if (!exeDir.empty()) add((std::filesystem::path(exeDir).parent_path() / "runtime").string());
    add(".");
    add("numerith_onnx/runtime");
#ifdef NUMERITH_ONNX_SOURCE_DIR
    add(std::string(NUMERITH_ONNX_SOURCE_DIR) + "/runtime");
#endif
    std::vector<std::string> candidates;
    for (const std::string& root : roots) {
        const std::filesystem::path candidate =
            std::filesystem::path(root) / L"onnxruntime.dll";
        candidates.push_back(candidate.string());
    }
    return candidates;
}

}  // namespace

void encodeFeatures(const shuyi::Position& position, std::int32_t* binary, float* overall) {
    const shuyi::Player side = position.sideToMove();
    for (int cell = 0; cell < kBoardCells; ++cell) {
        const int stone = position.stoneAt(cell);
        if (stone == 0) {
            binary[cell] = 0;
            continue;
        }
        const int number = stone > 0 ? stone : -stone;
        const bool mine = (stone > 0) == (side == shuyi::Player::Red);
        binary[cell] = mine ? number : 9 + number;
    }
    // The model's overall vector is the current margin (not the terminal one),
    // from the side to move, and excludes komi.
    const double margin =
        static_cast<double>(position.rawScore()) *
        (side == shuyi::Player::Red ? 1.0 : -1.0);
    overall[0] = static_cast<float>(margin / 10.0);
    const shuyi::Player opponent = shuyi::opponent(side);
    for (int number = 1; number <= 9; ++number) {
        overall[number] = static_cast<float>(position.remaining(side, number)) / 2.0f;
        overall[9 + number] = static_cast<float>(position.remaining(opponent, number)) / 2.0f;
    }
}

double scoreToWinrate(double score) {
    // Only a reporting transform.  Four points per logit unit is the same scale
    // the repository uses for its own score-to-win-rate display.
    return 1.0 / (1.0 + std::exp(-score / 4.0));
}

// KataGo-architecture contract.  The plane/global layout is documented in
// training/katago/numerith/features.py and must match it exactly: the trainer
// and the engine are the two ends of the same encoder.
void encodeFeaturesKatago(const shuyi::Position& position, double aValue, float* spatial,
                          float* global) {
    const shuyi::Player side = position.sideToMove();
    const bool redToMove = side == shuyi::Player::Red;
    const std::size_t planeSize = static_cast<std::size_t>(kBoardCells);
    std::fill(spatial, spatial + kKatagoPlanes * planeSize, 0.0f);

    auto plane = [&](int index) { return spatial + static_cast<std::size_t>(index) * planeSize; };
    std::fill(plane(0), plane(0) + planeSize, 1.0f);   // on-board mask, always 1
    std::fill(plane(21), plane(21) + planeSize, 1.0f); // bias plane
    if (redToMove) std::fill(plane(1), plane(1) + planeSize, 1.0f);

    for (int cell = 0; cell < kBoardCells; ++cell) {
        const int stone = position.stoneAt(cell);
        if (stone == 0) {
            plane(20)[cell] = 1.0f;
            continue;
        }
        const int number = stone > 0 ? stone : -stone;
        const bool mine = (stone > 0) == redToMove;
        const int index = (mine ? 2 : 11) + number - 1;
        plane(index)[cell] = 1.0f;
    }

    // global: A/10, mover's remaining counts /3, opponent's /3
    const shuyi::Player opponent = shuyi::opponent(side);
    global[0] = static_cast<float>(aValue / 10.0);
    for (int number = 1; number <= 9; ++number) {
        global[number] = static_cast<float>(position.remaining(side, number)) / 3.0f;
        global[9 + number] = static_cast<float>(position.remaining(opponent, number)) / 3.0f;
    }
}

struct OnnxNet::Impl {
    HMODULE library = nullptr;
    const OrtApi* api = nullptr;
    OrtEnv* env = nullptr;
    OrtSessionOptions* options = nullptr;
    OrtSession* session = nullptr;
    OrtMemoryInfo* memory = nullptr;

    std::string binaryName = "binary";
    std::string overallName = "overall";
    std::string policyName = "policy";
    std::string scoreName = "value_score10";

    // KataGo-architecture contract: 2 inputs, many outputs, three of which this
    // engine reads.  Their indices are resolved at load time because the graph's
    // output order is whatever the exporter produced.
    bool katago = false;
    double aValue = 0.5;
    std::string katagoPolicyName;
    std::string katagoScoreName;
    std::string katagoValueName;
    std::size_t katagoPolicyIndex = 0;
    std::size_t katagoScoreIndex = 0;
    std::size_t katagoValueIndex = 0;

    std::string modelPath;
    std::string modelName;
    std::string runtimePath;
    std::string provider = "cpu";
    std::string cudaError;
    bool cudaActive = false;
    int threads = 1;
    std::mutex runMutex;

    ~Impl() { release(); }

    void release() {
        if (api) {
            if (session) api->ReleaseSession(session);
            if (options) api->ReleaseSessionOptions(options);
            if (memory) api->ReleaseMemoryInfo(memory);
            if (env) api->ReleaseEnv(env);
        }
        if (library) {
            FreeLibrary(library);
        }
        library = nullptr;
        api = nullptr;
        env = nullptr;
        options = nullptr;
        session = nullptr;
        memory = nullptr;
    }

    bool fail(OrtStatus* status, const char* what, std::string* error) {
        std::string message = what;
        if (status && api) {
            message += ": ";
            message += api->GetErrorMessage(status);
            api->ReleaseStatus(status);
        }
        if (error) *error = message;
        return false;
    }

    bool check(OrtStatus* status, const char* what, std::string* error) {
        if (!status) return true;
        return fail(status, what, error);
    }

    bool checkShape(const char* role, OrtSession* sessionHandle, bool input, std::size_t index,
                    ONNXTensorElementDataType type, int expectedSecond, std::string* error) {
        OrtTypeInfo* info = nullptr;
        OrtStatus* status = input ? api->SessionGetInputTypeInfo(sessionHandle, index, &info)
                                  : api->SessionGetOutputTypeInfo(sessionHandle, index, &info);
        if (!check(status, "SessionGetTypeInfo", error)) return false;
        const OrtTensorTypeAndShapeInfo* shape = nullptr;
        status = api->CastTypeInfoToTensorInfo(info, &shape);
        if (!check(status, "CastTypeInfoToTensorInfo", error)) {
            api->ReleaseTypeInfo(info);
            return false;
        }
        ONNXTensorElementDataType actualType = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        std::size_t dims = 0;
        api->GetTensorElementType(shape, &actualType);
        api->GetDimensionsCount(shape, &dims);
        const bool typeOk = actualType == type;
        std::vector<int64_t> dimensions(dims, 0);
        if (dims) api->GetDimensions(shape, dimensions.data(), dims);
        api->ReleaseTypeInfo(info);
        if (!typeOk || dims != 2 || (dimensions[1] != expectedSecond)) {
            std::string message = "model contract mismatch for ";
            message += role;
            message += ": expected 2-D tensor with second dimension ";
            message += std::to_string(expectedSecond);
            if (error) *error = message;
            return false;
        }
        return true;
    }

    // Verify element type, rank and any statically-known dimension.  A dimension
    // of -1 in `expectedDims` means "may be dynamic" (normally the batch axis).
    bool checkDims(const char* role, bool input, std::size_t index,
                   ONNXTensorElementDataType type, const std::vector<int64_t>& expectedDims,
                   std::string* error) {
        OrtTypeInfo* info = nullptr;
        OrtStatus* status = input ? api->SessionGetInputTypeInfo(session, index, &info)
                                  : api->SessionGetOutputTypeInfo(session, index, &info);
        if (!check(status, "SessionGetTypeInfo", error)) return false;
        const OrtTensorTypeAndShapeInfo* shape = nullptr;
        status = api->CastTypeInfoToTensorInfo(info, &shape);
        if (!check(status, "CastTypeInfoToTensorInfo", error)) {
            api->ReleaseTypeInfo(info);
            return false;
        }
        ONNXTensorElementDataType actualType = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        std::size_t dims = 0;
        api->GetTensorElementType(shape, &actualType);
        api->GetDimensionsCount(shape, &dims);
        std::vector<int64_t> dimensions(dims, 0);
        if (dims) api->GetDimensions(shape, dimensions.data(), dims);
        api->ReleaseTypeInfo(info);

        bool ok = actualType == type && dims == expectedDims.size();
        for (std::size_t i = 0; ok && i < dims; ++i) {
            if (expectedDims[i] >= 0 && dimensions[i] != expectedDims[i]) ok = false;
        }
        if (!ok) {
            std::string message = "model contract mismatch for ";
            message += role;
            message += ": got ";
            message += std::to_string(dims);
            message += "-D";
            for (std::size_t i = 0; i < dims; ++i) {
                message += (i ? "x" : " [") + std::to_string(dimensions[i]);
            }
            message += "]";
            if (error) *error = message;
            return false;
        }
        return true;
    }

    std::string findName(bool input, std::size_t index, std::string* error) {
        OrtAllocator* allocator = nullptr;
        if (!check(api->GetAllocatorWithDefaultOptions(&allocator), "GetAllocator", error)) return {};
        char* name = nullptr;
        OrtStatus* status = input
                                ? api->SessionGetInputName(session, index, allocator, &name)
                                : api->SessionGetOutputName(session, index, allocator, &name);
        if (!check(status, "SessionGetName", error)) return {};
        std::string out = name ? name : "";
        if (name) api->AllocatorFree(allocator, name);
        return out;
    }
};

OnnxNet::OnnxNet() : impl_(std::make_unique<Impl>()) {}
OnnxNet::~OnnxNet() = default;

bool OnnxNet::load(const std::string& modelPath, std::string* error, const std::string& runtimeDir,
                   int threads, OnnxBackend backend) {
    impl_->release();
    impl_->provider = "cpu";
    impl_->cudaError.clear();
    impl_->cudaActive = false;
    if (error) error->clear();
    if (modelPath.empty()) {
        if (error) *error = "no ONNX model path";
        return false;
    }

    std::string loadError;
    for (const std::string& candidate : dllCandidates(runtimeDir, modelPath)) {
        const std::string absolute = absolutePath(candidate);
        // The GPU build loads onnxruntime_providers_cuda.dll from its own
        // directory.  An absolute path plus LOAD_WITH_ALTERED_SEARCH_PATH makes
        // Windows search that directory, which a plain LoadLibraryW does not.
        HMODULE library =
            LoadLibraryExW(wide(absolute).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!library) continue;
        using GetApiBaseFn = const OrtApiBase*(ORT_API_CALL*)();
        GetApiBaseFn getApiBase = nullptr;
        const FARPROC raw = GetProcAddress(library, "OrtGetApiBase");
        std::memcpy(&getApiBase, &raw, sizeof(getApiBase));
        if (!getApiBase) {
            FreeLibrary(library);
            loadError = "onnxruntime.dll has no OrtGetApiBase: " + absolute;
            continue;
        }
        const OrtApiBase* base = getApiBase();
        const OrtApi* api = base ? base->GetApi(ORT_API_VERSION) : nullptr;
        if (!api) {
            FreeLibrary(library);
            loadError = "onnxruntime.dll does not expose C API version " +
                        std::to_string(ORT_API_VERSION) + ": " + absolute;
            continue;
        }
        impl_->library = library;
        impl_->api = api;
        impl_->runtimePath = absolute;
        break;
    }
    if (!impl_->api) {
        if (error) {
            *error = loadError.empty() ? "cannot load onnxruntime.dll (looked next to the "
                                         "executable, the model, and numerith_onnx/runtime)"
                                       : loadError;
        }
        return false;
    }

    const OrtApi* api = impl_->api;
    if (!impl_->check(api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "numerith_onnx", &impl_->env),
                      "CreateEnv", error)) {
        impl_->release();
        return false;
    }
    if (threads <= 0) {
        if (const char* fromEnv = std::getenv("NUMERITH_ONNX_THREADS")) {
            threads = std::atoi(fromEnv);
        }
    }
    impl_->threads = threads > 0 ? threads : 4;

    const auto releaseOptions = [&]() {
        if (impl_->options) {
            api->ReleaseSessionOptions(impl_->options);
            impl_->options = nullptr;
        }
    };
    const auto makeOptions = [&](bool wantCuda, std::string* why) -> bool {
        releaseOptions();
        if (!impl_->check(api->CreateSessionOptions(&impl_->options), "CreateSessionOptions", why)) {
            return false;
        }
        api->SetIntraOpNumThreads(impl_->options, impl_->threads);
        api->SetSessionGraphOptimizationLevel(impl_->options, ORT_ENABLE_ALL);
        // A single leaf is the steady state; inter-op threads add nothing for a
        // straight-line graph and cost synchronization.
        api->SetInterOpNumThreads(impl_->options, 1);
        impl_->cudaActive = false;
        if (wantCuda) {
            OrtCUDAProviderOptions cuda{};
            cuda.device_id = 0;
            // Exhaustive cudnn benchmarking would make the first session slow;
            // a heuristic is enough for this fixed 9x9 / batch-1 shape.
            cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
            // The model is 75 MB; 1 GiB leaves room for activations on a 2 GiB
            // laptop GPU while preventing an unbounded arena.
            cuda.gpu_mem_limit = static_cast<std::size_t>(1) * 1024 * 1024 * 1024;
            OrtStatus* status =
                api->SessionOptionsAppendExecutionProvider_CUDA(impl_->options, &cuda);
            if (status) {
                if (why) *why = api->GetErrorMessage(status);
                api->ReleaseStatus(status);
                releaseOptions();
                return false;
            }
            impl_->cudaActive = true;
        }
        return true;
    };
    const auto createSession = [&](std::string* why) -> bool {
        OrtStatus* status = api->CreateSession(impl_->env, wide(modelPath).c_str(), impl_->options,
                                               &impl_->session);
        if (!status) return true;
        if (why) *why = api->GetErrorMessage(status);
        api->ReleaseStatus(status);
        return false;
    };

    const bool requestCuda = backend != OnnxBackend::Cpu;
    std::string firstError;
    if (!makeOptions(requestCuda, &firstError)) {
        if (backend == OnnxBackend::Cuda) {
            if (error) *error = "CUDA execution provider: " + firstError;
            impl_->release();
            return false;
        }
        impl_->cudaError = firstError;
        if (!makeOptions(false, &firstError)) {
            if (error) *error = firstError;
            impl_->release();
            return false;
        }
    }
    std::string sessionError;
    if (!createSession(&sessionError)) {
        if (impl_->cudaActive && backend == OnnxBackend::Auto) {
            // The provider was attached but the session could not be built
            // (usually driver/cuDNN mismatch or GPU memory).  Auto promises a
            // usable engine, so retry the same model on CPU.
            impl_->cudaError = sessionError;
            if (!makeOptions(false, &sessionError)) {
                if (error) *error = sessionError;
                impl_->release();
                return false;
            }
            if (!createSession(&sessionError)) {
                if (error) *error = sessionError;
                impl_->release();
                return false;
            }
        } else {
            if (error) *error = (impl_->cudaActive ? "CUDA session: " : "CreateSession: ") + sessionError;
            impl_->release();
            return false;
        }
    }
    impl_->provider = impl_->cudaActive ? "cuda" : "cpu";
    if (impl_->cudaActive) impl_->cudaError.clear();

    std::size_t inputCount = 0;
    std::size_t outputCount = 0;
    api->SessionGetInputCount(impl_->session, &inputCount);
    api->SessionGetOutputCount(impl_->session, &outputCount);
    if (inputCount != 2) {
        if (error) {
            *error = "model contract mismatch: expected 2 inputs, got " +
                     std::to_string(inputCount);
        }
        impl_->release();
        return false;
    }

    // Two contracts share this class.  Which one is in the file is decided by the
    // input names, which is the only thing the two graph layouts do not share.
    std::string firstInput;
    std::string secondInput;
    for (std::size_t i = 0; i < 2; ++i) {
        const std::string name = impl_->findName(true, i, error);
        if (name == "binary" || name == "binaryInputNCHW") firstInput = name;
        else if (name == "overall" || name == "globalInputNC") secondInput = name;
    }
    const bool katago = firstInput == "binaryInputNCHW" && secondInput == "globalInputNC";
    const bool numerith = firstInput == "binary" && secondInput == "overall";
    if (!katago && !numerith) {
        if (error) {
            *error = "model must have inputs binary/overall or binaryInputNCHW/globalInputNC, got " +
                     firstInput + "/" + secondInput;
        }
        impl_->release();
        return false;
    }
    impl_->katago = katago;
    impl_->binaryName = firstInput;
    impl_->overallName = secondInput;

    bool shapesOk = true;
    if (katago) {
        shapesOk = impl_->checkDims("binaryInputNCHW", true, 0,
                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                    {-1, kKatagoPlanes, 9, 9}, error) &&
                   impl_->checkDims("globalInputNC", true, 1,
                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                    {-1, kGlobalFeatures}, error);
        // Locate the three heads we read; the graph has fifteen outputs.
        for (std::size_t i = 0; shapesOk && i < outputCount; ++i) {
            const std::string name = impl_->findName(false, i, error);
            if (name == "policy") {
                impl_->katagoPolicyName = name;
                impl_->katagoPolicyIndex = i;
            } else if (name == "scoremean") {
                impl_->katagoScoreName = name;
                impl_->katagoScoreIndex = i;
            } else if (name == "value_winloss") {
                impl_->katagoValueName = name;
                impl_->katagoValueIndex = i;
            }
        }
        if (shapesOk && impl_->katagoPolicyName.empty()) {
            if (error) *error = "KataGo-contract model has no policy output";
            shapesOk = false;
        }
        if (shapesOk && impl_->katagoScoreName.empty()) {
            if (error) *error = "KataGo-contract model has no scoremean output";
            shapesOk = false;
        }
        if (shapesOk) {
            // The exporter leaves the action axis symbolic because it comes from a
            // reshape, so only rank and element type can be pinned here; the exact
            // width is verified from the element count at run time.
            shapesOk = impl_->checkDims("policy", false, impl_->katagoPolicyIndex,
                                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                        {-1, -1, -1}, error);
        }
        if (shapesOk) {
            shapesOk = impl_->checkDims("scoremean", false, impl_->katagoScoreIndex,
                                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1}, error);
        }
    } else {
        if (outputCount != 2) {
            if (error) {
                *error = "model contract mismatch: expected 2 outputs, got " +
                         std::to_string(outputCount);
            }
            impl_->release();
            return false;
        }
        std::string firstOutput;
        std::string secondOutput;
        for (std::size_t i = 0; i < 2; ++i) {
            const std::string name = impl_->findName(false, i, error);
            if (name == "policy") firstOutput = name;
            else if (name == "value_score10") secondOutput = name;
        }
        if (firstOutput.empty() || secondOutput.empty()) {
            if (error) *error = "model must have inputs binary/overall and outputs policy/value_score10";
            impl_->release();
            return false;
        }
        impl_->policyName = firstOutput;
        impl_->scoreName = secondOutput;
        for (std::size_t i = 0; i < 2 && shapesOk; ++i) {
            const std::string name = impl_->findName(true, i, error);
            if (name == "binary") {
                shapesOk = impl_->checkShape("binary", impl_->session, true, i,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, 81, error);
            } else if (name == "overall") {
                shapesOk = impl_->checkShape("overall", impl_->session, true, i,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 19, error);
            }
        }
        for (std::size_t i = 0; i < 2 && shapesOk; ++i) {
            const std::string name = impl_->findName(false, i, error);
            if (name == "policy") {
                shapesOk = impl_->checkShape("policy", impl_->session, false, i,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 729, error);
            } else if (name == "value_score10") {
                shapesOk = impl_->checkShape("value_score10", impl_->session, false, i,
                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 1, error);
            }
        }
    }
    if (!shapesOk) {
        impl_->release();
        return false;
    }
    if (!impl_->check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault,
                                               &impl_->memory),
                      "CreateCpuMemoryInfo", error)) {
        impl_->release();
        return false;
    }

    impl_->modelPath = modelPath;
    impl_->modelName = std::filesystem::path(modelPath).filename().string();
    return true;
}

bool OnnxNet::loaded() const { return impl_ && impl_->session != nullptr; }
const std::string& OnnxNet::modelPath() const { return impl_->modelPath; }
const std::string& OnnxNet::modelName() const { return impl_->modelName; }
int OnnxNet::threads() const { return impl_->threads; }
const std::string& OnnxNet::runtimePath() const { return impl_->runtimePath; }
const std::string& OnnxNet::provider() const { return impl_->provider; }
bool OnnxNet::cudaActive() const { return impl_->cudaActive; }
const std::string& OnnxNet::cudaError() const { return impl_->cudaError; }
bool OnnxNet::katagoContract() const { return impl_ && impl_->katago; }
void OnnxNet::setA(double aValue) { impl_->aValue = aValue; }
double OnnxNet::aValue() const { return impl_->aValue; }

bool OnnxNet::evaluateBatchRaw(const float* spatial, const float* global, int batch,
                                std::vector<float>* policy, std::vector<float>* score10,
                                std::vector<float>* winrate, std::string* error) {
    // KataGo-contract models take the same two tensors whether they came from a
    // `shuyi::Position` or from a self-play driver's own node structs, so the
    // graph call lives here and both callers share it.
    if (!loaded()) {
        if (error) *error = "the ONNX model is not loaded";
        return false;
    }
    if (batch <= 0 || !spatial || !global) {
        if (error) *error = "empty batch";
        return false;
    }
    if (!impl_->katago) {
        if (error) *error = "raw-plane evaluation needs a KataGo-contract model";
        return false;
    }
    const OrtApi* api = impl_->api;
    const std::size_t planes = static_cast<std::size_t>(kKatagoPlanes) * kBoardCells;

    std::lock_guard<std::mutex> lock(impl_->runMutex);
    const int64_t spatialShape[4] = {batch, kKatagoPlanes, 9, 9};
    const int64_t globalShape[2] = {batch, kGlobalFeatures};
    const char* inputNames[2] = {impl_->binaryName.c_str(), impl_->overallName.c_str()};
    const char* outputNames[3] = {impl_->katagoPolicyName.c_str(),
                                  impl_->katagoScoreName.c_str(),
                                  impl_->katagoValueName.c_str()};
    OrtValue* spatialValue = nullptr;
    OrtValue* globalValue = nullptr;
    OrtValue* outputs[3] = {nullptr, nullptr, nullptr};
    OrtValue* inputs[2] = {nullptr, nullptr};

    const auto cleanup = [&]() {
        if (spatialValue) api->ReleaseValue(spatialValue);
        if (globalValue) api->ReleaseValue(globalValue);
        for (OrtValue* value : outputs) {
            if (value) api->ReleaseValue(value);
        }
    };

    if (!impl_->check(api->CreateTensorWithDataAsOrtValue(
                          impl_->memory, const_cast<float*>(spatial),
                          static_cast<std::size_t>(batch) * planes * sizeof(float),
                          spatialShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &spatialValue),
                      "CreateTensor(binaryInputNCHW)", error) ||
        !impl_->check(api->CreateTensorWithDataAsOrtValue(
                          impl_->memory, const_cast<float*>(global),
                          static_cast<std::size_t>(batch) * kGlobalFeatures * sizeof(float),
                          globalShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &globalValue),
                      "CreateTensor(globalInputNC)", error)) {
        cleanup();
        return false;
    }
    inputs[0] = spatialValue;
    inputs[1] = globalValue;
    if (!impl_->check(api->Run(impl_->session, nullptr, inputNames, inputs, 2, outputNames, 3,
                               outputs),
                      "Run", error)) {
        cleanup();
        return false;
    }
    if (!outputs[0] || !outputs[1]) {
        if (error) *error = "the model did not return policy/scoremean";
        cleanup();
        return false;
    }

    std::size_t policyCount = 0;
    std::size_t scoreCount = 0;
    OrtTensorTypeAndShapeInfo* info = nullptr;
    if (!impl_->check(api->GetTensorTypeAndShape(outputs[0], &info),
                      "GetTensorTypeAndShape(policy)", error)) {
        cleanup();
        return false;
    }
    api->GetTensorShapeElementCount(info, &policyCount);
    api->ReleaseTensorTypeAndShapeInfo(info);
    if (!impl_->check(api->GetTensorTypeAndShape(outputs[1], &info),
                      "GetTensorTypeAndShape(scoremean)", error)) {
        cleanup();
        return false;
    }
    api->GetTensorShapeElementCount(info, &scoreCount);
    api->ReleaseTensorTypeAndShapeInfo(info);

    const std::size_t perSample = static_cast<std::size_t>(kPolicySize) + 1;
    if (scoreCount != static_cast<std::size_t>(batch) || policyCount % (static_cast<std::size_t>(batch) * perSample) != 0) {
        if (error) *error = "the model returned an unexpected output size";
        cleanup();
        return false;
    }
    const std::size_t heads = policyCount / (static_cast<std::size_t>(batch) * perSample);

    float* policyData = nullptr;
    float* scoreData = nullptr;
    if (!impl_->check(api->GetTensorMutableData(outputs[0], reinterpret_cast<void**>(&policyData)),
                      "GetTensorMutableData(policy)", error) ||
        !impl_->check(api->GetTensorMutableData(outputs[1], reinterpret_cast<void**>(&scoreData)),
                      "GetTensorMutableData(scoremean)", error)) {
        cleanup();
        return false;
    }
    if (policy) {
        policy->resize(static_cast<std::size_t>(batch) * kPolicySize);
        for (int b = 0; b < batch; ++b) {
            const float* src = policyData + (static_cast<std::size_t>(b) * heads) * perSample;
            std::copy(src, src + kPolicySize,
                      policy->begin() + static_cast<std::size_t>(b) * kPolicySize);
        }
    }
    // The score head predicts the raw margin in points; this route's search
    // works in tenths of a point, the same unit the external model used.
    if (score10) {
        score10->resize(static_cast<std::size_t>(batch));
        for (int b = 0; b < batch; ++b) {
            (*score10)[static_cast<std::size_t>(b)] = scoreData[b] / 10.0f;
        }
    }
    if (winrate) {
        // {win, loss, noresult}; a draw-equivalent counts as half a win, the same
        // convention the data writer uses for a 0.5 result.
        winrate->resize(static_cast<std::size_t>(batch));
        float* valueData = nullptr;
        std::size_t valueCount = 0;
        bool ok = outputs[2] != nullptr;
        if (ok) {
            OrtTensorTypeAndShapeInfo* valueInfo = nullptr;
            ok = impl_->check(api->GetTensorTypeAndShape(outputs[2], &valueInfo),
                              "GetTensorTypeAndShape(value)", error);
            if (ok) {
                api->GetTensorShapeElementCount(valueInfo, &valueCount);
                api->ReleaseTensorTypeAndShapeInfo(valueInfo);
                ok = impl_->check(
                    api->GetTensorMutableData(outputs[2], reinterpret_cast<void**>(&valueData)),
                    "GetTensorMutableData(value)", error);
            }
        }
        if (!ok || valueCount != static_cast<std::size_t>(batch) * 3) {
            if (ok && error) *error = "the model returned an unexpected value-head size";
            cleanup();
            return false;
        }
        for (int b = 0; b < batch; ++b) {
            const float* p = valueData + static_cast<std::size_t>(b) * 3;
            (*winrate)[static_cast<std::size_t>(b)] = p[0] + 0.5f * p[2];
        }
    }
    cleanup();
    return true;
}

bool OnnxNet::evaluateBatch(const shuyi::Position* positions, int batch, std::vector<float>* policy,
                            std::vector<float>* score10, std::string* error) {
    if (!loaded()) {
        if (error) *error = "the ONNX model is not loaded";
        return false;
    }
    if (batch <= 0 || !positions) {
        if (error) *error = "empty batch";
        return false;
    }
    if (impl_->katago) {
        const std::size_t planes = static_cast<std::size_t>(kKatagoPlanes) * kBoardCells;
        std::vector<float> spatial(static_cast<std::size_t>(batch) * planes);
        std::vector<float> global(static_cast<std::size_t>(batch) * kGlobalFeatures);
        for (int i = 0; i < batch; ++i) {
            encodeFeaturesKatago(positions[i], impl_->aValue,
                                 spatial.data() + static_cast<std::size_t>(i) * planes,
                                 global.data() + static_cast<std::size_t>(i) * kGlobalFeatures);
        }
        return evaluateBatchRaw(spatial.data(), global.data(), batch, policy, score10, nullptr, error);
    }

    const OrtApi* api = impl_->api;

    std::vector<std::int32_t> binary(static_cast<std::size_t>(batch) * kBoardCells);
    std::vector<float> overall(static_cast<std::size_t>(batch) * kGlobalFeatures);
    for (int i = 0; i < batch; ++i) {
        encodeFeatures(positions[i],
                       binary.data() + static_cast<std::size_t>(i) * kBoardCells,
                       overall.data() + static_cast<std::size_t>(i) * kGlobalFeatures);
    }

    std::lock_guard<std::mutex> lock(impl_->runMutex);
    const int64_t binaryShape[2] = {batch, kBoardCells};
    const int64_t overallShape[2] = {batch, kGlobalFeatures};
    OrtValue* binaryValue = nullptr;
    OrtValue* overallValue = nullptr;
    OrtValue* policyValue = nullptr;
    OrtValue* scoreValue = nullptr;
    const char* inputNames[2] = {impl_->binaryName.c_str(), impl_->overallName.c_str()};
    const char* outputNames[2] = {impl_->policyName.c_str(), impl_->scoreName.c_str()};
    OrtValue* inputs[2] = {nullptr, nullptr};
    OrtValue* outputs[2] = {nullptr, nullptr};

    const auto cleanup = [&]() {
        if (binaryValue) api->ReleaseValue(binaryValue);
        if (overallValue) api->ReleaseValue(overallValue);
        // `Run` may have filled outputs before failing; release them even when
        // the named aliases below were never assigned.
        for (OrtValue* value : outputs) {
            if (value) api->ReleaseValue(value);
        }
    };

    if (!impl_->check(api->CreateTensorWithDataAsOrtValue(
                          impl_->memory, binary.data(), binary.size() * sizeof(std::int32_t),
                          binaryShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &binaryValue),
                      "CreateTensor(binary)", error)) {
        cleanup();
        return false;
    }
    if (!impl_->check(api->CreateTensorWithDataAsOrtValue(
                          impl_->memory, overall.data(), overall.size() * sizeof(float),
                          overallShape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &overallValue),
                      "CreateTensor(overall)", error)) {
        cleanup();
        return false;
    }
    inputs[0] = binaryValue;
    inputs[1] = overallValue;
    if (!impl_->check(api->Run(impl_->session, nullptr, inputNames, inputs, 2, outputNames, 2,
                               outputs),
                      "Run", error)) {
        cleanup();
        return false;
    }
    policyValue = outputs[0];
    scoreValue = outputs[1];
    if (!policyValue || !scoreValue) {
        if (error) *error = "the model returned no output";
        cleanup();
        return false;
    }

    OrtTensorTypeAndShapeInfo* policyShapeInfo = nullptr;
    if (!impl_->check(api->GetTensorTypeAndShape(policyValue, &policyShapeInfo),
                      "GetTensorTypeAndShape(policy)", error)) {
        cleanup();
        return false;
    }
    std::size_t policyCount = 0;
    api->GetTensorShapeElementCount(policyShapeInfo, &policyCount);
    api->ReleaseTensorTypeAndShapeInfo(policyShapeInfo);
    OrtTensorTypeAndShapeInfo* scoreShapeInfo = nullptr;
    if (!impl_->check(api->GetTensorTypeAndShape(scoreValue, &scoreShapeInfo),
                      "GetTensorTypeAndShape(score)", error)) {
        cleanup();
        return false;
    }
    std::size_t scoreCount = 0;
    api->GetTensorShapeElementCount(scoreShapeInfo, &scoreCount);
    api->ReleaseTensorTypeAndShapeInfo(scoreShapeInfo);
    if (policyCount != static_cast<std::size_t>(batch) * kPolicySize ||
        scoreCount != static_cast<std::size_t>(batch)) {
        if (error) *error = "the model returned an unexpected output size";
        cleanup();
        return false;
    }

    float* policyData = nullptr;
    float* scoreData = nullptr;
    if (!impl_->check(api->GetTensorMutableData(policyValue, reinterpret_cast<void**>(&policyData)),
                      "GetTensorMutableData(policy)", error) ||
        !impl_->check(api->GetTensorMutableData(scoreValue, reinterpret_cast<void**>(&scoreData)),
                      "GetTensorMutableData(score)", error)) {
        cleanup();
        return false;
    }
    if (policy) policy->assign(policyData, policyData + static_cast<std::size_t>(batch) * kPolicySize);
    if (score10) score10->assign(scoreData, scoreData + batch);
    cleanup();
    return true;
}

bool OnnxNet::evaluate(const shuyi::Position& position, std::array<float, kPolicySize>* policy,
                       float* score10, std::string* error) {
    std::vector<float> flat;
    std::vector<float> scores;
    if (!evaluateBatch(&position, 1, &flat, &scores, error)) return false;
    if (policy) {
        std::copy(flat.begin(), flat.end(), policy->begin());
    }
    if (score10) *score10 = scores.empty() ? 0.0f : scores[0];
    return true;
}

bool OnnxNet::priors(const shuyi::Position& position, std::array<float, kPolicySize>* priors,
                     float* score10, std::string* error) {
    if (!priors) {
        if (error) *error = "no prior buffer";
        return false;
    }
    priors->fill(0.0f);
    std::array<float, kPolicySize> logits{};
    float score = 0.0f;
    if (!evaluate(position, &logits, &score, error)) return false;
    if (score10) *score10 = score;

    std::vector<std::pair<int, float>> legal;
    legal.reserve(64);
    for (const shuyi::Move& move : position.searchMoves()) {
        if (shuyi::isPass(move)) continue;
        const int index = static_cast<int>(move.cell) * 9 + (move.number - 1);
        if (index < 0 || index >= kPolicySize) continue;
        legal.emplace_back(index, logits[static_cast<std::size_t>(index)]);
    }
    if (legal.empty()) return true;  // forced pass: no policy entry

    float maxLogit = -std::numeric_limits<float>::infinity();
    bool usable = true;
    for (const auto& entry : legal) {
        if (!std::isfinite(entry.second)) {
            usable = false;
            break;
        }
        maxLogit = std::max(maxLogit, entry.second);
    }
    if (!usable) {
        const float uniform = 1.0f / static_cast<float>(legal.size());
        for (const auto& entry : legal) (*priors)[static_cast<std::size_t>(entry.first)] = uniform;
        return true;
    }
    double sum = 0.0;
    for (const auto& entry : legal) {
        const double weight = std::exp(static_cast<double>(entry.second - maxLogit));
        (*priors)[static_cast<std::size_t>(entry.first)] = static_cast<float>(weight);
        sum += weight;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        const float uniform = 1.0f / static_cast<float>(legal.size());
        for (const auto& entry : legal) (*priors)[static_cast<std::size_t>(entry.first)] = uniform;
        return true;
    }
    const float inverse = static_cast<float>(1.0 / sum);
    for (const auto& entry : legal) {
        (*priors)[static_cast<std::size_t>(entry.first)] *= inverse;
    }
    return true;
}

}  // namespace numerith
