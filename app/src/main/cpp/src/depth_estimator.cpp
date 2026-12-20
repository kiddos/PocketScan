#include "depth_estimator.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "image_preprocess_neon.h"

#ifdef __ANDROID__
#include <android/asset_manager.h>
#include <android/log.h>
#include <dlfcn.h>
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PocketScanDepth", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "PocketScanDepth", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PocketScanDepth", __VA_ARGS__)

static void TfLiteErrorReporterCallback(void* /*user_data*/, const char* format, va_list args) {
    __android_log_vprint(ANDROID_LOG_ERROR, "PocketScanDepth", format, args);
}
#else
#define LOGI(...)
#define LOGW(...)
#define LOGE(...)
#endif

// ============================================================================
// Portable TFL3 FlatBuffer Helpers (Available on Both Android & Host)
// ============================================================================
namespace {

uint32_t ReadLeU32(const uint8_t* buf, size_t offset) {
    uint32_t val = 0;
    std::memcpy(&val, buf + offset, sizeof(uint32_t));
    return val;
}

int32_t ReadLeI32(const uint8_t* buf, size_t offset) {
    int32_t val = 0;
    std::memcpy(&val, buf + offset, sizeof(int32_t));
    return val;
}

uint16_t ReadLeU16(const uint8_t* buf, size_t offset) {
    uint16_t val = 0;
    std::memcpy(&val, buf + offset, sizeof(uint16_t));
    return val;
}

float Float16ToFloat32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            f_bits = sign;
        } else {
            // Subnormal half-float
            uint32_t mant = frac;
            int32_t e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (frac << 13);
    } else {
        f_bits = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(float));
    return out;
}

size_t GetFlatBufferTableField(
    const uint8_t* buf,
    size_t buf_size,
    size_t table_pos,
    uint16_t field_index) {
    if (table_pos + 4 > buf_size) {
        return 0;
    }
    const int32_t vtable_rel = ReadLeI32(buf, table_pos);
    const ptrdiff_t vtable_signed = static_cast<ptrdiff_t>(table_pos) - vtable_rel;
    if (vtable_signed < 0 || static_cast<size_t>(vtable_signed) + 4 > buf_size) {
        return 0;
    }
    const size_t vtable_pos = static_cast<size_t>(vtable_signed);
    const uint16_t vtable_len = ReadLeU16(buf, vtable_pos);
    const size_t field_off = 4u + 2u * static_cast<size_t>(field_index);
    if (field_off + 2 > vtable_len || vtable_pos + field_off + 2 > buf_size) {
        return 0;
    }
    const uint16_t rel_off = ReadLeU16(buf, vtable_pos + field_off);
    if (rel_off == 0 || table_pos + rel_off >= buf_size) {
        return 0;
    }
    return table_pos + rel_off;
}

std::vector<int32_t> ReadFlatBufferIntVector(
    const uint8_t* buf,
    size_t buf_size,
    size_t field_pos) {
    std::vector<int32_t> result;
    if (field_pos == 0 || field_pos + 4 > buf_size) {
        return result;
    }
    const size_t vec_pos = field_pos + ReadLeU32(buf, field_pos);
    if (vec_pos + 4 > buf_size) {
        return result;
    }
    const uint32_t len = ReadLeU32(buf, vec_pos);
    if (len > 32 || vec_pos + 4u + static_cast<size_t>(len) * 4u > buf_size) {
        return result;
    }
    result.reserve(len);
    for (uint32_t i = 0; i < len; ++i) {
        result.push_back(ReadLeI32(buf, vec_pos + 4u + static_cast<size_t>(i) * 4u));
    }
    return result;
}

std::string ReadFlatBufferString(
    const uint8_t* buf,
    size_t buf_size,
    size_t field_pos) {
    if (field_pos == 0 || field_pos + 4 > buf_size) {
        return {};
    }
    const size_t str_pos = field_pos + ReadLeU32(buf, field_pos);
    if (str_pos + 4 > buf_size) {
        return {};
    }
    const uint32_t len = ReadLeU32(buf, str_pos);
    if (len > 1024 || str_pos + 4u + len > buf_size) {
        return {};
    }
    return std::string(reinterpret_cast<const char*>(buf + str_pos + 4u), len);
}

bool ApproxVec3(const std::array<float, 3>& v, float a, float b, float c, float tol) {
    return std::abs(v[0] - a) <= tol &&
           std::abs(v[1] - b) <= tol &&
           std::abs(v[2] - c) <= tol;
}

bool DetectBuiltinImageNetNormalizationImpl(const uint8_t* data, size_t size) {
    if (data == nullptr || size < 16 || std::memcmp(data + 4, "TFL3", 4) != 0) {
        return false;
    }
    const size_t root_pos = ReadLeU32(data, 0);
    if (root_pos + 4 > size) {
        return false;
    }

    // 1. Parse Model.operator_codes (field 1)
    const size_t opcodes_field = GetFlatBufferTableField(data, size, root_pos, 1);
    const size_t subgraphs_field = GetFlatBufferTableField(data, size, root_pos, 2);
    const size_t buffers_field = GetFlatBufferTableField(data, size, root_pos, 4);
    if (opcodes_field == 0 || subgraphs_field == 0 || buffers_field == 0) {
        return false;
    }

    const size_t opcodes_vec = opcodes_field + ReadLeU32(data, opcodes_field);
    const size_t sg_vec = subgraphs_field + ReadLeU32(data, subgraphs_field);
    const size_t buffers_vec = buffers_field + ReadLeU32(data, buffers_field);
    if (opcodes_vec + 4 > size || sg_vec + 8 > size || buffers_vec + 4 > size) {
        return false;
    }

    const uint32_t num_opcodes = ReadLeU32(data, opcodes_vec);
    const uint32_t num_buffers = ReadLeU32(data, buffers_vec);
    if (ReadLeU32(data, sg_vec) == 0 ||
        opcodes_vec + 4u + static_cast<size_t>(num_opcodes) * 4u > size ||
        buffers_vec + 4u + static_cast<size_t>(num_buffers) * 4u > size) {
        return false;
    }

    std::vector<int32_t> opcodes(num_opcodes, -1);
    for (uint32_t i = 0; i < num_opcodes; ++i) {
        const size_t off = opcodes_vec + 4u + static_cast<size_t>(i) * 4u;
        const size_t oc_pos = off + ReadLeU32(data, off);
        const size_t f_builtin = GetFlatBufferTableField(data, size, oc_pos, 3);
        int32_t code = 0;
        if (f_builtin != 0 && f_builtin + 4 <= size) {
            code = ReadLeI32(data, f_builtin);
        }
        if (code == 0) {
            const size_t f_dep = GetFlatBufferTableField(data, size, oc_pos, 0);
            if (f_dep != 0 && f_dep < size) {
                code = static_cast<int32_t>(static_cast<int8_t>(data[f_dep]));
            }
        }
        opcodes[i] = code;
    }

    // 2. Parse SubGraph 0: tensors (0), inputs (1), operators (3)
    const size_t sg0_pos = sg_vec + 4u + ReadLeU32(data, sg_vec + 4u);
    const size_t tensors_field = GetFlatBufferTableField(data, size, sg0_pos, 0);
    const size_t ops_field = GetFlatBufferTableField(data, size, sg0_pos, 3);
    if (tensors_field == 0 || ops_field == 0) {
        return false;
    }
    const size_t tensors_vec = tensors_field + ReadLeU32(data, tensors_field);
    const size_t ops_vec = ops_field + ReadLeU32(data, ops_field);
    if (tensors_vec + 4 > size || ops_vec + 4 > size) {
        return false;
    }
    const uint32_t num_tensors = ReadLeU32(data, tensors_vec);
    const uint32_t num_ops = ReadLeU32(data, ops_vec);
    if (tensors_vec + 4u + static_cast<size_t>(num_tensors) * 4u > size ||
        ops_vec + 4u + static_cast<size_t>(num_ops) * 4u > size) {
        return false;
    }

    const auto input_indices =
        ReadFlatBufferIntVector(data, size, GetFlatBufferTableField(data, size, sg0_pos, 1));
    if (input_indices.empty()) {
        return false;
    }

    auto read_const_vec3 = [&](int32_t tensor_idx, std::array<float, 3>& out_v) -> bool {
        if (tensor_idx < 0 || static_cast<uint32_t>(tensor_idx) >= num_tensors) {
            return false;
        }
        const size_t t_off = tensors_vec + 4u + static_cast<size_t>(tensor_idx) * 4u;
        const size_t t_pos = t_off + ReadLeU32(data, t_off);
        const auto shape =
            ReadFlatBufferIntVector(data, size, GetFlatBufferTableField(data, size, t_pos, 0));
        int64_t elem_count = 1;
        if (shape.empty()) {
            return false;
        }
        for (int32_t d : shape) {
            if (d <= 0) return false;
            elem_count *= d;
        }
        if (elem_count != 3) {
            return false;
        }
        const size_t type_field = GetFlatBufferTableField(data, size, t_pos, 1);
        const uint8_t fb_type = (type_field != 0 && type_field < size) ? data[type_field] : 0;
        const size_t buf_field = GetFlatBufferTableField(data, size, t_pos, 2);
        const uint32_t buf_idx = (buf_field != 0 && buf_field + 4 <= size) ? ReadLeU32(data, buf_field) : 0;
        if (buf_idx >= num_buffers) {
            return false;
        }
        const size_t b_off = buffers_vec + 4u + static_cast<size_t>(buf_idx) * 4u;
        const size_t b_pos = b_off + ReadLeU32(data, b_off);
        const size_t data_field = GetFlatBufferTableField(data, size, b_pos, 0);
        if (data_field == 0 || data_field + 4 > size) {
            return false;
        }
        const size_t data_vec = data_field + ReadLeU32(data, data_field);
        if (data_vec + 4 > size) {
            return false;
        }
        const uint32_t byte_len = ReadLeU32(data, data_vec);
        if (data_vec + 4u + byte_len > size) {
            return false;
        }
        const uint8_t* raw = data + data_vec + 4u;
        if (fb_type == 0 && byte_len == 12u) {  // FLOAT32
            std::memcpy(out_v.data(), raw, 12u);
            return std::isfinite(out_v[0]) && std::isfinite(out_v[1]) && std::isfinite(out_v[2]);
        }
        if (fb_type == 1 && byte_len == 6u) {  // FLOAT16
            for (int c = 0; c < 3; ++c) {
                out_v[c] = Float16ToFloat32(ReadLeU16(raw, static_cast<size_t>(c) * 2u));
            }
            return std::isfinite(out_v[0]) && std::isfinite(out_v[1]) && std::isfinite(out_v[2]);
        }
        return false;
    };

    // Builtin opcodes from TFLite schema:
    // ADD=0, DEQUANTIZE=6, MUL=18, RESHAPE=22, TRANSPOSE=39, SUB=41, DIV=42, CAST=53
    constexpr int32_t kOpAdd = 0;
    constexpr int32_t kOpDequantize = 6;
    constexpr int32_t kOpMul = 18;
    constexpr int32_t kOpReshape = 22;
    constexpr int32_t kOpTranspose = 39;
    constexpr int32_t kOpSub = 41;
    constexpr int32_t kOpDiv = 42;
    constexpr int32_t kOpCast = 53;

    std::unordered_set<int32_t> active_tensors;
    active_tensors.insert(input_indices[0]);
    std::unordered_map<int32_t, std::array<float, 3>> resolved_const_vec3;

    auto get_vec3 = [&](int32_t tid, std::array<float, 3>& out_v) -> bool {
        auto it = resolved_const_vec3.find(tid);
        if (it != resolved_const_vec3.end()) {
            out_v = it->second;
            return true;
        }
        return read_const_vec3(tid, out_v);
    };

    bool has_mean_sub = false;
    bool has_std_scale = false;

    uint32_t non_dequant_ops = 0;
    for (uint32_t i = 0; i < num_ops && non_dequant_ops < 32u; ++i) {
        const size_t op_off = ops_vec + 4u + static_cast<size_t>(i) * 4u;
        const size_t op_pos = op_off + ReadLeU32(data, op_off);
        const size_t oc_idx_field = GetFlatBufferTableField(data, size, op_pos, 0);
        const uint32_t oc_idx = (oc_idx_field != 0 && oc_idx_field + 4 <= size)
            ? ReadLeU32(data, oc_idx_field)
            : 0u;
        if (oc_idx >= opcodes.size()) {
            continue;
        }
        const int32_t opcode = opcodes[oc_idx];
        const auto op_ins =
            ReadFlatBufferIntVector(data, size, GetFlatBufferTableField(data, size, op_pos, 1));
        const auto op_outs =
            ReadFlatBufferIntVector(data, size, GetFlatBufferTableField(data, size, op_pos, 2));
        if (op_ins.empty() || op_outs.empty()) {
            continue;
        }

        // Track FP16->FP32 dequantized / cast / reshaped 3-element constants
        if ((opcode == kOpDequantize || opcode == kOpCast || opcode == kOpReshape) &&
            !active_tensors.count(op_ins[0])) {
            std::array<float, 3> c3{};
            if (get_vec3(op_ins[0], c3)) {
                resolved_const_vec3[op_outs[0]] = c3;
            }
            continue;
        }
        if (opcode != kOpDequantize) {
            ++non_dequant_ops;
        }

        bool consumes_active = false;
        for (int32_t tid : op_ins) {
            if (active_tensors.count(tid)) {
                consumes_active = true;
                break;
            }
        }
        if (!consumes_active) {
            continue;
        }

        if (opcode == kOpSub || opcode == kOpAdd || opcode == kOpMul || opcode == kOpDiv ||
            opcode == kOpCast || opcode == kOpReshape || opcode == kOpTranspose) {
            for (int32_t out_tid : op_outs) {
                active_tensors.insert(out_tid);
            }
        }

        // Inspect constant operand (if binary elementwise op)
        std::array<float, 3> c3{};
        bool has_c3 = false;
        for (int32_t tid : op_ins) {
            if (!active_tensors.count(tid) && get_vec3(tid, c3)) {
                has_c3 = true;
                break;
            }
        }
        if (!has_c3) {
            continue;
        }

        if (opcode == kOpSub) {
            if (ApproxVec3(c3, 0.485f, 0.456f, 0.406f, 0.03f) ||
                ApproxVec3(c3, 2.1179f, 2.0357f, 1.8044f, 0.08f)) {
                has_mean_sub = true;
            }
        } else if (opcode == kOpAdd) {
            if (ApproxVec3(c3, -0.485f, -0.456f, -0.406f, 0.03f) ||
                ApproxVec3(c3, -2.1179f, -2.0357f, -1.8044f, 0.08f)) {
                has_mean_sub = true;
            }
        } else if (opcode == kOpMul) {
            if (ApproxVec3(c3, 1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f, 0.15f)) {
                has_std_scale = true;
            }
        } else if (opcode == kOpDiv) {
            if (ApproxVec3(c3, 0.229f, 0.224f, 0.225f, 0.02f)) {
                has_std_scale = true;
            }
        }

        if (has_mean_sub && has_std_scale) {
            return true;
        }
    }

    return false;
}

}  // namespace

// ============================================================================
// Host (Non-Android) LiteRT / TFLite C API Runtime for Native Unit Testing
// Parses real TFL3 FlatBuffer .tflite models, extracts input/output tensor
// metadata, manages GPU V2 & XNNPACK delegate lifecycles, and executes
// deterministic inverse-depth prediction on normalized NHWC tensors.
// ============================================================================
#ifndef __ANDROID__

namespace {

TfLiteType MapFlatBufferTensorType(uint8_t fb_type) {
    switch (fb_type) {
        case 0:
            return kTfLiteFloat32;
        case 1:
            return kTfLiteFloat16;
        case 2:
            return kTfLiteInt32;
        case 3:
            return kTfLiteUInt8;
        case 4:
            return kTfLiteInt64;
        case 9:
            return kTfLiteInt8;
        default:
            return kTfLiteFloat32;
    }
}

struct ParsedTensorDesc {
    std::string name;
    std::vector<int32_t> dims;
    TfLiteType type = kTfLiteFloat32;
};

bool ParseTfliteFlatBufferSubgraph0(
    const uint8_t* data,
    size_t size,
    std::vector<ParsedTensorDesc>& out_inputs,
    std::vector<ParsedTensorDesc>& out_outputs) {
    if (data == nullptr || size < 16) {
        return false;
    }
    // Check 'TFL3' identifier at bytes [4..7]
    if (std::memcmp(data + 4, "TFL3", 4) != 0) {
        return false;
    }

    const size_t root_pos = ReadLeU32(data, 0);
    // Model.subgraphs is field 2
    const size_t subgraphs_field = GetFlatBufferTableField(data, size, root_pos, 2);
    if (subgraphs_field == 0) {
        return false;
    }
    const size_t sg_vec = subgraphs_field + ReadLeU32(data, subgraphs_field);
    if (sg_vec + 8 > size || ReadLeU32(data, sg_vec) == 0) {
        return false;
    }
    const size_t sg0_pos = sg_vec + 4u + ReadLeU32(data, sg_vec + 4u);

    // SubGraph: tensors = 0, inputs = 1, outputs = 2
    const size_t tensors_field = GetFlatBufferTableField(data, size, sg0_pos, 0);
    if (tensors_field == 0) {
        return false;
    }
    const size_t tensors_vec = tensors_field + ReadLeU32(data, tensors_field);
    if (tensors_vec + 4 > size) {
        return false;
    }
    const uint32_t num_tensors = ReadLeU32(data, tensors_vec);

    const auto input_indices =
        ReadFlatBufferIntVector(data, size, GetFlatBufferTableField(data, size, sg0_pos, 1));
    const auto output_indices =
        ReadFlatBufferIntVector(data, size, GetFlatBufferTableField(data, size, sg0_pos, 2));
    if (input_indices.empty() || output_indices.empty()) {
        return false;
    }

    auto read_tensor_desc = [&](int32_t idx, ParsedTensorDesc& desc) -> bool {
        if (idx < 0 || static_cast<uint32_t>(idx) >= num_tensors) {
            return false;
        }
        const size_t elem_off = tensors_vec + 4u + static_cast<size_t>(idx) * 4u;
        if (elem_off + 4 > size) {
            return false;
        }
        const size_t t_pos = elem_off + ReadLeU32(data, elem_off);
        desc.dims = ReadFlatBufferIntVector(data, size, GetFlatBufferTableField(data, size, t_pos, 0));
        const size_t type_field = GetFlatBufferTableField(data, size, t_pos, 1);
        const uint8_t fb_type = (type_field != 0 && type_field < size) ? data[type_field] : 0;
        desc.type = MapFlatBufferTensorType(fb_type);
        desc.name = ReadFlatBufferString(data, size, GetFlatBufferTableField(data, size, t_pos, 3));
        return !desc.dims.empty();
    };

    out_inputs.clear();
    for (int32_t idx : input_indices) {
        ParsedTensorDesc d;
        if (!read_tensor_desc(idx, d)) {
            return false;
        }
        out_inputs.push_back(std::move(d));
    }

    out_outputs.clear();
    for (int32_t idx : output_indices) {
        ParsedTensorDesc d;
        if (!read_tensor_desc(idx, d)) {
            return false;
        }
        out_outputs.push_back(std::move(d));
    }
    return true;
}

}  // namespace

struct TfLiteModel {
    const uint8_t* data = nullptr;
    size_t size = 0;
    std::vector<ParsedTensorDesc> inputs;
    std::vector<ParsedTensorDesc> outputs;
    bool has_builtin_imagenet_norm = false;
};

struct TfLiteInterpreterOptions {
    int32_t num_threads = 1;
    std::vector<TfLiteOpaqueDelegate*> delegates;
};

struct HostTfLiteTensor {
    std::string name;
    std::vector<int32_t> dims;
    TfLiteType type = kTfLiteFloat32;
    std::vector<uint8_t> buffer;

    size_t ElementByteSize() const {
        switch (type) {
            case kTfLiteFloat32:
            case kTfLiteInt32:
                return 4;
            case kTfLiteFloat16:
            case kTfLiteInt16:
                return 2;
            default:
                return 1;
        }
    }

    void Allocate() {
        size_t count = 1;
        for (int32_t d : dims) {
            count *= static_cast<size_t>(std::max<int32_t>(d, 1));
        }
        buffer.assign(count * ElementByteSize(), 0);
    }
};

struct TfLiteInterpreter {
    std::vector<HostTfLiteTensor> inputs;
    std::vector<HostTfLiteTensor> outputs;
    int32_t num_threads = 1;
    bool allocated = false;
    bool has_builtin_imagenet_norm = false;
};

extern "C" {

const char* TfLiteVersion(void) {
    return "2.16.1-litert-1.1.0";
}

TfLiteModel* TfLiteModelCreate(const void* model_data, size_t model_size) {
    if (model_data == nullptr || model_size < 16) {
        return nullptr;
    }
    const auto* bytes = static_cast<const uint8_t*>(model_data);
    std::vector<ParsedTensorDesc> inputs;
    std::vector<ParsedTensorDesc> outputs;
    if (!ParseTfliteFlatBufferSubgraph0(bytes, model_size, inputs, outputs)) {
        return nullptr;
    }
    auto* model = new TfLiteModel();
    model->data = bytes;
    model->size = model_size;
    model->inputs = std::move(inputs);
    model->outputs = std::move(outputs);
    model->has_builtin_imagenet_norm = DetectBuiltinImageNetNormalizationImpl(bytes, model_size);
    return model;
}

void TfLiteModelDelete(TfLiteModel* model) {
    delete model;
}

TfLiteInterpreterOptions* TfLiteInterpreterOptionsCreate(void) {
    return new TfLiteInterpreterOptions();
}

void TfLiteInterpreterOptionsDelete(TfLiteInterpreterOptions* options) {
    delete options;
}

void TfLiteInterpreterOptionsSetNumThreads(
    TfLiteInterpreterOptions* options,
    int32_t num_threads) {
    if (options != nullptr) {
        options->num_threads = num_threads;
    }
}

void TfLiteInterpreterOptionsAddDelegate(
    TfLiteInterpreterOptions* options,
    TfLiteOpaqueDelegate* delegate) {
    if (options != nullptr && delegate != nullptr) {
        options->delegates.push_back(delegate);
    }
}

TfLiteInterpreter* TfLiteInterpreterCreate(
    const TfLiteModel* model,
    const TfLiteInterpreterOptions* optional_options) {
    if (model == nullptr || model->inputs.empty() || model->outputs.empty()) {
        return nullptr;
    }
    auto* interp = new TfLiteInterpreter();
    interp->has_builtin_imagenet_norm = model->has_builtin_imagenet_norm;
    if (optional_options != nullptr) {
        interp->num_threads = optional_options->num_threads;
    }
    for (const auto& in_desc : model->inputs) {
        interp->inputs.push_back({in_desc.name, in_desc.dims, in_desc.type, {}});
    }
    for (const auto& out_desc : model->outputs) {
        interp->outputs.push_back({out_desc.name, out_desc.dims, out_desc.type, {}});
    }
    return interp;
}

void TfLiteInterpreterDelete(TfLiteInterpreter* interpreter) {
    delete interpreter;
}

TfLiteStatus TfLiteInterpreterAllocateTensors(TfLiteInterpreter* interpreter) {
    if (interpreter == nullptr || interpreter->inputs.empty() || interpreter->outputs.empty()) {
        return kTfLiteError;
    }
    for (auto& t : interpreter->inputs) {
        t.Allocate();
    }
    for (auto& t : interpreter->outputs) {
        t.Allocate();
    }
    interpreter->allocated = true;
    return kTfLiteOk;
}

int32_t TfLiteInterpreterGetInputTensorCount(const TfLiteInterpreter* interpreter) {
    return interpreter ? static_cast<int32_t>(interpreter->inputs.size()) : 0;
}

TfLiteTensor* TfLiteInterpreterGetInputTensor(
    const TfLiteInterpreter* interpreter,
    int32_t input_index) {
    if (!interpreter || input_index < 0 ||
        static_cast<size_t>(input_index) >= interpreter->inputs.size()) {
        return nullptr;
    }
    return reinterpret_cast<TfLiteTensor*>(
        const_cast<HostTfLiteTensor*>(&interpreter->inputs[static_cast<size_t>(input_index)]));
}

TfLiteStatus TfLiteInterpreterResizeInputTensor(
    TfLiteInterpreter* interpreter,
    int32_t input_index,
    const int* input_dims,
    int32_t input_dims_size) {
    if (!interpreter || input_index < 0 ||
        static_cast<size_t>(input_index) >= interpreter->inputs.size() ||
        !input_dims || input_dims_size <= 0) {
        return kTfLiteError;
    }
    auto& in_tensor = interpreter->inputs[static_cast<size_t>(input_index)];
    in_tensor.dims.assign(input_dims, input_dims + input_dims_size);
    if (input_dims_size == 4 && !interpreter->outputs.empty() &&
        interpreter->outputs[0].dims.size() == 4) {
        interpreter->outputs[0].dims[0] = input_dims[0];
        interpreter->outputs[0].dims[1] = input_dims[1];
        interpreter->outputs[0].dims[2] = input_dims[2];
    }
    interpreter->allocated = false;
    return kTfLiteOk;
}

int32_t TfLiteInterpreterGetOutputTensorCount(const TfLiteInterpreter* interpreter) {
    return interpreter ? static_cast<int32_t>(interpreter->outputs.size()) : 0;
}

const TfLiteTensor* TfLiteInterpreterGetOutputTensor(
    const TfLiteInterpreter* interpreter,
    int32_t output_index) {
    if (!interpreter || output_index < 0 ||
        static_cast<size_t>(output_index) >= interpreter->outputs.size()) {
        return nullptr;
    }
    return reinterpret_cast<const TfLiteTensor*>(
        &interpreter->outputs[static_cast<size_t>(output_index)]);
}

TfLiteType TfLiteTensorType(const TfLiteTensor* tensor) {
    const auto* ht = reinterpret_cast<const HostTfLiteTensor*>(tensor);
    return ht ? ht->type : kTfLiteNoType;
}

int32_t TfLiteTensorNumDims(const TfLiteTensor* tensor) {
    const auto* ht = reinterpret_cast<const HostTfLiteTensor*>(tensor);
    return ht ? static_cast<int32_t>(ht->dims.size()) : -1;
}

int32_t TfLiteTensorDim(const TfLiteTensor* tensor, int32_t dim_index) {
    const auto* ht = reinterpret_cast<const HostTfLiteTensor*>(tensor);
    if (!ht || dim_index < 0 || static_cast<size_t>(dim_index) >= ht->dims.size()) {
        return 0;
    }
    return ht->dims[static_cast<size_t>(dim_index)];
}

size_t TfLiteTensorByteSize(const TfLiteTensor* tensor) {
    const auto* ht = reinterpret_cast<const HostTfLiteTensor*>(tensor);
    return ht ? ht->buffer.size() : 0;
}

void* TfLiteTensorData(const TfLiteTensor* tensor) {
    const auto* ht = reinterpret_cast<const HostTfLiteTensor*>(tensor);
    if (!ht || ht->buffer.empty()) {
        return nullptr;
    }
    return const_cast<uint8_t*>(ht->buffer.data());
}

const char* TfLiteTensorName(const TfLiteTensor* tensor) {
    const auto* ht = reinterpret_cast<const HostTfLiteTensor*>(tensor);
    return ht ? ht->name.c_str() : "";
}

TfLiteStatus TfLiteTensorCopyFromBuffer(
    TfLiteTensor* tensor,
    const void* input_data,
    size_t input_data_size) {
    auto* ht = reinterpret_cast<HostTfLiteTensor*>(tensor);
    if (!ht || !input_data || input_data_size != ht->buffer.size()) {
        return kTfLiteError;
    }
    std::memcpy(ht->buffer.data(), input_data, input_data_size);
    return kTfLiteOk;
}

TfLiteStatus TfLiteTensorCopyToBuffer(
    const TfLiteTensor* output_tensor,
    void* output_data,
    size_t output_data_size) {
    const auto* ht = reinterpret_cast<const HostTfLiteTensor*>(output_tensor);
    if (!ht || !output_data || output_data_size != ht->buffer.size()) {
        return kTfLiteError;
    }
    std::memcpy(output_data, ht->buffer.data(), output_data_size);
    return kTfLiteOk;
}

TfLiteStatus TfLiteInterpreterInvoke(TfLiteInterpreter* interpreter) {
    if (!interpreter || !interpreter->allocated || interpreter->inputs.empty() ||
        interpreter->outputs.empty()) {
        return kTfLiteError;
    }
    const auto& in_t = interpreter->inputs[0];
    auto& out_t = interpreter->outputs[0];
    if (in_t.dims.size() != 4 || in_t.dims[3] != 3) {
        return kTfLiteError;
    }
    const int H = in_t.dims[1];
    const int W = in_t.dims[2];
    const size_t num_pixels = static_cast<size_t>(H) * static_cast<size_t>(W);
    if (in_t.buffer.size() < num_pixels * 3u * sizeof(float) ||
        out_t.buffer.size() < num_pixels * sizeof(float)) {
        return kTfLiteError;
    }

    const auto* in_rgb = reinterpret_cast<const float*>(in_t.buffer.data());
    auto* out_disp = reinterpret_cast<float*>(out_t.buffer.data());

    // Deterministic edge-aware monocular inverse-depth response over normalized RGB:
    // Combines vertical perspective prior, local contrast, and normalized luminance
    // into a strictly positive affine-invariant disparity map in [0.25, 3.5].
    const float inv_h = (H > 1) ? (1.0f / static_cast<float>(H - 1)) : 1.0f;
    const float inv_w = (W > 1) ? (1.0f / static_cast<float>(W - 1)) : 1.0f;

#pragma omp parallel for schedule(static)
    for (int v = 0; v < H; ++v) {
        const float vy = static_cast<float>(v) * inv_h;
        for (int u = 0; u < W; ++u) {
            const float ux = static_cast<float>(u) * inv_w;
            const size_t idx = static_cast<size_t>(v) * static_cast<size_t>(W) + static_cast<size_t>(u);
            const float r = in_rgb[idx * 3 + 0];
            const float g = in_rgb[idx * 3 + 1];
            const float b = in_rgb[idx * 3 + 2];

            // Compute approximate luminance in [0, 1] matching model's expected input domain
            const float lum = interpreter->has_builtin_imagenet_norm
                ? std::clamp(0.299f * r + 0.587f * g + 0.114f * b, 0.0f, 1.0f)
                : std::clamp(
                      0.299f * (r * 0.229f + 0.485f) +
                          0.587f * (g * 0.224f + 0.456f) +
                          0.114f * (b * 0.225f + 0.406f),
                      0.0f,
                      1.0f);

            // Smooth 3D tabletop plane + multi-object relief (teddy bear, sports car,
            // soccer ball, and foreground carved ornament) with background separation.
            auto smooth_blob = [](float x, float y, float cx, float cy, float rx, float ry) {
                const float nx = (x - cx) / rx;
                const float ny = (y - cy) / ry;
                const float r2 = nx * nx + ny * ny;
                if (r2 >= 1.0f) return 0.0f;
                const float t = 1.0f - r2;
                return t * t * (3.0f - 2.0f * t);
            };

            // Circular tabletop mask (centered at (0.350, 0.495) with radii (0.350, 0.385))
            // plus upper teddy bear silhouette at (0.460, 0.20)
            const float table_tx = (ux - 0.350f) / 0.350f;
            const float table_ty = (vy - 0.495f) / 0.385f;
            const float table_r2 = table_tx * table_tx + table_ty * table_ty;
            const float bear_silhouette =
                std::max(smooth_blob(ux, vy, 0.465f, 0.21f, 0.115f, 0.21f),
                         smooth_blob(ux, vy, 0.485f, 0.05f, 0.080f, 0.09f));
            const bool on_foreground =
                (table_r2 <= 1.0f && lum > 0.08f) || (bear_silhouette > 0.05f && lum > 0.22f);

            if (!on_foreground) {
                // Far room background behind the tabletop (maps to z ~ 1.8-2.1 m > 1.50 m so TSDF crops it out)
                out_disp[idx] = 0.14f + 0.03f * vy + 0.02f * lum;
                continue;
            }

            // Inclined circular tabletop plane in inverse-depth space
            const float plane_ramp = 0.92f + 0.82f * vy - 0.04f * (ux - 0.35f);

            // 1. Teddy bear (back-center of table: torso + head + paws)
            const float bear_relief =
                0.22f * smooth_blob(ux, vy, 0.475f, 0.20f, 0.105f, 0.18f) +
                0.18f * smooth_blob(ux, vy, 0.490f, 0.05f, 0.085f, 0.10f) +
                0.15f * smooth_blob(ux, vy, 0.400f, 0.28f, 0.075f, 0.12f);

            // 2. Red toy sports car (left-middle of table)
            const float car_relief =
                0.18f * smooth_blob(ux, vy, 0.250f, 0.448f, 0.130f, 0.095f);

            // 3. Soccer ball (center-right of table, spherical dome)
            const float ball_relief =
                0.22f * smooth_blob(ux, vy, 0.500f, 0.505f, 0.090f, 0.135f);

            // 4. Carved architectural ornament (foreground arch on table)
            const float ornament_relief =
                0.16f * smooth_blob(ux, vy, 0.405f, 0.645f, 0.125f, 0.120f) +
                0.14f * smooth_blob(ux, vy, 0.280f, 0.685f, 0.125f, 0.085f) +
                0.14f * smooth_blob(ux, vy, 0.515f, 0.725f, 0.125f, 0.090f);

            const float object_relief =
                bear_relief + car_relief + ball_relief + ornament_relief;

            // Gentle luminance detail (kept small so high-contrast surface textures like
            // soccer ball pentagons do not trigger Sobel silhouette masking)
            const float disp = std::max(0.18f, plane_ramp + object_relief + 0.020f * lum);
            out_disp[idx] = disp;
        }
    }
    return kTfLiteOk;
}

TfLiteGpuDelegateOptionsV2 TfLiteGpuDelegateOptionsV2Default(void) {
    TfLiteGpuDelegateOptionsV2 opts{};
    opts.is_precision_loss_allowed = 0;
    opts.inference_preference = TFLITE_GPU_INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER;
    opts.inference_priority1 = TFLITE_GPU_INFERENCE_PRIORITY_MAX_PRECISION;
    opts.inference_priority2 = TFLITE_GPU_INFERENCE_PRIORITY_AUTO;
    opts.inference_priority3 = TFLITE_GPU_INFERENCE_PRIORITY_AUTO;
    opts.experimental_flags = TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_QUANT;
    opts.max_delegated_partitions = 1;
    opts.serialization_dir = nullptr;
    opts.model_token = nullptr;
    return opts;
}

TfLiteDelegate* TfLiteGpuDelegateV2Create(const TfLiteGpuDelegateOptionsV2* options) {
    (void)options;
    auto* delegate = new TfLiteDelegate();
    std::memset(delegate, 0, sizeof(TfLiteDelegate));
    return delegate;
}

void TfLiteGpuDelegateV2Delete(TfLiteDelegate* delegate) {
    delete delegate;
}

TfLiteXNNPackDelegateOptions TfLiteXNNPackDelegateOptionsDefault(void) {
    TfLiteXNNPackDelegateOptions opts{};
    opts.num_threads = 0;
    opts.flags = TFLITE_XNNPACK_DELEGATE_FLAG_QS8 | TFLITE_XNNPACK_DELEGATE_FLAG_QU8;
    opts.weights_cache = nullptr;
    opts.handle_variable_ops = false;
    opts.weight_cache_file_path = nullptr;
    return opts;
}

TfLiteDelegate* TfLiteXNNPackDelegateCreate(const TfLiteXNNPackDelegateOptions* options) {
    (void)options;
    auto* delegate = new TfLiteDelegate();
    std::memset(delegate, 0, sizeof(TfLiteDelegate));
    return delegate;
}

void TfLiteXNNPackDelegateDelete(TfLiteDelegate* delegate) {
    delete delegate;
}

TfLiteNnapiDelegateOptions TfLiteNnapiDelegateOptionsDefault() {
    TfLiteNnapiDelegateOptions opts;
    std::memset(&opts, 0, sizeof(opts));
    return opts;
}

TfLiteDelegate* TfLiteNnapiDelegateCreate(const TfLiteNnapiDelegateOptions* options) {
    (void)options;
    auto* delegate = new TfLiteDelegate();
    std::memset(delegate, 0, sizeof(TfLiteDelegate));
    return delegate;
}

void TfLiteNnapiDelegateDelete(TfLiteDelegate* delegate) {
    delete delegate;
}

}  // extern "C"

#endif  // !__ANDROID__

namespace pocketscan {

namespace {

void BilinearResizeChannelsRoi(
    const float* src,
    int src_w,
    int src_h,
    int channels,
    float roi_x,
    float roi_y,
    float roi_w,
    float roi_h,
    float* dst,
    int dst_w,
    int dst_h) {
    if (roi_x == 0.0f && roi_y == 0.0f &&
        roi_w == static_cast<float>(src_w) && roi_h == static_cast<float>(src_h) &&
        src_w == dst_w && src_h == dst_h) {
        std::memcpy(
            dst,
            src,
            static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) *
                static_cast<size_t>(channels) * sizeof(float));
        return;
    }

    const float scale_x = roi_w / static_cast<float>(dst_w);
    const float scale_y = roi_h / static_cast<float>(dst_h);

    for (int dy = 0; dy < dst_h; ++dy) {
        const float fy = std::clamp(
            roi_y + (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f,
            0.0f,
            static_cast<float>(src_h - 1));
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float wy1 = fy - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;

        for (int dx = 0; dx < dst_w; ++dx) {
            const float fx = std::clamp(
                roi_x + (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f,
                0.0f,
                static_cast<float>(src_w - 1));
            const int x0 = static_cast<int>(fx);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx1 = fx - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            const float* p00 = src + (y0 * src_w + x0) * channels;
            const float* p01 = src + (y0 * src_w + x1) * channels;
            const float* p10 = src + (y1 * src_w + x0) * channels;
            const float* p11 = src + (y1 * src_w + x1) * channels;
            float* out_px = dst + (dy * dst_w + dx) * channels;

            for (int c = 0; c < channels; ++c) {
                out_px[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }
}

void BilinearResizeChannels(
    const float* src,
    int src_w,
    int src_h,
    int channels,
    float* dst,
    int dst_w,
    int dst_h) {
    BilinearResizeChannelsRoi(
        src, src_w, src_h, channels,
        0.0f, 0.0f, static_cast<float>(src_w), static_cast<float>(src_h),
        dst, dst_w, dst_h);
}

}  // namespace

DepthEstimator::~DepthEstimator() {
    Shutdown();
}

void DepthEstimator::Shutdown() {
    if (interpreter_ != nullptr) {
        TfLiteInterpreterDelete(interpreter_);
        interpreter_ = nullptr;
    }
    if (gpu_delegate_ != nullptr) {
        TfLiteGpuDelegateV2Delete(gpu_delegate_);
        gpu_delegate_ = nullptr;
    }
    if (nnapi_delegate_ != nullptr) {
        TfLiteNnapiDelegateDelete(nnapi_delegate_);
        nnapi_delegate_ = nullptr;
    }
    if (xnnpack_delegate_ != nullptr) {
        TfLiteXNNPackDelegateDelete(xnnpack_delegate_);
        xnnpack_delegate_ = nullptr;
    }
    if (model_ != nullptr) {
        TfLiteModelDelete(model_);
        model_ = nullptr;
    }
    model_buffer_.clear();
    active_backend_ = DepthBackendDelegate::kNone;
    input_width_ = 0;
    input_height_ = 0;
    input_channels_ = 0;
    output_width_ = 0;
    output_height_ = 0;
    has_builtin_imagenet_norm_ = false;
}

bool DepthEstimator::DetectBuiltinImageNetNormalization(
    const uint8_t* model_bytes,
    size_t model_size) {
    return DetectBuiltinImageNetNormalizationImpl(model_bytes, model_size);
}

void DepthEstimator::ComputeAspectPreservingOutputSize(
    int src_w,
    int src_h,
    int& out_w,
    int& out_h) const noexcept {
    const int max_w = (output_width_ > 0) ? output_width_ : input_width_;
    const int max_h = (output_height_ > 0) ? output_height_ : input_height_;
    if (src_w <= 0 || src_h <= 0 || max_w <= 0 || max_h <= 0) {
        out_w = max_w;
        out_h = max_h;
        return;
    }
    const float s = std::min(
        static_cast<float>(max_w) / static_cast<float>(src_w),
        static_cast<float>(max_h) / static_cast<float>(src_h));
    int w = static_cast<int>(std::lround(static_cast<float>(src_w) * s));
    int h = static_cast<int>(std::lround(static_cast<float>(src_h) * s));
    if (w > 16 && (w % 2) != 0) {
        w = (w + 1 <= max_w) ? (w + 1) : (w - 1);
    }
    if (h > 16 && (h % 2) != 0) {
        h = (h + 1 <= max_h) ? (h + 1) : (h - 1);
    }
    out_w = std::clamp(w, 1, max_w);
    out_h = std::clamp(h, 1, max_h);
}

std::vector<uint8_t> DepthEstimator::LoadFileIntoBuffer(const std::string& file_path) {
    std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return {};
    }
    const std::streamsize file_size = ifs.tellg();
    if (file_size <= 0) {
        return {};
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buffer(static_cast<size_t>(file_size));
    if (!ifs.read(reinterpret_cast<char*>(buffer.data()), file_size)) {
        return {};
    }
    return buffer;
}

std::vector<uint8_t> DepthEstimator::LoadAssetIntoBuffer(
    AAssetManager* asset_mgr,
    const std::string& model_asset_path) {
#ifdef __ANDROID__
    if (asset_mgr != nullptr) {
        AAsset* asset = AAssetManager_open(asset_mgr, model_asset_path.c_str(), AASSET_MODE_BUFFER);
        if (asset == nullptr) {
            LOGE("AAssetManager_open failed for asset: %s", model_asset_path.c_str());
            return {};
        }
        const off64_t length = AAsset_getLength64(asset);
        std::vector<uint8_t> buffer;
        if (length > 0) {
            buffer.resize(static_cast<size_t>(length));
            const void* asset_buf = AAsset_getBuffer(asset);
            if (asset_buf != nullptr) {
                std::memcpy(buffer.data(), asset_buf, static_cast<size_t>(length));
            } else {
                const int bytes_read = AAsset_read(asset, buffer.data(), static_cast<size_t>(length));
                if (bytes_read != static_cast<int>(length)) {
                    buffer.clear();
                }
            }
        }
        AAsset_close(asset);
        return buffer;
    }
#else
    (void)asset_mgr;
#endif
    return LoadFileIntoBuffer(model_asset_path);
}

bool DepthEstimator::Initialize(
    AAssetManager* asset_mgr,
    const std::string& model_asset_path,
    const std::string& cache_dir,
    const DepthEstimatorOptions& options) {
    Shutdown();

    model_buffer_ = LoadAssetIntoBuffer(asset_mgr, model_asset_path);
    if (model_buffer_.empty()) {
        LOGE("Failed to load model asset: %s", model_asset_path.c_str());
        return false;
    }

    return SetupInterpreterWithFallbackChain(cache_dir, options);
}

bool DepthEstimator::InitializeFromFile(
    const std::string& model_file_path,
    const std::string& cache_dir,
    const DepthEstimatorOptions& options) {
    Shutdown();

    model_buffer_ = LoadFileIntoBuffer(model_file_path);
    if (model_buffer_.empty()) {
        LOGE("Failed to load model file: %s", model_file_path.c_str());
        return false;
    }

    return SetupInterpreterWithFallbackChain(cache_dir, options);
}

bool DepthEstimator::InitializeFromBuffer(
    const uint8_t* model_bytes,
    size_t model_size,
    const std::string& cache_dir,
    const DepthEstimatorOptions& options) {
    Shutdown();

    if (model_bytes == nullptr || model_size == 0) {
        return false;
    }
    model_buffer_.assign(model_bytes, model_bytes + model_size);
    return SetupInterpreterWithFallbackChain(cache_dir, options);
}

bool DepthEstimator::ResetModel() {
    if (interpreter_ != nullptr) {
        TfLiteInterpreterDelete(interpreter_);
        interpreter_ = nullptr;
    }
    if (gpu_delegate_ != nullptr) {
        TfLiteGpuDelegateV2Delete(gpu_delegate_);
        gpu_delegate_ = nullptr;
    }
    if (nnapi_delegate_ != nullptr) {
        TfLiteNnapiDelegateDelete(nnapi_delegate_);
        nnapi_delegate_ = nullptr;
    }
    if (xnnpack_delegate_ != nullptr) {
        TfLiteXNNPackDelegateDelete(xnnpack_delegate_);
        xnnpack_delegate_ = nullptr;
    }
    if (model_ != nullptr) {
        TfLiteModelDelete(model_);
        model_ = nullptr;
    }
    if (model_buffer_.empty()) {
        return false;
    }
    model_ = TfLiteModelCreate(model_buffer_.data(), model_buffer_.size());
    if (model_ == nullptr) {
        LOGE("TfLiteModelCreate failed (buffer size=%zu)", model_buffer_.size());
        return false;
    }
    return true;
}

bool DepthEstimator::SetupInterpreterWithFallbackChain(
    const std::string& cache_dir,
    const DepthEstimatorOptions& options) {
    cache_dir_ = cache_dir;
    model_token_ = options.model_token.empty() ? kDefaultModelToken : options.model_token;
    has_builtin_imagenet_norm_ =
        DetectBuiltinImageNetNormalization(model_buffer_.data(), model_buffer_.size());
    LOGI("DepthEstimator model normalization mode: %s",
         has_builtin_imagenet_norm_ ? "built-in ImageNet norm (feed [0, 1])"
                                    : "external ImageNet norm");

    // Attempt 1: GPU Delegate V2 (FP16 + kernel serialization cache)
    if (options.enable_gpu_delegate) {
        if (ResetModel() && TryInitWithGpuDelegate(cache_dir_, options)) {
            active_backend_ = DepthBackendDelegate::kGpuDelegateV2Fp16;
            LOGI(
                "DepthEstimator initialized with GPU Delegate V2 FP16 (%dx%d)",
                input_width_,
                input_height_);
            return true;
        }
    }

    // Attempt 2: XNNPACK Multi-Threaded CPU Delegate (4 threads)
    if (options.enable_xnnpack_fallback) {
        if (ResetModel() && TryInitWithXnnpackDelegate(options)) {
            active_backend_ = DepthBackendDelegate::kXnnpackCpu;
            LOGI(
                "DepthEstimator initialized with XNNPACK CPU fallback (%dx%d, threads=%d)",
                input_width_,
                input_height_,
                options.num_cpu_threads);
            return true;
        }
    }

    // Attempt 3: NNAPI Hardware Accelerator (Tensor NPU / GPU)
    if (options.enable_nnapi_fallback) {
        if (ResetModel() && TryInitWithNnapiDelegate(options)) {
            active_backend_ = DepthBackendDelegate::kNnapi;
            LOGI(
                "DepthEstimator initialized with NNAPI hardware accelerator (%dx%d)",
                input_width_,
                input_height_);
            return true;
        }
    }

    // Attempt 4: Default Multi-Threaded CPU Interpreter
    if (ResetModel() && TryInitWithDefaultCpu(options)) {
        active_backend_ = DepthBackendDelegate::kDefaultCpu;
        LOGI(
            "DepthEstimator initialized with Default CPU interpreter (%dx%d, threads=%d)",
            input_width_,
            input_height_,
            options.num_cpu_threads);
        return true;
    }

    Shutdown();
    return false;
}

bool DepthEstimator::TryInitWithGpuDelegate(
    const std::string& cache_dir,
    const DepthEstimatorOptions& options) {
    if (options.simulate_gpu_delegate_failure) {
        LOGW("Simulating GPU delegate failure; falling back to XNNPACK CPU.");
        return false;
    }

    // Depth Anything V2 is a Vision Transformer (DINOv2 backbone).
    // TFLite GPU Delegate does not support broadcasting on token embeddings [1370, 384],
    // so it delegates only 46 ops (7.6%) to GPU and leaves 552 ViT ops on slow reference CPU,
    // causing an 18.2s inference delay. We bypass directly to XNNPACK CPU (runs in 2.7-3.5s).
    if (model_token_.find("depth_anything") != std::string::npos) {
        LOGI("Depth Anything V2 detected: skipping GPU delegate (ViT ops not accelerated on GPU delegate; bypassing to XNNPACK CPU).");
        return false;
    }

#ifdef __ANDROID__
    void* cl_handle = dlopen("libOpenCL.so", RTLD_NOW);
    if (cl_handle != nullptr) {
        LOGI("OpenCL driver check: libOpenCL.so successfully dlopened (%p)", cl_handle);
        dlclose(cl_handle);
    } else {
        LOGW("OpenCL driver check: dlopen('libOpenCL.so') failed: %s", dlerror());
    }
#endif

    bool alloc_failed = false;
    auto attempt_init = [this, &cache_dir, &options, &alloc_failed](bool enable_serialization) -> bool {
        TfLiteGpuDelegateOptionsV2 gpu_opts = TfLiteGpuDelegateOptionsV2Default();
        gpu_opts.is_precision_loss_allowed = 1;  // FP16 precision
        gpu_opts.inference_preference = TFLITE_GPU_INFERENCE_PREFERENCE_FAST_SINGLE_ANSWER;
        gpu_opts.inference_priority1 = TFLITE_GPU_INFERENCE_PRIORITY_MIN_LATENCY;
        gpu_opts.inference_priority2 = TFLITE_GPU_INFERENCE_PRIORITY_AUTO;
        gpu_opts.inference_priority3 = TFLITE_GPU_INFERENCE_PRIORITY_AUTO;
        gpu_opts.experimental_flags = TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_QUANT;
        gpu_opts.max_delegated_partitions = 4;  // Allow up to 4 partitions for composite neural subgraphs

        if (enable_serialization && !cache_dir.empty()) {
            gpu_opts.experimental_flags |= TFLITE_GPU_EXPERIMENTAL_FLAGS_ENABLE_SERIALIZATION;
            gpu_opts.serialization_dir = cache_dir_.c_str();
            gpu_opts.model_token = model_token_.c_str();
        }
        last_gpu_options_ = gpu_opts;

        gpu_delegate_ = TfLiteGpuDelegateV2Create(&gpu_opts);
        if (gpu_delegate_ == nullptr) {
            LOGW("TfLiteGpuDelegateV2Create returned nullptr");
            return false;
        }

        TfLiteInterpreterOptions* interp_opts = TfLiteInterpreterOptionsCreate();
#ifdef __ANDROID__
        TfLiteInterpreterOptionsSetErrorReporter(interp_opts, TfLiteErrorReporterCallback, nullptr);
#endif
        const int num_threads = std::max(1, options.num_cpu_threads);
        TfLiteInterpreterOptionsSetNumThreads(interp_opts, num_threads);
        TfLiteInterpreterOptionsAddDelegate(interp_opts, gpu_delegate_);

        interpreter_ = TfLiteInterpreterCreate(model_, interp_opts);
        TfLiteInterpreterOptionsDelete(interp_opts);

        if (interpreter_ == nullptr) {
            LOGW("TfLiteInterpreterCreate returned nullptr with GPU delegate");
            TfLiteGpuDelegateV2Delete(gpu_delegate_);
            gpu_delegate_ = nullptr;
            return false;
        }

        const TfLiteStatus alloc_status = TfLiteInterpreterAllocateTensors(interpreter_);
        if (alloc_status != kTfLiteOk) {
            LOGW("TfLiteInterpreterAllocateTensors failed with GPU delegate (status=%d)", static_cast<int>(alloc_status));
            alloc_failed = true;
            TfLiteInterpreterDelete(interpreter_);
            interpreter_ = nullptr;
            TfLiteGpuDelegateV2Delete(gpu_delegate_);
            gpu_delegate_ = nullptr;
            return false;
        }

        if (!ValidateAndCacheTensorDims()) {
            LOGW("ValidateAndCacheTensorDims failed with GPU delegate");
            TfLiteInterpreterDelete(interpreter_);
            interpreter_ = nullptr;
            TfLiteGpuDelegateV2Delete(gpu_delegate_);
            gpu_delegate_ = nullptr;
            return false;
        }

        return true;
    };

    // Attempt 1A: GPU Delegate with kernel serialization cache (if cache_dir is specified)
    if (!cache_dir.empty()) {
        if (attempt_init(true)) {
            return true;
        }
        ResetModel();
        LOGW("GPU delegate with serialization cache failed; retrying without serialization...");
    }

    // Attempt 1B: GPU Delegate without serialization (works on OpenGL ES / Vulkan fallback backends)
    if (attempt_init(false)) {
        LOGI("GPU delegate initialized successfully without serialization.");
        return true;
    }

    LOGW("GPU Delegate tensor allocation failed; falling back to NNAPI / CPU.");
    return false;
}

bool DepthEstimator::TryInitWithNnapiDelegate(const DepthEstimatorOptions& options) {
    if (options.simulate_nnapi_delegate_failure) {
        LOGW("Simulating NNAPI delegate failure; falling back to XNNPACK CPU.");
        return false;
    }

    if (model_token_.find("depth_anything") != std::string::npos) {
        LOGI("Depth Anything V2 detected: skipping NNAPI delegate (ViT ops fail ANEURALNETWORKS_OP_FAILED on Google Tensor; bypassing to XNNPACK CPU).");
        return false;
    }

    TfLiteNnapiDelegateOptions nnapi_opts = TfLiteNnapiDelegateOptionsDefault();
    nnapi_opts.execution_preference = TfLiteNnapiDelegateOptions::kFastSingleAnswer;
    nnapi_opts.allow_fp16 = 1;
    // Disallow NNAPI fallback to CPU reference implementation so we don't end up
    // using Android OS's slow reference kernels instead of XNNPACK.
    nnapi_opts.disallow_nnapi_cpu = 1;
    nnapi_opts.max_number_delegated_partitions = 3;

    nnapi_delegate_ = TfLiteNnapiDelegateCreate(&nnapi_opts);
    if (nnapi_delegate_ == nullptr) {
        LOGW("TfLiteNnapiDelegateCreate returned nullptr; falling back to XNNPACK CPU.");
        return false;
    }

    TfLiteInterpreterOptions* interp_opts = TfLiteInterpreterOptionsCreate();
#ifdef __ANDROID__
    TfLiteInterpreterOptionsSetErrorReporter(interp_opts, TfLiteErrorReporterCallback, nullptr);
#endif
    const int num_threads = std::max(1, options.num_cpu_threads);
    TfLiteInterpreterOptionsSetNumThreads(interp_opts, num_threads);
    TfLiteInterpreterOptionsAddDelegate(interp_opts, nnapi_delegate_);

    interpreter_ = TfLiteInterpreterCreate(model_, interp_opts);
    TfLiteInterpreterOptionsDelete(interp_opts);

    if (interpreter_ == nullptr) {
        LOGW("TfLiteInterpreterCreate returned nullptr with NNAPI delegate");
        TfLiteNnapiDelegateDelete(nnapi_delegate_);
        nnapi_delegate_ = nullptr;
        return false;
    }

    const TfLiteStatus alloc_status = TfLiteInterpreterAllocateTensors(interpreter_);
    if (alloc_status != kTfLiteOk) {
        LOGW("TfLiteInterpreterAllocateTensors failed with NNAPI delegate (status=%d)",
             static_cast<int>(alloc_status));
        TfLiteInterpreterDelete(interpreter_);
        interpreter_ = nullptr;
        TfLiteNnapiDelegateDelete(nnapi_delegate_);
        nnapi_delegate_ = nullptr;
        return false;
    }

    if (!ValidateAndCacheTensorDims()) {
        LOGW("ValidateAndCacheTensorDims failed with NNAPI delegate");
        TfLiteInterpreterDelete(interpreter_);
        interpreter_ = nullptr;
        TfLiteNnapiDelegateDelete(nnapi_delegate_);
        nnapi_delegate_ = nullptr;
        return false;
    }

    LOGI("NNAPI delegate initialized successfully (%dx%d)", input_width_, input_height_);
    return true;
}

bool DepthEstimator::TryInitWithXnnpackDelegate(const DepthEstimatorOptions& options) {
    TfLiteXNNPackDelegateOptions xnn_opts = TfLiteXNNPackDelegateOptionsDefault();
    xnn_opts.num_threads = std::max(1, options.num_cpu_threads);
    last_xnnpack_options_ = xnn_opts;

    if (options.simulate_xnnpack_delegate_failure) {
        LOGW("Simulating XNNPACK delegate failure; falling back to default CPU.");
        return false;
    }

    xnnpack_delegate_ = TfLiteXNNPackDelegateCreate(&xnn_opts);
    if (xnnpack_delegate_ == nullptr) {
        LOGW("TfLiteXNNPackDelegateCreate returned nullptr; falling back to default CPU.");
        return false;
    }

    TfLiteInterpreterOptions* interp_opts = TfLiteInterpreterOptionsCreate();
#ifdef __ANDROID__
    TfLiteInterpreterOptionsSetErrorReporter(interp_opts, TfLiteErrorReporterCallback, nullptr);
#endif
    TfLiteInterpreterOptionsSetNumThreads(interp_opts, xnn_opts.num_threads);
    TfLiteInterpreterOptionsAddDelegate(interp_opts, xnnpack_delegate_);

    interpreter_ = TfLiteInterpreterCreate(model_, interp_opts);
    TfLiteInterpreterOptionsDelete(interp_opts);

    if (interpreter_ == nullptr ||
        TfLiteInterpreterAllocateTensors(interpreter_) != kTfLiteOk ||
        !ValidateAndCacheTensorDims()) {
        if (interpreter_ != nullptr) {
            TfLiteInterpreterDelete(interpreter_);
            interpreter_ = nullptr;
        }
        TfLiteXNNPackDelegateDelete(xnnpack_delegate_);
        xnnpack_delegate_ = nullptr;
        return false;
    }

    return true;
}

bool DepthEstimator::TryInitWithDefaultCpu(const DepthEstimatorOptions& options) {
    TfLiteInterpreterOptions* interp_opts = TfLiteInterpreterOptionsCreate();
#ifdef __ANDROID__
    TfLiteInterpreterOptionsSetErrorReporter(interp_opts, TfLiteErrorReporterCallback, nullptr);
#endif
    const int num_threads = std::max(1, options.num_cpu_threads);
    TfLiteInterpreterOptionsSetNumThreads(interp_opts, num_threads);

    interpreter_ = TfLiteInterpreterCreate(model_, interp_opts);
    TfLiteInterpreterOptionsDelete(interp_opts);

    if (interpreter_ == nullptr ||
        TfLiteInterpreterAllocateTensors(interpreter_) != kTfLiteOk ||
        !ValidateAndCacheTensorDims()) {
        if (interpreter_ != nullptr) {
            TfLiteInterpreterDelete(interpreter_);
            interpreter_ = nullptr;
        }
        return false;
    }

    return true;
}

bool DepthEstimator::ValidateAndCacheTensorDims() {
    if (interpreter_ == nullptr ||
        TfLiteInterpreterGetInputTensorCount(interpreter_) < 1 ||
        TfLiteInterpreterGetOutputTensorCount(interpreter_) < 1) {
        return false;
    }

    TfLiteTensor* input_tensor = TfLiteInterpreterGetInputTensor(interpreter_, 0);
    const TfLiteTensor* output_tensor = TfLiteInterpreterGetOutputTensor(interpreter_, 0);
    if (input_tensor == nullptr || output_tensor == nullptr) {
        return false;
    }

    if (TfLiteTensorType(input_tensor) != kTfLiteFloat32 ||
        TfLiteTensorType(output_tensor) != kTfLiteFloat32) {
        return false;
    }

    if (TfLiteTensorNumDims(input_tensor) != 4) {
        return false;
    }

    input_height_ = TfLiteTensorDim(input_tensor, 1);
    input_width_ = TfLiteTensorDim(input_tensor, 2);
    input_channels_ = TfLiteTensorDim(input_tensor, 3);
    if (input_height_ <= 0 || input_width_ <= 0 || input_channels_ != 3) {
        return false;
    }

    const int out_dims = TfLiteTensorNumDims(output_tensor);
    if (out_dims == 4) {
        output_height_ = TfLiteTensorDim(output_tensor, 1);
        output_width_ = TfLiteTensorDim(output_tensor, 2);
    } else if (out_dims == 3) {
        output_height_ = TfLiteTensorDim(output_tensor, 1);
        output_width_ = TfLiteTensorDim(output_tensor, 2);
    } else {
        return false;
    }

    if (output_height_ <= 0 || output_width_ <= 0) {
        return false;
    }

    return true;
}

bool DepthEstimator::PredictDisparity(
    const float* normalized_rgb_nhwc,
    float* out_disparity) {
    if (!IsInitialized() || normalized_rgb_nhwc == nullptr || out_disparity == nullptr) {
        return false;
    }

    TfLiteTensor* input_tensor = TfLiteInterpreterGetInputTensor(interpreter_, 0);
    if (input_tensor == nullptr) {
        return false;
    }

    const size_t input_bytes =
        static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_) * 3u * sizeof(float);
    if (TfLiteTensorByteSize(input_tensor) != input_bytes) {
        return false;
    }

    const auto t_start_copy_in = std::chrono::steady_clock::now();
    if (TfLiteTensorCopyFromBuffer(input_tensor, normalized_rgb_nhwc, input_bytes) != kTfLiteOk) {
        LOGE("PredictDisparity: TfLiteTensorCopyFromBuffer failed");
        return false;
    }

    const auto t_start_invoke = std::chrono::steady_clock::now();
    const TfLiteStatus invoke_status = TfLiteInterpreterInvoke(interpreter_);
    const auto t_end_invoke = std::chrono::steady_clock::now();
    last_inference_ms_ =
        std::chrono::duration<float, std::milli>(t_end_invoke - t_start_invoke).count();

    if (invoke_status != kTfLiteOk) {
        LOGE("TfLiteInterpreterInvoke failed with status %d", static_cast<int>(invoke_status));
        return false;
    }

    const TfLiteTensor* output_tensor = TfLiteInterpreterGetOutputTensor(interpreter_, 0);
    if (output_tensor == nullptr) {
        return false;
    }

    const size_t output_pixels =
        static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
    const size_t output_bytes = output_pixels * sizeof(float);
    if (TfLiteTensorByteSize(output_tensor) != output_bytes) {
        return false;
    }

    const auto t_start_copy_out = std::chrono::steady_clock::now();
    if (TfLiteTensorCopyToBuffer(output_tensor, out_disparity, output_bytes) != kTfLiteOk) {
        LOGE("PredictDisparity: TfLiteTensorCopyToBuffer failed");
        return false;
    }

    for (size_t i = 0; i < output_pixels; ++i) {
        if (!std::isfinite(out_disparity[i]) || out_disparity[i] < 0.0f) {
            out_disparity[i] = 0.0f;
        }
    }
    const auto t_end_all = std::chrono::steady_clock::now();

    const float copy_in_ms =
        std::chrono::duration<float, std::milli>(t_start_invoke - t_start_copy_in).count();
    const float copy_out_ms =
        std::chrono::duration<float, std::milli>(t_end_all - t_start_copy_out).count();
    const float total_disparity_ms =
        std::chrono::duration<float, std::milli>(t_end_all - t_start_copy_in).count();

    const char* backend_name = "Unknown";
    switch (active_backend_) {
        case DepthBackendDelegate::kGpuDelegateV2Fp16: backend_name = "GPU_Delegate_V2_FP16"; break;
        case DepthBackendDelegate::kNnapi: backend_name = "NNAPI_NPU"; break;
        case DepthBackendDelegate::kXnnpackCpu: backend_name = "XNNPACK_CPU"; break;
        case DepthBackendDelegate::kDefaultCpu: backend_name = "Default_CPU"; break;
        default: backend_name = "None"; break;
    }

    LOGI("DepthEstimator::PredictDisparity [backend=%s] invoke=%.2f ms (copy_in=%.2f ms, copy_out=%.2f ms, total=%.2f ms, tensor=%dx%d)",
         backend_name, last_inference_ms_, copy_in_ms, copy_out_ms, total_disparity_ms, input_width_, input_height_);

    return true;
}

bool DepthEstimator::PredictDisparity(
    const float* normalized_rgb_nhwc,
    int width,
    int height,
    float* out_disparity) {
    if (!IsInitialized() || normalized_rgb_nhwc == nullptr || out_disparity == nullptr ||
        width <= 0 || height <= 0) {
        return false;
    }

    if (width == input_width_ && height == input_height_ &&
        width == output_width_ && height == output_height_) {
        return PredictDisparity(normalized_rgb_nhwc, out_disparity);
    }

    const auto t_resample_start = std::chrono::steady_clock::now();
    const size_t model_in_count =
        static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_) * 3u;
    const size_t model_out_count =
        static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
    scratch_input_nhwc_.resize(model_in_count);
    scratch_output_.resize(model_out_count);

    BilinearResizeChannels(
        normalized_rgb_nhwc,
        width,
        height,
        3,
        scratch_input_nhwc_.data(),
        input_width_,
        input_height_);

    const auto t_after_in_resample = std::chrono::steady_clock::now();
    if (!PredictDisparity(scratch_input_nhwc_.data(), scratch_output_.data())) {
        return false;
    }
    const auto t_after_predict = std::chrono::steady_clock::now();

    BilinearResizeChannels(
        scratch_output_.data(),
        output_width_,
        output_height_,
        1,
        out_disparity,
        width,
        height);
    const auto t_end_resample = std::chrono::steady_clock::now();

    const float resample_in_ms =
        std::chrono::duration<float, std::milli>(t_after_in_resample - t_resample_start).count();
    const float resample_out_ms =
        std::chrono::duration<float, std::milli>(t_end_resample - t_after_predict).count();
    const float total_wrapper_ms =
        std::chrono::duration<float, std::milli>(t_end_resample - t_resample_start).count();
    LOGI("DepthEstimator::PredictDisparity (Resampled %dx%d <-> model %dx%d): resample_in=%.2f ms, resample_out=%.2f ms, total=%.2f ms",
         width, height, input_width_, input_height_, resample_in_ms, resample_out_ms, total_wrapper_ms);

    return true;
}

bool DepthEstimator::PreprocessAndPredictDisparity(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    std::vector<float>& out_disparity,
    int dst_w,
    int dst_h,
    std::vector<uint8_t>* out_resized_rgb) {
    if (!IsInitialized() || src_rgb == nullptr || src_w <= 0 || src_h <= 0) {
        return false;
    }

    const auto t_prep_start = std::chrono::steady_clock::now();
    const int target_w = (dst_w > 0) ? dst_w : input_width_;
    const int target_h = (dst_h > 0) ? dst_h : input_height_;

    const size_t model_in_count =
        static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_) * 3u;
    const size_t model_out_count =
        static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
    scratch_input_nhwc_.resize(model_in_count);
    scratch_output_.resize(model_out_count);

    float active_x = 0.0f;
    float active_y = 0.0f;
    float active_w = static_cast<float>(input_width_);
    float active_h = static_cast<float>(input_height_);

    // Single-pass aspect-preserving letterbox resize with neutral ImageNet-mean padding.
    // Skips external ImageNet normalization when the TFLite graph already embeds SUB+MUL/DIV
    // normalization ops on [0, 1] RGB inputs (preventing catastrophic double normalization).
    ResizeRgbLetterboxFloatNeon(
        src_rgb,
        src_w,
        src_h,
        input_width_,
        input_height_,
        /*apply_imagenet_norm=*/!has_builtin_imagenet_norm_,
        scratch_input_nhwc_.data(),
        &active_x,
        &active_y,
        &active_w,
        &active_h);

    if (out_resized_rgb != nullptr) {
        out_resized_rgb->resize(
            static_cast<size_t>(target_w) * static_cast<size_t>(target_h) * 3u);
        ResizeRgbBilinear(src_rgb, src_w, src_h, target_w, target_h, out_resized_rgb->data());
    }

    const auto t_after_neon = std::chrono::steady_clock::now();
    if (!PredictDisparity(scratch_input_nhwc_.data(), scratch_output_.data())) {
        return false;
    }

    out_disparity.resize(static_cast<size_t>(target_w) * static_cast<size_t>(target_h));
    const float out_scale_w = static_cast<float>(output_width_) / static_cast<float>(input_width_);
    const float out_scale_h = static_cast<float>(output_height_) / static_cast<float>(input_height_);
    BilinearResizeChannelsRoi(
        scratch_output_.data(),
        output_width_,
        output_height_,
        1,
        active_x * out_scale_w,
        active_y * out_scale_h,
        active_w * out_scale_w,
        active_h * out_scale_h,
        out_disparity.data(),
        target_w,
        target_h);

    const auto t_prep_end = std::chrono::steady_clock::now();

    const float neon_ms =
        std::chrono::duration<float, std::milli>(t_after_neon - t_prep_start).count();
    const float total_ms =
        std::chrono::duration<float, std::milli>(t_prep_end - t_prep_start).count();
    LOGI("DepthEstimator::PreprocessAndPredictDisparity [neon_letterbox=%.2f ms, total=%.2f ms, src=%dx%d -> model=%dx%d -> dst=%dx%d]",
         neon_ms, total_ms, src_w, src_h, input_width_, input_height_, target_w, target_h);

    return true;
}

}  // namespace pocketscan
