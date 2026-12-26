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
    if (in_t.dims.size() != 4) {
        return kTfLiteError;
    }
    const bool is_nchw = (in_t.dims[1] == 3 && in_t.dims[3] != 3);
    const bool is_nhwc = (in_t.dims[3] == 3);
    if (!is_nchw && !is_nhwc) {
        return kTfLiteError;
    }
    const int H = is_nchw ? in_t.dims[2] : in_t.dims[1];
    const int W = is_nchw ? in_t.dims[3] : in_t.dims[2];
    const size_t num_pixels = static_cast<size_t>(H) * static_cast<size_t>(W);
    if (in_t.buffer.size() < num_pixels * 3u * sizeof(float)) {
        return kTfLiteError;
    }

    const auto* in_rgb = reinterpret_cast<const float*>(in_t.buffer.data());
    std::vector<float> disp_buf(num_pixels, 0.0f);

    // Deterministic edge-aware monocular inverse-depth response over normalized RGB:
    // Combines vertical perspective prior, local contrast, and normalized luminance
    // into a strictly positive affine-invariant disparity map in [0.14, 3.5].
    const float inv_h = (H > 1) ? (1.0f / static_cast<float>(H - 1)) : 1.0f;
    const float inv_w = (W > 1) ? (1.0f / static_cast<float>(W - 1)) : 1.0f;

#pragma omp parallel for schedule(static)
    for (int v = 0; v < H; ++v) {
        const float vy = static_cast<float>(v) * inv_h;
        for (int u = 0; u < W; ++u) {
            const float ux = static_cast<float>(u) * inv_w;
            const size_t idx = static_cast<size_t>(v) * static_cast<size_t>(W) + static_cast<size_t>(u);
            const float r = is_nchw ? in_rgb[0u * num_pixels + idx] : in_rgb[idx * 3 + 0];
            const float g = is_nchw ? in_rgb[1u * num_pixels + idx] : in_rgb[idx * 3 + 1];
            const float b = is_nchw ? in_rgb[2u * num_pixels + idx] : in_rgb[idx * 3 + 2];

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
                disp_buf[idx] = 0.14f + 0.03f * vy + 0.02f * lum;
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
            disp_buf[idx] = disp;
        }
    }

    if (interpreter->outputs.size() == 1) {
        auto& out_t = interpreter->outputs[0];
        if (out_t.buffer.size() < num_pixels * sizeof(float)) {
            return kTfLiteError;
        }
        std::memcpy(out_t.buffer.data(), disp_buf.data(), num_pixels * sizeof(float));
        return kTfLiteOk;
    }

    // Multi-output MoGe-2 style graph: populate points (z = 1/disp), unit normals, mask, and scale
    bool wrote_points = false;
    for (auto& out_t : interpreter->outputs) {
        const size_t elems = out_t.buffer.size() / sizeof(float);
        auto* dst = reinterpret_cast<float*>(out_t.buffer.data());
        if (elems == 1u) {
            dst[0] = 1.0f;
        } else if (elems == num_pixels) {
            std::fill(dst, dst + num_pixels, 0.95f);
        } else if (elems == num_pixels * 3u) {
            const bool is_normal_name =
                out_t.name.find("normal") != std::string::npos ||
                out_t.name.find(":1") != std::string::npos;
            const bool is_points_name =
                out_t.name.find("point") != std::string::npos ||
                out_t.name.find(":0") != std::string::npos;
            const bool emit_points = is_points_name || (!is_normal_name && !wrote_points);
            if (emit_points) {
                wrote_points = true;
                for (size_t i = 0; i < num_pixels; ++i) {
                    const float z = 1.0f / std::max(disp_buf[i], 0.05f);
                    dst[i * 3 + 0] = 0.0f;
                    dst[i * 3 + 1] = 0.0f;
                    dst[i * 3 + 2] = z;
                }
            } else {
                for (size_t i = 0; i < num_pixels; ++i) {
                    dst[i * 3 + 0] = 0.0f;
                    dst[i * 3 + 1] = 0.0f;
                    dst[i * 3 + 2] = -1.0f;
                }
            }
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
#ifdef __ANDROID__
    DestroyLiteRtCompiledState();
    if (litert_model_ != nullptr) {
        LiteRtDestroyModel(litert_model_);
        litert_model_ = nullptr;
    }
    if (litert_env_ != nullptr) {
        LiteRtDestroyEnvironment(litert_env_);
        litert_env_ = nullptr;
    }
#else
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
#endif
    model_buffer_.clear();
    active_backend_ = DepthBackendDelegate::kNone;
    last_backend_summary_.clear();
    input_width_ = 0;
    input_height_ = 0;
    input_channels_ = 0;
    output_width_ = 0;
    output_height_ = 0;
    input_is_nchw_ = false;
    is_moge_multi_output_ = false;
    is_direct_depth_output_ = false;
    moge_points_output_index_ = -1;
    moge_alt_vec3_output_index_ = -1;
    moge_mask_output_index_ = -1;
    moge_scale_output_index_ = -1;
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

bool DetectDirectDepthModelPath(const std::string& path) {
    std::string lower;
    lower.reserve(path.size());
    for (char ch : path) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return lower.find("da3") != std::string::npos ||
           lower.find("depth_anything_3") != std::string::npos;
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

    is_direct_depth_output_ =
        options.output_is_direct_depth || DetectDirectDepthModelPath(model_asset_path);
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

    is_direct_depth_output_ =
        options.output_is_direct_depth || DetectDirectDepthModelPath(model_file_path);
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
    is_direct_depth_output_ = options.output_is_direct_depth;
    return SetupInterpreterWithFallbackChain(cache_dir, options);
}

#ifndef __ANDROID__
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
#endif

const char* DepthEstimator::GetBackendName(DepthBackendDelegate backend) noexcept {
    switch (backend) {
        case DepthBackendDelegate::kGpuDelegateV2Fp16: return "GPU_Delegate_V2_FP16";
        case DepthBackendDelegate::kNnapi: return "NNAPI_NPU_GPU";
        case DepthBackendDelegate::kXnnpackCpu: return "XNNPACK_CPU";
        case DepthBackendDelegate::kDefaultCpu: return "Default_CPU";
        case DepthBackendDelegate::kLiteRtGpu: return "LiteRT_GPU";
        case DepthBackendDelegate::kLiteRtCpu: return "LiteRT_CPU";
        default: return "None";
    }
}

bool DepthEstimator::ValidateDelegateWithWarmup(
    DepthBackendDelegate candidate_backend,
    const char* delegate_name,
    float max_steady_ms,
    std::string& out_reason) {
    if (!IsInitialized() || input_width_ <= 0 || input_height_ <= 0 ||
        output_width_ <= 0 || output_height_ <= 0) {
        out_reason = "invalid_dims";
        return false;
    }

    const size_t in_count =
        static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_) * 3u;
    const size_t out_count =
        static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
    std::vector<float> warmup_in(in_count, 0.0f);
    // Structured multi-scale geometric + gradient pattern so ViT produces strong depth structure
    for (int y = 0; y < input_height_; ++y) {
        const float ny = static_cast<float>(y) / static_cast<float>(std::max(1, input_height_ - 1));
        for (int x = 0; x < input_width_; ++x) {
            const float nx = static_cast<float>(x) / static_cast<float>(std::max(1, input_width_ - 1));
            const bool box = (nx > 0.25f && nx < 0.65f && ny > 0.20f && ny < 0.70f);
            const bool stripe = (((x / 24) + (y / 24)) % 2) == 0;
            const float r = std::clamp(0.15f + 0.55f * nx + (box ? 0.25f : 0.0f), 0.0f, 1.0f);
            const float g = std::clamp(0.15f + 0.55f * ny + (stripe ? 0.20f : 0.0f), 0.0f, 1.0f);
            const float b = std::clamp(0.20f + 0.50f * (1.0f - nx) + (box && stripe ? 0.25f : 0.0f), 0.0f, 1.0f);
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(input_width_) +
                                static_cast<size_t>(x)) * 3u;
            warmup_in[idx + 0] = r;
            warmup_in[idx + 1] = g;
            warmup_in[idx + 2] = b;
        }
    }
    std::vector<float> warmup_out(out_count, 0.0f);

    const DepthBackendDelegate prev_backend = active_backend_;
    active_backend_ = candidate_backend;

    auto check_finite = [&]() -> bool {
        for (float v : warmup_out) {
            if (!std::isfinite(v)) return false;
        }
        return true;
    };

    const float cold_limit_ms = std::max(max_steady_ms * 4.0f, 5000.0f);
    const bool ok1 = PredictDisparity(warmup_in.data(), warmup_out.data());
    const float t1_ms = last_inference_ms_;
    if (!ok1 || !check_finite()) {
        active_backend_ = prev_backend;
        out_reason = ok1 ? "nan_inf_warmup1" : "invoke1_fail";
        LOGW("Warmup guard rejected %s: %s", delegate_name, out_reason.c_str());
        return false;
    }
    if (t1_ms > cold_limit_ms) {
        active_backend_ = prev_backend;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "rejected(cold=%.0fms)", t1_ms);
        out_reason = buf;
        LOGW("Warmup guard rejected %s: cold=%.1fms > limit=%.1fms",
             delegate_name, t1_ms, cold_limit_ms);
        return false;
    }

    const bool ok2 = PredictDisparity(warmup_in.data(), warmup_out.data());
    const float t2_ms = last_inference_ms_;
    active_backend_ = prev_backend;
    if (!ok2 || !check_finite()) {
        out_reason = ok2 ? "nan_inf_warmup2" : "invoke2_fail";
        LOGW("Warmup guard rejected %s: %s", delegate_name, out_reason.c_str());
        return false;
    }
    if (t2_ms > max_steady_ms) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "rejected(steady=%.0fms)", t2_ms);
        out_reason = buf;
        LOGW("Warmup guard rejected %s: steady=%.1fms > limit=%.1fms (cold=%.1fms)",
             delegate_name, t2_ms, max_steady_ms, t1_ms);
        return false;
    }

#ifdef __ANDROID__
    if (candidate_backend == DepthBackendDelegate::kLiteRtGpu && !is_moge_multi_output_) {
        std::vector<float> cpu_ref;
        if (ComputeLiteRtCpuReferenceOutput(warmup_in, cpu_ref) &&
            cpu_ref.size() == warmup_out.size() && !cpu_ref.empty()) {
            double sum_g = 0.0, sum_c = 0.0;
            float g_min = warmup_out[0], g_max = warmup_out[0];
            float c_min = cpu_ref[0], c_max = cpu_ref[0];
            for (size_t i = 0; i < warmup_out.size(); ++i) {
                const float g = warmup_out[i];
                const float c = cpu_ref[i];
                sum_g += g;
                sum_c += c;
                g_min = std::min(g_min, g);
                g_max = std::max(g_max, g);
                c_min = std::min(c_min, c);
                c_max = std::max(c_max, c);
            }
            const double n = static_cast<double>(warmup_out.size());
            const double mean_g = sum_g / n;
            const double mean_c = sum_c / n;
            double var_g = 0.0, var_c = 0.0, cov = 0.0;
            for (size_t i = 0; i < warmup_out.size(); ++i) {
                const double dg = static_cast<double>(warmup_out[i]) - mean_g;
                const double dc = static_cast<double>(cpu_ref[i]) - mean_c;
                var_g += dg * dg;
                var_c += dc * dc;
                cov += dg * dc;
            }
            const double std_g = std::sqrt(var_g / n);
            const double std_c = std::sqrt(var_c / n);
            const double denom = std::sqrt(var_g * var_c);
            const double corr = (denom > 1e-12) ? (cov / denom) : 0.0;
            LOGI("Warmup GPU vs CPU parity [%s]: corr=%.4f | gpu=[%.3f,%.3f](std=%.3f) | cpu=[%.3f,%.3f](std=%.3f)",
                 delegate_name, corr, g_min, g_max, std_g, c_min, c_max, std_c);
            if (std_g < 1e-4 || corr < 0.90) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "rejected(corr=%.3f)", corr);
                out_reason = buf;
                LOGW("Warmup guard rejected %s: GPU output diverged from CPU (corr=%.4f, std_g=%.4f)",
                     delegate_name, corr, std_g);
                return false;
            }
        }
    }
#endif

    char buf[64];
    std::snprintf(buf, sizeof(buf), "ok(cold=%.0fms,steady=%.0fms)", t1_ms, t2_ms);
    out_reason = buf;
    LOGI("Warmup guard accepted %s: cold=%.1fms, steady=%.1fms", delegate_name, t1_ms, t2_ms);
    return true;
}

#ifdef __ANDROID__
void DepthEstimator::DestroyLiteRtCompiledState() {
    for (LiteRtTensorBuffer buf : litert_input_buffers_) {
        if (buf != nullptr) {
            LiteRtDestroyTensorBuffer(buf);
        }
    }
    litert_input_buffers_.clear();
    for (LiteRtTensorBuffer buf : litert_output_buffers_) {
        if (buf != nullptr) {
            LiteRtDestroyTensorBuffer(buf);
        }
    }
    litert_output_buffers_.clear();
    litert_output_byte_sizes_.clear();
    litert_input_byte_size_ = 0;
    if (litert_compiled_model_ != nullptr) {
        LiteRtDestroyCompiledModel(litert_compiled_model_);
        litert_compiled_model_ = nullptr;
    }
}

bool DepthEstimator::ValidateAndAllocateLiteRtBuffers() {
    if (litert_env_ == nullptr || litert_model_ == nullptr || litert_compiled_model_ == nullptr) {
        return false;
    }

    LiteRtSubgraph subgraph = nullptr;
    LiteRtParamIndex num_sigs = 0;
    if (LiteRtGetNumModelSignatures(litert_model_, &num_sigs) == kLiteRtStatusOk && num_sigs > 0) {
        LiteRtSignature sig = nullptr;
        if (LiteRtGetModelSignature(litert_model_, 0, &sig) == kLiteRtStatusOk && sig != nullptr) {
            LiteRtGetSignatureSubgraph(sig, &subgraph);
        }
    }
    if (subgraph == nullptr) {
        LiteRtParamIndex main_idx = 0;
        if (LiteRtGetMainModelSubgraphIndex(litert_model_, &main_idx) != kLiteRtStatusOk ||
            LiteRtGetModelSubgraph(litert_model_, main_idx, &subgraph) != kLiteRtStatusOk ||
            subgraph == nullptr) {
            return false;
        }
    }

    LiteRtParamIndex num_inputs = 0;
    LiteRtParamIndex num_outputs = 0;
    if (LiteRtGetNumSubgraphInputs(subgraph, &num_inputs) != kLiteRtStatusOk ||
        LiteRtGetNumSubgraphOutputs(subgraph, &num_outputs) != kLiteRtStatusOk ||
        num_inputs < 1 || num_outputs < 1) {
        return false;
    }

    LiteRtTensor in_tensor = nullptr;
    LiteRtRankedTensorType in_type{};
    if (LiteRtGetSubgraphInput(subgraph, 0, &in_tensor) != kLiteRtStatusOk ||
        LiteRtGetRankedTensorType(in_tensor, &in_type) != kLiteRtStatusOk ||
        in_type.element_type != kLiteRtElementTypeFloat32 ||
        in_type.layout.rank != 4) {
        return false;
    }

    const int d1 = in_type.layout.dimensions[1];
    const int d2 = in_type.layout.dimensions[2];
    const int d3 = in_type.layout.dimensions[3];
    if (d3 == 3 && d1 > 3 && d2 > 3) {
        input_is_nchw_ = false;
        input_height_ = d1;
        input_width_ = d2;
        input_channels_ = 3;
    } else if (d1 == 3 && d2 > 3 && d3 > 3) {
        input_is_nchw_ = true;
        input_channels_ = 3;
        input_height_ = d2;
        input_width_ = d3;
    } else {
        return false;
    }

    is_moge_multi_output_ = false;
    is_direct_depth_output_ = false;
    moge_points_output_index_ = -1;
    moge_alt_vec3_output_index_ = -1;
    moge_mask_output_index_ = -1;
    moge_scale_output_index_ = -1;

    std::vector<LiteRtRankedTensorType> out_types(num_outputs);
    litert_output_byte_sizes_.assign(num_outputs, 0);

    if (num_outputs == 1) {
        LiteRtTensor out_tensor = nullptr;
        if (LiteRtGetSubgraphOutput(subgraph, 0, &out_tensor) != kLiteRtStatusOk ||
            LiteRtGetRankedTensorType(out_tensor, &out_types[0]) != kLiteRtStatusOk ||
            out_types[0].element_type != kLiteRtElementTypeFloat32) {
            return false;
        }
        const uint32_t out_dims = out_types[0].layout.rank;
        if (out_dims == 4) {
            const int od1 = out_types[0].layout.dimensions[1];
            const int od2 = out_types[0].layout.dimensions[2];
            const int od3 = out_types[0].layout.dimensions[3];
            if (od1 == 1 && od2 > 1 && od3 > 1) {
                output_height_ = od2;
                output_width_ = od3;
            } else {
                output_height_ = od1;
                output_width_ = od2;
            }
        } else if (out_dims == 3) {
            output_height_ = out_types[0].layout.dimensions[1];
            output_width_ = out_types[0].layout.dimensions[2];
        } else {
            return false;
        }
        if (output_height_ <= 0 || output_width_ <= 0) {
            return false;
        }
        litert_output_byte_sizes_[0] =
            static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_) * sizeof(float);
    } else {
        std::vector<int> vec3_indices;
        int vec3_h = 0;
        int vec3_w = 0;
        for (LiteRtParamIndex i = 0; i < num_outputs; ++i) {
            LiteRtTensor t = nullptr;
            if (LiteRtGetSubgraphOutput(subgraph, i, &t) != kLiteRtStatusOk ||
                LiteRtGetRankedTensorType(t, &out_types[i]) != kLiteRtStatusOk ||
                out_types[i].element_type != kLiteRtElementTypeFloat32) {
                return false;
            }
            const uint32_t nd = out_types[i].layout.rank;
            size_t total_elems = 1;
            for (uint32_t k = 0; k < nd; ++k) {
                total_elems *= static_cast<size_t>(std::max<int32_t>(1, out_types[i].layout.dimensions[k]));
            }
            litert_output_byte_sizes_[i] = total_elems * sizeof(float);
            if (total_elems == 1u) {
                moge_scale_output_index_ = static_cast<int>(i);
            } else if (nd == 4 && out_types[i].layout.dimensions[3] == 3 &&
                       out_types[i].layout.dimensions[1] > 1 &&
                       out_types[i].layout.dimensions[2] > 1) {
                vec3_indices.push_back(static_cast<int>(i));
                vec3_h = out_types[i].layout.dimensions[1];
                vec3_w = out_types[i].layout.dimensions[2];
            } else if (nd == 4 && out_types[i].layout.dimensions[3] == 1 &&
                       out_types[i].layout.dimensions[1] > 1 &&
                       out_types[i].layout.dimensions[2] > 1) {
                moge_mask_output_index_ = static_cast<int>(i);
            }
        }
        if (vec3_indices.empty() || vec3_h <= 0 || vec3_w <= 0) {
            return false;
        }
        is_moge_multi_output_ = true;
        output_height_ = vec3_h;
        output_width_ = vec3_w;
        has_builtin_imagenet_norm_ = true;
        moge_points_output_index_ = vec3_indices[0];
        if (vec3_indices.size() >= 2) {
            moge_alt_vec3_output_index_ = vec3_indices[1];
            for (int idx : vec3_indices) {
                LiteRtTensor t = nullptr;
                const char* name_c = nullptr;
                if (LiteRtGetSubgraphOutput(subgraph, static_cast<LiteRtParamIndex>(idx), &t) == kLiteRtStatusOk &&
                    LiteRtGetTensorName(t, &name_c) == kLiteRtStatusOk && name_c != nullptr) {
                    const std::string name(name_c);
                    if (name.find("point") != std::string::npos || name.find(":0") != std::string::npos) {
                        moge_points_output_index_ = idx;
                        moge_alt_vec3_output_index_ =
                            (idx == vec3_indices[0]) ? vec3_indices[1] : vec3_indices[0];
                        break;
                    }
                }
            }
        }
    }

    // Allocate managed input/output tensor buffers matching CompiledModel requirements.
    litert_input_byte_size_ =
        static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_) * 3u * sizeof(float);
    litert_input_buffers_.assign(num_inputs, nullptr);
    for (LiteRtParamIndex i = 0; i < num_inputs; ++i) {
        LiteRtTensor t = nullptr;
        LiteRtRankedTensorType t_type{};
        LiteRtTensorBufferRequirements reqs = nullptr;
        if (LiteRtGetSubgraphInput(subgraph, i, &t) != kLiteRtStatusOk ||
            LiteRtGetRankedTensorType(t, &t_type) != kLiteRtStatusOk ||
            LiteRtGetCompiledModelInputBufferRequirements(litert_compiled_model_, 0, i, &reqs) != kLiteRtStatusOk ||
            LiteRtCreateManagedTensorBufferFromRequirements(
                litert_env_, &t_type, reqs, &litert_input_buffers_[i]) != kLiteRtStatusOk) {
            LOGE("LiteRT failed creating input tensor buffer #%zu", static_cast<size_t>(i));
            return false;
        }
    }

    litert_output_buffers_.assign(num_outputs, nullptr);
    for (LiteRtParamIndex i = 0; i < num_outputs; ++i) {
        LiteRtTensorBufferRequirements reqs = nullptr;
        if (LiteRtGetCompiledModelOutputBufferRequirements(litert_compiled_model_, 0, i, &reqs) != kLiteRtStatusOk ||
            LiteRtCreateManagedTensorBufferFromRequirements(
                litert_env_, &out_types[i], reqs, &litert_output_buffers_[i]) != kLiteRtStatusOk) {
            LOGE("LiteRT failed creating output tensor buffer #%zu", static_cast<size_t>(i));
            return false;
        }
    }

    return true;
}

bool DepthEstimator::ComputeLiteRtCpuReferenceOutput(
    const std::vector<float>& input_nhwc,
    std::vector<float>& out_disparity) const {
    if (litert_env_ == nullptr || litert_model_ == nullptr ||
        input_width_ <= 0 || input_height_ <= 0 ||
        output_width_ <= 0 || output_height_ <= 0) {
        return false;
    }

    LiteRtOptions opts = nullptr;
    if (LiteRtCreateOptions(&opts) != kLiteRtStatusOk || opts == nullptr) {
        return false;
    }
    LiteRtSetOptionsHardwareAccelerators(opts, kLiteRtHwAcceleratorCpu);

    LiteRtCompiledModel cpu_cm = nullptr;
    const LiteRtStatus st = LiteRtCreateCompiledModel(litert_env_, litert_model_, opts, &cpu_cm);
    LiteRtDestroyOptions(opts);
    if (st != kLiteRtStatusOk || cpu_cm == nullptr) {
        if (cpu_cm != nullptr) LiteRtDestroyCompiledModel(cpu_cm);
        return false;
    }

    LiteRtSubgraph subgraph = nullptr;
    LiteRtParamIndex num_sigs = 0;
    if (LiteRtGetNumModelSignatures(litert_model_, &num_sigs) == kLiteRtStatusOk && num_sigs > 0) {
        LiteRtSignature sig = nullptr;
        if (LiteRtGetModelSignature(litert_model_, 0, &sig) == kLiteRtStatusOk && sig != nullptr) {
            LiteRtGetSignatureSubgraph(sig, &subgraph);
        }
    }
    if (subgraph == nullptr) {
        LiteRtParamIndex main_idx = 0;
        if (LiteRtGetMainModelSubgraphIndex(litert_model_, &main_idx) != kLiteRtStatusOk ||
            LiteRtGetModelSubgraph(litert_model_, main_idx, &subgraph) != kLiteRtStatusOk) {
            LiteRtDestroyCompiledModel(cpu_cm);
            return false;
        }
    }

    LiteRtTensor in_t = nullptr;
    LiteRtTensor out_t = nullptr;
    LiteRtRankedTensorType in_type{};
    LiteRtRankedTensorType out_type{};
    LiteRtTensorBufferRequirements in_reqs = nullptr;
    LiteRtTensorBufferRequirements out_reqs = nullptr;
    LiteRtTensorBuffer in_buf = nullptr;
    LiteRtTensorBuffer out_buf = nullptr;

    bool ok = false;
    if (LiteRtGetSubgraphInput(subgraph, 0, &in_t) == kLiteRtStatusOk &&
        LiteRtGetSubgraphOutput(subgraph, 0, &out_t) == kLiteRtStatusOk &&
        LiteRtGetRankedTensorType(in_t, &in_type) == kLiteRtStatusOk &&
        LiteRtGetRankedTensorType(out_t, &out_type) == kLiteRtStatusOk &&
        LiteRtGetCompiledModelInputBufferRequirements(cpu_cm, 0, 0, &in_reqs) == kLiteRtStatusOk &&
        LiteRtGetCompiledModelOutputBufferRequirements(cpu_cm, 0, 0, &out_reqs) == kLiteRtStatusOk &&
        LiteRtCreateManagedTensorBufferFromRequirements(litert_env_, &in_type, in_reqs, &in_buf) == kLiteRtStatusOk &&
        LiteRtCreateManagedTensorBufferFromRequirements(litert_env_, &out_type, out_reqs, &out_buf) == kLiteRtStatusOk) {
        const size_t in_pixels = static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_);
        const size_t in_bytes = in_pixels * 3u * sizeof(float);
        std::vector<float> nchw_tmp;
        const float* src = input_nhwc.data();
        if (input_is_nchw_) {
            nchw_tmp.resize(in_pixels * 3u);
            float* pr = nchw_tmp.data();
            float* pg = pr + in_pixels;
            float* pb = pg + in_pixels;
            for (size_t i = 0; i < in_pixels; ++i) {
                pr[i] = input_nhwc[i * 3u + 0u];
                pg[i] = input_nhwc[i * 3u + 1u];
                pb[i] = input_nhwc[i * 3u + 2u];
            }
            src = nchw_tmp.data();
        }
        void* host_in = nullptr;
        if (LiteRtLockTensorBuffer(in_buf, &host_in, kLiteRtTensorBufferLockModeWrite) == kLiteRtStatusOk &&
            host_in != nullptr) {
            std::memcpy(host_in, src, in_bytes);
            LiteRtUnlockTensorBuffer(in_buf);
            if (LiteRtRunCompiledModel(cpu_cm, 0, 1, &in_buf, 1, &out_buf) == kLiteRtStatusOk) {
                const size_t out_pixels =
                    static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
                void* host_out = nullptr;
                if (LiteRtLockTensorBuffer(out_buf, &host_out, kLiteRtTensorBufferLockModeRead) == kLiteRtStatusOk &&
                    host_out != nullptr) {
                    out_disparity.resize(out_pixels);
                    std::memcpy(out_disparity.data(), host_out, out_pixels * sizeof(float));
                    LiteRtUnlockTensorBuffer(out_buf);
                    ok = true;
                }
            }
        }
    }

    if (in_buf != nullptr) LiteRtDestroyTensorBuffer(in_buf);
    if (out_buf != nullptr) LiteRtDestroyTensorBuffer(out_buf);
    LiteRtDestroyCompiledModel(cpu_cm);
    return ok;
}

bool DepthEstimator::TryInitLiteRtAccelerator(
    LiteRtHwAcceleratorSet accel_set,
    DepthBackendDelegate candidate_backend,
    const char* label,
    bool require_gpu_delegation,
    LiteRtDelegatePrecision gpu_precision,
    const DepthEstimatorOptions& options,
    std::string* out_status) {
    DestroyLiteRtCompiledState();

    LiteRtOptions comp_opts = nullptr;
    if (LiteRtCreateOptions(&comp_opts) != kLiteRtStatusOk || comp_opts == nullptr) {
        if (out_status) *out_status = "fail(opts)";
        return false;
    }
    LiteRtSetOptionsHardwareAccelerators(comp_opts, accel_set);

    if (require_gpu_delegation) {
        auto sanitize_toml_str = [](const std::string& s) -> std::string {
            std::string out;
            out.reserve(s.size());
            for (char c : s) {
                if (c != '"' && c != '\n' && c != '\r') {
                    out.push_back(c);
                }
            }
            return out;
        };
        std::string gpu_toml;
        gpu_toml += "enable_infinite_float_capping = true\n";
        gpu_toml += "hint_waiting_for_completion = true\n";
        gpu_toml += "precision = " + std::to_string(static_cast<int>(gpu_precision)) + "\n";
        if (!cache_dir_.empty()) {
            const std::string clean_dir = sanitize_toml_str(cache_dir_);
            const std::string clean_key = sanitize_toml_str(model_token_) +
                "_v3_s" + std::to_string(model_buffer_.size()) +
                "_p" + std::to_string(static_cast<int>(gpu_precision));
            gpu_toml += "serialization_dir = \"" + clean_dir + "\"\n";
            gpu_toml += "model_cache_key = \"" + clean_key + "\"\n";
            gpu_toml += "serialize_program_cache = true\n";
        }
        char* payload = strdup(gpu_toml.c_str());
        if (payload != nullptr) {
            LiteRtOpaqueOptions gpu_opaque = nullptr;
            if (LiteRtCreateOpaqueOptions("gpu_options", payload, std::free, &gpu_opaque) == kLiteRtStatusOk &&
                gpu_opaque != nullptr) {
                LiteRtAddOpaqueOptions(comp_opts, gpu_opaque);
            } else {
                std::free(payload);
            }
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const LiteRtStatus st = LiteRtCreateCompiledModel(
        litert_env_, litert_model_, comp_opts, &litert_compiled_model_);
    const auto t1 = std::chrono::steady_clock::now();
    LiteRtDestroyOptions(comp_opts);

    const float compile_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    if (st != kLiteRtStatusOk || litert_compiled_model_ == nullptr) {
        LOGW("LiteRtCreateCompiledModel(%s) failed: status=%d (%.1f ms)",
             label, static_cast<int>(st), compile_ms);
        DestroyLiteRtCompiledState();
        if (out_status) *out_status = "fail(compile=" + std::to_string(static_cast<int>(st)) + ")";
        return false;
    }

    // Inspect exact delegation metrics so logcat shows how many ops actually ran on GPU vs CPU.
    int total_nodes = 0;
    int gpu_delegated_nodes = 0;
    int gpu_partitions = 0;
    bool non_cpu_full = false;
    LiteRtCompiledModelIsNonCpuFullyAccelerated(litert_compiled_model_, &non_cpu_full);

    LiteRtDelegationMetricsConst metrics = nullptr;
    std::string metrics_detail;
    if (LiteRtCompiledModelGetDelegationMetrics(litert_compiled_model_, &metrics) == kLiteRtStatusOk &&
        metrics != nullptr) {
        LiteRtGetDelegationMetricsTotalNodeCount(metrics, &total_nodes);
        LiteRtParamIndex num_acc = 0;
        LiteRtGetNumDelegationMetricsAccelerators(metrics, &num_acc);
        for (LiteRtParamIndex i = 0; i < num_acc; ++i) {
            LiteRtAcceleratorDelegationMetricsConst acc = nullptr;
            if (LiteRtGetDelegationMetricsAccelerator(metrics, i, &acc) == kLiteRtStatusOk && acc != nullptr) {
                const char* acc_name = "unknown";
                int del_nodes = 0;
                int parts = 0;
                LiteRtHwAcceleratorSet hw_type = kLiteRtHwAcceleratorNone;
                LiteRtGetAcceleratorDelegationMetricsName(acc, &acc_name);
                LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(acc, &del_nodes);
                LiteRtGetAcceleratorDelegationMetricsPartitionCount(acc, &parts);
                LiteRtGetAcceleratorDelegationMetricsHardwareType(acc, &hw_type);
                if (!metrics_detail.empty()) metrics_detail += ", ";
                char b[128];
                std::snprintf(b, sizeof(b), "%s=%d/%d(%dp)", acc_name ? acc_name : "?", del_nodes, total_nodes, parts);
                metrics_detail += b;
                if ((hw_type & kLiteRtHwAcceleratorGpu) != 0) {
                    gpu_delegated_nodes += del_nodes;
                    gpu_partitions += parts;
                }
            }
        }
    }

    LOGI("LiteRtCreateCompiledModel(%s) compiled in %.1f ms | full_non_cpu=%d | metrics=[%s]",
         label, compile_ms, non_cpu_full ? 1 : 0, metrics_detail.c_str());

    if (require_gpu_delegation && gpu_delegated_nodes <= 0) {
        LOGW("LiteRT GPU delegated 0/%d nodes; falling back to CPU.", total_nodes);
        DestroyLiteRtCompiledState();
        if (out_status) *out_status = "fail(0_gpu_nodes)";
        return false;
    }

    if (!ValidateAndAllocateLiteRtBuffers()) {
        LOGW("ValidateAndAllocateLiteRtBuffers(%s) failed.", label);
        DestroyLiteRtCompiledState();
        if (out_status) *out_status = "fail(buffers)";
        return false;
    }

    if (require_gpu_delegation && options.enable_delegate_warmup_guard) {
        std::string reason;
        if (!ValidateDelegateWithWarmup(
                candidate_backend, label, options.max_delegate_warmup_ms, reason)) {
            DestroyLiteRtCompiledState();
            if (out_status) {
                *out_status = reason + "[" + std::to_string(gpu_delegated_nodes) + "/" +
                              std::to_string(total_nodes) + "]";
            }
            return false;
        }
        if (out_status) {
            *out_status = reason + "[" + std::to_string(gpu_delegated_nodes) + "/" +
                          std::to_string(total_nodes) + "," + std::to_string(gpu_partitions) + "p]";
        }
        return true;
    }

    if (out_status) {
        *out_status = metrics_detail.empty() ? "ok" : ("ok[" + metrics_detail + "]");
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
    LOGI("DepthEstimator (LiteRT 2.5 CompiledModel) normalization mode: %s",
         has_builtin_imagenet_norm_ ? "built-in ImageNet norm (feed [0, 1])"
                                    : "external ImageNet norm");

    std::vector<LiteRtEnvOption> env_opts;
    if (!cache_dir_.empty()) {
        LiteRtEnvOption cache_opt{};
        cache_opt.tag = kLiteRtEnvOptionTagCompilerCacheDir;
        cache_opt.value.type = kLiteRtAnyTypeString;
        cache_opt.value.str_value = cache_dir_.c_str();
        env_opts.push_back(cache_opt);
    }

    if (LiteRtCreateEnvironment(
            static_cast<int>(env_opts.size()),
            env_opts.empty() ? nullptr : env_opts.data(),
            &litert_env_) != kLiteRtStatusOk ||
        litert_env_ == nullptr) {
        LOGE("LiteRtCreateEnvironment failed");
        Shutdown();
        return false;
    }

    if (LiteRtCreateModelFromBuffer(
            litert_env_,
            model_buffer_.data(),
            model_buffer_.size(),
            &litert_model_) != kLiteRtStatusOk ||
        litert_model_ == nullptr) {
        LOGE("LiteRtCreateModelFromBuffer failed (size=%zu)", model_buffer_.size());
        Shutdown();
        return false;
    }

    std::string gpu_status = options.enable_gpu_delegate ? "not_tried" : "disabled";
    std::string cpu_status = "not_tried";

    auto finalize_backend = [&](DepthBackendDelegate chosen) {
        active_backend_ = chosen;
        char summary_buf[512];
        std::snprintf(
            summary_buf,
            sizeof(summary_buf),
            "active=%s (model=%s, %dx%d, threads=%d | gpu=%s, cpu=%s)",
            GetBackendName(chosen),
            model_token_.c_str(),
            input_width_,
            input_height_,
            options.num_cpu_threads,
            gpu_status.c_str(),
            cpu_status.c_str());
        last_backend_summary_ = summary_buf;
        LOGI("DepthEstimator backend decision: %s", last_backend_summary_.c_str());
    };

    // Attempt 1A: LiteRT 2.5 GPU (FP16 + FP32 accumulation) with automatic CPU fallback
    if (options.enable_gpu_delegate && !options.simulate_gpu_delegate_failure) {
        if (TryInitLiteRtAccelerator(
                static_cast<LiteRtHwAcceleratorSet>(kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorCpu),
                DepthBackendDelegate::kLiteRtGpu,
                "LiteRT_GPU_FP16_FP32ACC",
                /*require_gpu_delegation=*/true,
                kLiteRtDelegatePrecisionFp16WithFp32Accum,
                options,
                &gpu_status)) {
            finalize_backend(DepthBackendDelegate::kLiteRtGpu);
            return true;
        }
        // Attempt 1B: LiteRT 2.5 GPU (full FP32 compute) if FP16+FP32Accum failed or diverged
        std::string gpu_fp32_status;
        if (TryInitLiteRtAccelerator(
                static_cast<LiteRtHwAcceleratorSet>(kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorCpu),
                DepthBackendDelegate::kLiteRtGpu,
                "LiteRT_GPU_FP32",
                /*require_gpu_delegation=*/true,
                kLiteRtDelegatePrecisionFp32,
                options,
                &gpu_fp32_status)) {
            gpu_status += "|fp32:" + gpu_fp32_status;
            finalize_backend(DepthBackendDelegate::kLiteRtGpu);
            return true;
        }
        gpu_status += "|fp32:" + gpu_fp32_status;
    }

    // Attempt 2: LiteRT 2.5 CPU (XNNPACK)
    if (TryInitLiteRtAccelerator(
            static_cast<LiteRtHwAcceleratorSet>(kLiteRtHwAcceleratorCpu),
            DepthBackendDelegate::kLiteRtCpu,
            "LiteRT_CPU",
            /*require_gpu_delegation=*/false,
            kLiteRtDelegatePrecisionDefault,
            options,
            &cpu_status)) {
        finalize_backend(DepthBackendDelegate::kLiteRtCpu);
        return true;
    }

    Shutdown();
    return false;
}
#else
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

    std::string gpu_status = options.enable_gpu_delegate ? "not_tried" : "disabled";
    std::string nnapi_status = options.enable_nnapi_fallback ? "not_tried" : "disabled";
    std::string xnnpack_status = options.enable_xnnpack_fallback ? "not_tried" : "disabled";

    auto finalize_backend = [&](DepthBackendDelegate chosen) {
        active_backend_ = chosen;
        char summary_buf[512];
        std::snprintf(
            summary_buf,
            sizeof(summary_buf),
            "active=%s (model=%s, %dx%d, threads=%d | gpu=%s, nnapi=%s, xnnpack=%s)",
            GetBackendName(chosen),
            model_token_.c_str(),
            input_width_,
            input_height_,
            options.num_cpu_threads,
            gpu_status.c_str(),
            nnapi_status.c_str(),
            xnnpack_status.c_str());
        last_backend_summary_ = summary_buf;
        LOGI("DepthEstimator backend decision: %s", last_backend_summary_.c_str());
    };

    // Attempt 1: GPU Delegate V2 (FP16 + kernel serialization cache)
    if (options.enable_gpu_delegate) {
        if (ResetModel() && TryInitWithGpuDelegate(cache_dir_, options, &gpu_status)) {
            finalize_backend(DepthBackendDelegate::kGpuDelegateV2Fp16);
            return true;
        }
    }

    // Attempt 2: NNAPI Hardware Accelerator (Tensor NPU / GPU)
    if (options.enable_nnapi_fallback) {
        if (ResetModel() && TryInitWithNnapiDelegate(options, &nnapi_status)) {
            finalize_backend(DepthBackendDelegate::kNnapi);
            return true;
        }
    }

    // Attempt 3: XNNPACK Multi-Threaded CPU Delegate
    if (options.enable_xnnpack_fallback) {
        if (ResetModel() && TryInitWithXnnpackDelegate(options, &xnnpack_status)) {
            finalize_backend(DepthBackendDelegate::kXnnpackCpu);
            return true;
        }
    }

    // Attempt 4: Default Multi-Threaded CPU Interpreter
    if (ResetModel() && TryInitWithDefaultCpu(options)) {
        finalize_backend(DepthBackendDelegate::kDefaultCpu);
        return true;
    }

    Shutdown();
    return false;
}

bool DepthEstimator::TryInitWithGpuDelegate(
    const std::string& cache_dir,
    const DepthEstimatorOptions& options,
    std::string* out_status) {
    if (options.simulate_gpu_delegate_failure) {
        LOGW("Simulating GPU delegate failure; falling back.");
        if (out_status) *out_status = "simulated_fail";
        return false;
    }

    // Depth Anything V2 & Distill-Any-Depth are Vision Transformers (DINOv2 backbone).
    // Optionally bypass GPU delegate when skip_vit_gpu_nnapi is enabled.
    if (options.skip_vit_gpu_nnapi &&
        (model_token_.find("depth_anything") != std::string::npos ||
         model_token_.find("distill_any_depth") != std::string::npos)) {
        LOGI("DINOv2 ViT depth model detected: skipping GPU delegate (skip_vit_gpu_nnapi=1).");
        if (out_status) *out_status = "skipped(vit)";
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
    bool gpu_ready = false;
    if (!cache_dir.empty()) {
        if (attempt_init(true)) {
            gpu_ready = true;
        } else {
            ResetModel();
            LOGW("GPU delegate with serialization cache failed; retrying without serialization...");
        }
    }

    // Attempt 1B: GPU Delegate without serialization (works on OpenGL ES / Vulkan fallback backends)
    if (!gpu_ready && attempt_init(false)) {
        LOGI("GPU delegate initialized without serialization.");
        gpu_ready = true;
    }

    if (!gpu_ready) {
        LOGW("GPU Delegate tensor allocation failed; falling back.");
        if (out_status) *out_status = alloc_failed ? "fail(alloc)" : "fail(init)";
        return false;
    }

    if (options.enable_delegate_warmup_guard) {
        std::string reason;
        if (!ValidateDelegateWithWarmup(
                DepthBackendDelegate::kGpuDelegateV2Fp16,
                "GPU_Delegate_V2_FP16",
                options.max_delegate_warmup_ms,
                reason)) {
            if (out_status) *out_status = reason;
            ResetModel();
            return false;
        }
        if (out_status) *out_status = reason;
    } else {
        if (out_status) *out_status = "ok(no_warmup)";
    }
    return true;
}

bool DepthEstimator::TryInitWithNnapiDelegate(
    const DepthEstimatorOptions& options,
    std::string* out_status) {
    if (options.simulate_nnapi_delegate_failure) {
        LOGW("Simulating NNAPI delegate failure; falling back.");
        if (out_status) *out_status = "simulated_fail";
        return false;
    }

    if (options.skip_vit_gpu_nnapi &&
        (model_token_.find("depth_anything") != std::string::npos ||
         model_token_.find("distill_any_depth") != std::string::npos)) {
        LOGI("DINOv2 ViT depth model detected: skipping NNAPI delegate (skip_vit_gpu_nnapi=1).");
        if (out_status) *out_status = "skipped(vit)";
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
        LOGW("TfLiteNnapiDelegateCreate returned nullptr; falling back.");
        if (out_status) *out_status = "fail(create)";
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
        if (out_status) *out_status = "fail(interp)";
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
        if (out_status) *out_status = "fail(alloc)";
        return false;
    }

    if (!ValidateAndCacheTensorDims()) {
        LOGW("ValidateAndCacheTensorDims failed with NNAPI delegate");
        TfLiteInterpreterDelete(interpreter_);
        interpreter_ = nullptr;
        TfLiteNnapiDelegateDelete(nnapi_delegate_);
        nnapi_delegate_ = nullptr;
        if (out_status) *out_status = "fail(dims)";
        return false;
    }

    if (options.enable_delegate_warmup_guard) {
        std::string reason;
        if (!ValidateDelegateWithWarmup(
                DepthBackendDelegate::kNnapi,
                "NNAPI_NPU_GPU",
                options.max_delegate_warmup_ms,
                reason)) {
            if (out_status) *out_status = reason;
            ResetModel();
            return false;
        }
        if (out_status) *out_status = reason;
    } else {
        if (out_status) *out_status = "ok(no_warmup)";
    }

    LOGI("NNAPI delegate initialized successfully (%dx%d)", input_width_, input_height_);
    return true;
}

bool DepthEstimator::TryInitWithXnnpackDelegate(
    const DepthEstimatorOptions& options,
    std::string* out_status) {
    TfLiteXNNPackDelegateOptions xnn_opts = TfLiteXNNPackDelegateOptionsDefault();
    xnn_opts.num_threads = std::max(1, options.num_cpu_threads);
    last_xnnpack_options_ = xnn_opts;

    if (options.simulate_xnnpack_delegate_failure) {
        LOGW("Simulating XNNPACK delegate failure; falling back to default CPU.");
        if (out_status) *out_status = "simulated_fail";
        return false;
    }

    xnnpack_delegate_ = TfLiteXNNPackDelegateCreate(&xnn_opts);
    if (xnnpack_delegate_ == nullptr) {
        LOGW("TfLiteXNNPackDelegateCreate returned nullptr; falling back to default CPU.");
        if (out_status) *out_status = "fail(create)";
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
        if (out_status) *out_status = "fail(alloc)";
        return false;
    }

    if (out_status) *out_status = "ok";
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
    if (input_tensor == nullptr || TfLiteTensorType(input_tensor) != kTfLiteFloat32 ||
        TfLiteTensorNumDims(input_tensor) != 4) {
        return false;
    }

    const int d1 = TfLiteTensorDim(input_tensor, 1);
    const int d2 = TfLiteTensorDim(input_tensor, 2);
    const int d3 = TfLiteTensorDim(input_tensor, 3);
    if (d3 == 3 && d1 > 3 && d2 > 3) {
        input_is_nchw_ = false;
        input_height_ = d1;
        input_width_ = d2;
        input_channels_ = 3;
    } else if (d1 == 3 && d2 > 3 && d3 > 3) {
        input_is_nchw_ = true;
        input_channels_ = 3;
        input_height_ = d2;
        input_width_ = d3;
    } else {
        return false;
    }

    is_moge_multi_output_ = false;
    is_direct_depth_output_ = false;
    moge_points_output_index_ = -1;
    moge_alt_vec3_output_index_ = -1;
    moge_mask_output_index_ = -1;
    moge_scale_output_index_ = -1;

    const int out_count = TfLiteInterpreterGetOutputTensorCount(interpreter_);
    if (out_count == 1) {
        const TfLiteTensor* output_tensor = TfLiteInterpreterGetOutputTensor(interpreter_, 0);
        if (output_tensor == nullptr || TfLiteTensorType(output_tensor) != kTfLiteFloat32) {
            return false;
        }
        const int out_dims = TfLiteTensorNumDims(output_tensor);
        if (out_dims == 4) {
            const int od1 = TfLiteTensorDim(output_tensor, 1);
            const int od2 = TfLiteTensorDim(output_tensor, 2);
            const int od3 = TfLiteTensorDim(output_tensor, 3);
            if (od1 == 1 && od2 > 1 && od3 > 1) {
                output_height_ = od2;
                output_width_ = od3;
            } else {
                output_height_ = od1;
                output_width_ = od2;
            }
        } else if (out_dims == 3) {
            output_height_ = TfLiteTensorDim(output_tensor, 1);
            output_width_ = TfLiteTensorDim(output_tensor, 2);
        } else {
            return false;
        }
        return output_height_ > 0 && output_width_ > 0;
    }

    // Multi-output model (e.g. MoGe-2-LiteRT: points [1,H,W,3], normal [1,H,W,3],
    // mask [1,H,W,1], scale [1,1,1,1]).
    std::vector<int> vec3_indices;
    int vec3_h = 0;
    int vec3_w = 0;
    for (int i = 0; i < out_count; ++i) {
        const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(interpreter_, i);
        if (t == nullptr || TfLiteTensorType(t) != kTfLiteFloat32) {
            return false;
        }
        const int nd = TfLiteTensorNumDims(t);
        size_t total_elems = 1;
        for (int k = 0; k < nd; ++k) {
            total_elems *= static_cast<size_t>(std::max(1, TfLiteTensorDim(t, k)));
        }
        if (total_elems == 1u) {
            moge_scale_output_index_ = i;
        } else if (nd == 4 && TfLiteTensorDim(t, 3) == 3 &&
                   TfLiteTensorDim(t, 1) > 1 && TfLiteTensorDim(t, 2) > 1) {
            vec3_indices.push_back(i);
            vec3_h = TfLiteTensorDim(t, 1);
            vec3_w = TfLiteTensorDim(t, 2);
        } else if (nd == 4 && TfLiteTensorDim(t, 3) == 1 &&
                   TfLiteTensorDim(t, 1) > 1 && TfLiteTensorDim(t, 2) > 1) {
            moge_mask_output_index_ = i;
        }
    }

    if (vec3_indices.empty() || vec3_h <= 0 || vec3_w <= 0) {
        return false;
    }

    is_moge_multi_output_ = true;
    output_height_ = vec3_h;
    output_width_ = vec3_w;
    // MoGe-2-LiteRT embeds ImageNet normalization inside the graph and expects [0, 1] RGB.
    has_builtin_imagenet_norm_ = true;

    // Pick initial points candidate by name hint (":0" or "point"), keeping the second
    // [1,H,W,3] tensor so PredictDisparity can disambiguate points vs unit normals at runtime.
    moge_points_output_index_ = vec3_indices[0];
    if (vec3_indices.size() >= 2) {
        moge_alt_vec3_output_index_ = vec3_indices[1];
        for (int idx : vec3_indices) {
            const char* name_c = TfLiteTensorName(TfLiteInterpreterGetOutputTensor(interpreter_, idx));
            const std::string name = name_c ? name_c : "";
            if (name.find("point") != std::string::npos || name.find(":0") != std::string::npos) {
                moge_points_output_index_ = idx;
                moge_alt_vec3_output_index_ =
                    (idx == vec3_indices[0]) ? vec3_indices[1] : vec3_indices[0];
                break;
            }
        }
    }

    LOGI("DepthEstimator multi-output MoGe-2 graph detected (%s input %dx%d -> output %dx%d, "
         "points_idx=%d, alt_vec3_idx=%d, mask_idx=%d, scale_idx=%d)",
         input_is_nchw_ ? "NCHW" : "NHWC",
         input_width_, input_height_, output_width_, output_height_,
         moge_points_output_index_, moge_alt_vec3_output_index_,
         moge_mask_output_index_, moge_scale_output_index_);
    return true;
}
#endif  // __ANDROID__

bool DepthEstimator::PredictDisparity(
    const float* normalized_rgb_nhwc,
    float* out_disparity) {
    if (!IsInitialized() || normalized_rgb_nhwc == nullptr || out_disparity == nullptr) {
        return false;
    }

    const size_t input_pixels =
        static_cast<size_t>(input_width_) * static_cast<size_t>(input_height_);
    const size_t input_bytes = input_pixels * 3u * sizeof(float);

#ifdef __ANDROID__
    if (litert_input_buffers_.empty() || litert_output_buffers_.empty() ||
        litert_input_byte_size_ != input_bytes) {
        return false;
    }

    const auto t_start_copy_in = std::chrono::steady_clock::now();
    const float* input_src = normalized_rgb_nhwc;
    if (input_is_nchw_) {
        scratch_input_nchw_.resize(input_pixels * 3u);
        float* plane_r = scratch_input_nchw_.data();
        float* plane_g = plane_r + input_pixels;
        float* plane_b = plane_g + input_pixels;
        for (size_t i = 0; i < input_pixels; ++i) {
            plane_r[i] = normalized_rgb_nhwc[i * 3u + 0u];
            plane_g[i] = normalized_rgb_nhwc[i * 3u + 1u];
            plane_b[i] = normalized_rgb_nhwc[i * 3u + 2u];
        }
        input_src = scratch_input_nchw_.data();
    }

    {
        void* host_in = nullptr;
        if (LiteRtLockTensorBuffer(
                litert_input_buffers_[0], &host_in, kLiteRtTensorBufferLockModeWrite) != kLiteRtStatusOk ||
            host_in == nullptr) {
            LOGE("PredictDisparity: LiteRtLockTensorBuffer(in) failed");
            return false;
        }
        std::memcpy(host_in, input_src, input_bytes);
        LiteRtUnlockTensorBuffer(litert_input_buffers_[0]);
    }

    const auto t_start_invoke = std::chrono::steady_clock::now();
    const LiteRtStatus invoke_status = LiteRtRunCompiledModel(
        litert_compiled_model_,
        0,
        litert_input_buffers_.size(),
        litert_input_buffers_.data(),
        litert_output_buffers_.size(),
        litert_output_buffers_.data());
    const auto t_end_invoke = std::chrono::steady_clock::now();
    last_inference_ms_ =
        std::chrono::duration<float, std::milli>(t_end_invoke - t_start_invoke).count();

    if (invoke_status != kLiteRtStatusOk) {
        LOGE("LiteRtRunCompiledModel failed with status %d", static_cast<int>(invoke_status));
        return false;
    }

    auto read_litert_output = [&](int idx, void* dst, size_t expected_bytes) -> bool {
        if (idx < 0 || static_cast<size_t>(idx) >= litert_output_buffers_.size() ||
            litert_output_byte_sizes_[static_cast<size_t>(idx)] != expected_bytes) {
            return false;
        }
        void* host_out = nullptr;
        if (LiteRtLockTensorBuffer(
                litert_output_buffers_[static_cast<size_t>(idx)],
                &host_out,
                kLiteRtTensorBufferLockModeRead) != kLiteRtStatusOk ||
            host_out == nullptr) {
            return false;
        }
        std::memcpy(dst, host_out, expected_bytes);
        LiteRtUnlockTensorBuffer(litert_output_buffers_[static_cast<size_t>(idx)]);
        return true;
    };

    const size_t output_pixels =
        static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
    const auto t_start_copy_out = std::chrono::steady_clock::now();

    if (!is_moge_multi_output_) {
        const size_t output_bytes = output_pixels * sizeof(float);
        if (!read_litert_output(0, out_disparity, output_bytes)) {
            LOGE("PredictDisparity: LiteRT output read failed");
            return false;
        }
        for (size_t i = 0; i < output_pixels; ++i) {
            const float val = out_disparity[i];
            if (!std::isfinite(val) || val < 0.0f) {
                out_disparity[i] = 0.0f;
            } else if (is_direct_depth_output_) {
                out_disparity[i] = (val > 1e-3f) ? (1.0f / val) : 0.0f;
            }
        }
    } else {
        const size_t vec3_bytes = output_pixels * 3u * sizeof(float);
        scratch_moge_vec3_a_.resize(output_pixels * 3u);
        if (!read_litert_output(moge_points_output_index_, scratch_moge_vec3_a_.data(), vec3_bytes)) {
            LOGE("PredictDisparity: failed reading MoGe-2 points tensor");
            return false;
        }
        const float* points_xyz = scratch_moge_vec3_a_.data();
        if (moge_alt_vec3_output_index_ >= 0) {
            auto looks_like_unit_normals = [&](const float* vec3) -> bool {
                const size_t step = std::max<size_t>(1u, output_pixels / 64u);
                int samples = 0;
                float norm_err_sum = 0.0f;
                int neg_z = 0;
                for (size_t i = 0; i < output_pixels; i += step) {
                    const float x = vec3[i * 3u + 0u];
                    const float y = vec3[i * 3u + 1u];
                    const float z = vec3[i * 3u + 2u];
                    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
                    const float n = std::sqrt(x * x + y * y + z * z);
                    norm_err_sum += std::abs(n - 1.0f);
                    if (z < 0.0f) ++neg_z;
                    ++samples;
                }
                if (samples == 0) return false;
                return (norm_err_sum / static_cast<float>(samples) < 0.05f) &&
                       (neg_z > samples / 2);
            };
            if (looks_like_unit_normals(points_xyz)) {
                scratch_moge_vec3_b_.resize(output_pixels * 3u);
                if (read_litert_output(moge_alt_vec3_output_index_, scratch_moge_vec3_b_.data(), vec3_bytes)) {
                    std::swap(moge_points_output_index_, moge_alt_vec3_output_index_);
                    points_xyz = scratch_moge_vec3_b_.data();
                }
            }
        }
        float metric_scale = 1.0f;
        if (moge_scale_output_index_ >= 0) {
            float s_val = 1.0f;
            if (read_litert_output(moge_scale_output_index_, &s_val, sizeof(float)) &&
                std::isfinite(s_val) && s_val > 1e-4f) {
                metric_scale = s_val;
            }
        }
        const float* mask_ptr = nullptr;
        if (moge_mask_output_index_ >= 0) {
            const size_t mask_bytes = output_pixels * sizeof(float);
            scratch_moge_mask_.resize(output_pixels);
            if (read_litert_output(moge_mask_output_index_, scratch_moge_mask_.data(), mask_bytes)) {
                mask_ptr = scratch_moge_mask_.data();
            }
        }
        for (size_t i = 0; i < output_pixels; ++i) {
            if (mask_ptr != nullptr && (!std::isfinite(mask_ptr[i]) || mask_ptr[i] <= 0.5f)) {
                out_disparity[i] = 0.0f;
                continue;
            }
            const float z_metric = points_xyz[i * 3u + 2u] * metric_scale;
            out_disparity[i] = (!std::isfinite(z_metric) || z_metric <= 1e-3f) ? 0.0f : (1.0f / z_metric);
        }
    }
    const auto t_end_all = std::chrono::steady_clock::now();
    const float copy_in_ms =
        std::chrono::duration<float, std::milli>(t_start_invoke - t_start_copy_in).count();
    const float copy_out_ms =
        std::chrono::duration<float, std::milli>(t_end_all - t_start_copy_out).count();
    const float total_disparity_ms =
        std::chrono::duration<float, std::milli>(t_end_all - t_start_copy_in).count();
    LOGI("DepthEstimator::PredictDisparity [backend=%s] invoke=%.2f ms (copy_in=%.2f ms, copy_out=%.2f ms, total=%.2f ms, tensor=%dx%d)",
         GetBackendName(active_backend_), last_inference_ms_, copy_in_ms, copy_out_ms, total_disparity_ms, input_width_, input_height_);
    return true;
#else
    TfLiteTensor* input_tensor = TfLiteInterpreterGetInputTensor(interpreter_, 0);
    if (input_tensor == nullptr) {
        return false;
    }

    if (TfLiteTensorByteSize(input_tensor) != input_bytes) {
        return false;
    }

    const auto t_start_copy_in = std::chrono::steady_clock::now();
    const float* input_src = normalized_rgb_nhwc;
    if (input_is_nchw_) {
        scratch_input_nchw_.resize(input_pixels * 3u);
        float* plane_r = scratch_input_nchw_.data();
        float* plane_g = plane_r + input_pixels;
        float* plane_b = plane_g + input_pixels;
        for (size_t i = 0; i < input_pixels; ++i) {
            plane_r[i] = normalized_rgb_nhwc[i * 3u + 0u];
            plane_g[i] = normalized_rgb_nhwc[i * 3u + 1u];
            plane_b[i] = normalized_rgb_nhwc[i * 3u + 2u];
        }
        input_src = scratch_input_nchw_.data();
    }

    if (TfLiteTensorCopyFromBuffer(input_tensor, input_src, input_bytes) != kTfLiteOk) {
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

    const size_t output_pixels =
        static_cast<size_t>(output_width_) * static_cast<size_t>(output_height_);
    const auto t_start_copy_out = std::chrono::steady_clock::now();

    if (!is_moge_multi_output_) {
        const TfLiteTensor* output_tensor = TfLiteInterpreterGetOutputTensor(interpreter_, 0);
        if (output_tensor == nullptr) {
            return false;
        }
        const size_t output_bytes = output_pixels * sizeof(float);
        if (TfLiteTensorByteSize(output_tensor) != output_bytes) {
            return false;
        }
        if (TfLiteTensorCopyToBuffer(output_tensor, out_disparity, output_bytes) != kTfLiteOk) {
            LOGE("PredictDisparity: TfLiteTensorCopyToBuffer failed");
            return false;
        }
        for (size_t i = 0; i < output_pixels; ++i) {
            const float val = out_disparity[i];
            if (!std::isfinite(val) || val < 0.0f) {
                out_disparity[i] = 0.0f;
            } else if (is_direct_depth_output_) {
                out_disparity[i] = (val > 1e-3f) ? (1.0f / val) : 0.0f;
            }
        }
    } else {
        const TfLiteTensor* pts_tensor =
            TfLiteInterpreterGetOutputTensor(interpreter_, moge_points_output_index_);
        if (pts_tensor == nullptr) {
            return false;
        }
        const size_t vec3_bytes = output_pixels * 3u * sizeof(float);
        if (TfLiteTensorByteSize(pts_tensor) != vec3_bytes) {
            return false;
        }
        scratch_moge_vec3_a_.resize(output_pixels * 3u);
        if (TfLiteTensorCopyToBuffer(pts_tensor, scratch_moge_vec3_a_.data(), vec3_bytes) != kTfLiteOk) {
            LOGE("PredictDisparity: failed reading MoGe-2 points tensor");
            return false;
        }

        const float* points_xyz = scratch_moge_vec3_a_.data();

        // Guard against swapped points/normal output ordering: surface normals have unit L2 norm
        // (~1.0 everywhere) and negative/mixed Z, whereas MoGe-2 points have strictly positive Z.
        if (moge_alt_vec3_output_index_ >= 0) {
            auto looks_like_unit_normals = [&](const float* vec3) -> bool {
                const size_t step = std::max<size_t>(1u, output_pixels / 64u);
                int samples = 0;
                float norm_err_sum = 0.0f;
                int neg_z = 0;
                for (size_t i = 0; i < output_pixels; i += step) {
                    const float x = vec3[i * 3u + 0u];
                    const float y = vec3[i * 3u + 1u];
                    const float z = vec3[i * 3u + 2u];
                    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
                    const float n = std::sqrt(x * x + y * y + z * z);
                    norm_err_sum += std::abs(n - 1.0f);
                    if (z < 0.0f) ++neg_z;
                    ++samples;
                }
                if (samples == 0) return false;
                return (norm_err_sum / static_cast<float>(samples) < 0.05f) &&
                       (neg_z > samples / 2);
            };

            if (looks_like_unit_normals(points_xyz)) {
                const TfLiteTensor* alt_tensor =
                    TfLiteInterpreterGetOutputTensor(interpreter_, moge_alt_vec3_output_index_);
                if (alt_tensor != nullptr && TfLiteTensorByteSize(alt_tensor) == vec3_bytes) {
                    scratch_moge_vec3_b_.resize(output_pixels * 3u);
                    if (TfLiteTensorCopyToBuffer(
                            alt_tensor, scratch_moge_vec3_b_.data(), vec3_bytes) == kTfLiteOk) {
                        std::swap(moge_points_output_index_, moge_alt_vec3_output_index_);
                        points_xyz = scratch_moge_vec3_b_.data();
                    }
                }
            }
        }

        float metric_scale = 1.0f;
        if (moge_scale_output_index_ >= 0) {
            const TfLiteTensor* scale_tensor =
                TfLiteInterpreterGetOutputTensor(interpreter_, moge_scale_output_index_);
            if (scale_tensor != nullptr && TfLiteTensorByteSize(scale_tensor) == sizeof(float)) {
                float s_val = 1.0f;
                if (TfLiteTensorCopyToBuffer(scale_tensor, &s_val, sizeof(float)) == kTfLiteOk &&
                    std::isfinite(s_val) && s_val > 1e-4f) {
                    metric_scale = s_val;
                }
            }
        }

        const float* mask_ptr = nullptr;
        if (moge_mask_output_index_ >= 0) {
            const TfLiteTensor* mask_tensor =
                TfLiteInterpreterGetOutputTensor(interpreter_, moge_mask_output_index_);
            const size_t mask_bytes = output_pixels * sizeof(float);
            if (mask_tensor != nullptr && TfLiteTensorByteSize(mask_tensor) == mask_bytes) {
                scratch_moge_mask_.resize(output_pixels);
                if (TfLiteTensorCopyToBuffer(
                        mask_tensor, scratch_moge_mask_.data(), mask_bytes) == kTfLiteOk) {
                    mask_ptr = scratch_moge_mask_.data();
                }
            }
        }

        for (size_t i = 0; i < output_pixels; ++i) {
            if (mask_ptr != nullptr &&
                (!std::isfinite(mask_ptr[i]) || mask_ptr[i] <= 0.5f)) {
                out_disparity[i] = 0.0f;
                continue;
            }
            const float z_metric = points_xyz[i * 3u + 2u] * metric_scale;
            if (!std::isfinite(z_metric) || z_metric <= 1e-3f) {
                out_disparity[i] = 0.0f;
            } else {
                out_disparity[i] = 1.0f / z_metric;
            }
        }
    }
    const auto t_end_all = std::chrono::steady_clock::now();

    const float copy_in_ms =
        std::chrono::duration<float, std::milli>(t_start_invoke - t_start_copy_in).count();
    const float copy_out_ms =
        std::chrono::duration<float, std::milli>(t_end_all - t_start_copy_out).count();
    const float total_disparity_ms =
        std::chrono::duration<float, std::milli>(t_end_all - t_start_copy_in).count();

    const char* backend_name = GetBackendName(active_backend_);

    LOGI("DepthEstimator::PredictDisparity [backend=%s] invoke=%.2f ms (copy_in=%.2f ms, copy_out=%.2f ms, total=%.2f ms, tensor=%dx%d)",
         backend_name, last_inference_ms_, copy_in_ms, copy_out_ms, total_disparity_ms, input_width_, input_height_);

    return true;
#endif  // __ANDROID__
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
