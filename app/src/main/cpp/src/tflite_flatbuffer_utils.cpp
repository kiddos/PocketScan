#include "tflite_flatbuffer_utils.h"

#include <array>
#include <cmath>
#include <cstring>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"

namespace pocketscan {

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

TfliteFlatBufferTensorType MapFlatBufferTensorType(uint8_t fb_type) {
    switch (fb_type) {
        case 0:
            return TfliteFlatBufferTensorType::kFloat32;
        case 1:
            return TfliteFlatBufferTensorType::kFloat16;
        case 2:
            return TfliteFlatBufferTensorType::kInt32;
        case 3:
            return TfliteFlatBufferTensorType::kUInt8;
        case 4:
            return TfliteFlatBufferTensorType::kInt64;
        case 7:
            return TfliteFlatBufferTensorType::kInt16;
        case 9:
            return TfliteFlatBufferTensorType::kInt8;
        default:
            return TfliteFlatBufferTensorType::kFloat32;
    }
}

}  // namespace

bool DetectBuiltinImageNetNormalization(const uint8_t* data, size_t size) {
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

    absl::flat_hash_set<int32_t> active_tensors;
    active_tensors.insert(input_indices[0]);
    absl::flat_hash_map<int32_t, std::array<float, 3>> resolved_const_vec3;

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

bool ParseTfliteFlatBufferSubgraph0(
    const uint8_t* data,
    size_t size,
    std::vector<TfliteFlatBufferTensorDesc>& out_inputs,
    std::vector<TfliteFlatBufferTensorDesc>& out_outputs) {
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

    auto read_tensor_desc = [&](int32_t idx, TfliteFlatBufferTensorDesc& desc) -> bool {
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
        TfliteFlatBufferTensorDesc d;
        if (!read_tensor_desc(idx, d)) {
            return false;
        }
        out_inputs.push_back(std::move(d));
    }

    out_outputs.clear();
    for (int32_t idx : output_indices) {
        TfliteFlatBufferTensorDesc d;
        if (!read_tensor_desc(idx, d)) {
            return false;
        }
        out_outputs.push_back(std::move(d));
    }
    return true;
}

}  // namespace pocketscan
