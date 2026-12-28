#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pocketscan {

enum class TfliteFlatBufferTensorType {
    kNoType = 0,
    kFloat32 = 1,
    kFloat16 = 2,
    kInt32 = 3,
    kUInt8 = 4,
    kInt64 = 5,
    kInt16 = 6,
    kInt8 = 7,
};

struct TfliteFlatBufferTensorDesc {
    std::string name;
    std::vector<int32_t> dims;
    TfliteFlatBufferTensorType type = TfliteFlatBufferTensorType::kFloat32;
};

/**
 * Inspects a TFLite FlatBuffer ('TFL3') model graph to detect whether
 * SubGraph 0 already applies ImageNet mean/std normalization internally on
 * [0, 1] RGB inputs (e.g. SUB([0.485,0.456,0.406]) + MUL(1/[0.229,0.224,0.225])).
 */
bool DetectBuiltinImageNetNormalization(const uint8_t* data, size_t size);

/**
 * Parses SubGraph 0 input and output tensor descriptors from a TFLite ('TFL3')
 * FlatBuffer model.
 */
bool ParseTfliteFlatBufferSubgraph0(
    const uint8_t* data,
    size_t size,
    std::vector<TfliteFlatBufferTensorDesc>& out_inputs,
    std::vector<TfliteFlatBufferTensorDesc>& out_outputs);

}  // namespace pocketscan
