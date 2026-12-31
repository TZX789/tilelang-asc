/*!
 * \file tl/ascend/target_utils.h
 * \brief Ascend target attribute helpers.
 */

#ifndef TVM_TL_ASCEND_TARGET_UTILS_H_
#define TVM_TL_ASCEND_TARGET_UTILS_H_

#include <cstdint>
#include <cstdlib>
#include <string>

#include <tvm/runtime/data_type.h>
#include <tvm/target/target.h>

namespace tvm {
namespace tl {

constexpr int64_t kAscendUBMemoryBytes = 248 * 1024;
constexpr int64_t kAscendA6UBMemoryBytes = 385024;
constexpr int64_t kAscendSimtContextBytes = 32 * 1024;
constexpr int64_t kAscendL1MemoryBytes = 512 * 1024;
constexpr int64_t kAscendL0ABMemoryBytes = 64 * 1024;
constexpr int64_t kAscendL0CMemoryBytes = 256 * 1024;
constexpr int64_t kAscendSSMemoryBytes = 3 * 1024;

// A6 (Ascend 960DT / dav-9201, dav-9202) exposes 376 KiB of UB per AIV while
// dav-3510 (Ascend 950) provides 248 KiB. The NPU architecture is selected by
// ASCEND_NPU_ARCH, the same environment variable the bisheng wrapper reads.
inline bool IsAscendA6Arch() {
  const char *arch = std::getenv("ASCEND_NPU_ARCH");
  if (arch == nullptr)
    return false;
  std::string value(arch);
  return value == "dav-9201" || value == "dav-9202" ||
         value == "dav-920r1" || value == "dav-920r2";
}

inline int64_t GetAscendUBMemoryBytes() {
  return IsAscendA6Arch() ? kAscendA6UBMemoryBytes : kAscendUBMemoryBytes;
}

bool TargetIsAscend(Target target);
// Whether the target selects PTO codegen within the Ascend architecture
// ("ascend" kind + "pto" in target keys). Mirrors Python target_is_pto.
bool TargetIsPTO(Target target);
bool IsAscendVectorizableFP8(DataType dtype);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TARGET_UTILS_H_
