#pragma once
#include <cstdint>
struct sync_fence_info { uint64_t timestamp_ns; };
struct sync_file_info { int32_t status; uint32_t num_fences; sync_fence_info f; };
struct sync_file_info *sync_file_info(int32_t fd);
inline const struct sync_fence_info *sync_get_fence_info(const struct sync_file_info *i) { return &i->f; }
void sync_file_info_free(struct sync_file_info *);
