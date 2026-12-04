// Created by hanjunyi
#include <cstdint>
#include <cstdio>
using HANDLE = int;
void CSB_Write(HANDLE&, uint32_t, uint32_t) {}
uint32_t CSB_Read(HANDLE&, uint32_t) { return 1; }
int DDR_Write_bin(HANDLE&, const char*, uint64_t, uint64_t) { return 0; }
#include "../output/qwen36_scheme_a.h"
int main() {
    HANDLE device = 0;
    qwen36_gdn_projection::model_run(device);
    qwen36_full_attention_projection::model_run(device);
    qwen36_moe_gate_up::model_run(device);
    return 0;
}
