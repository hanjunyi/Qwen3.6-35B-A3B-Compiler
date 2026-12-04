// Created by hanjunyi
#include <cstdint>
using HANDLE = int;
void CSB_Write(HANDLE&, uint32_t, uint32_t) {}
uint32_t CSB_Read(HANDLE&, uint32_t) { return 1; }
#include "../generated/qwen36_scheme_a.h"
int main() {
    int nodes = 0;
    auto execute = [](void* p, int, const q36_schedule::Node&) { ++*static_cast<int*>(p); };
    q36_schedule::model(&nodes, execute);
    return nodes == 0;
}
