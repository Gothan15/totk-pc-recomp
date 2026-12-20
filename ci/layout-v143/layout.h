// Module layout chosen by recomp/layout.py. Generated; do not edit.
#pragma once

#define MOD_MAIN_BASE 0x7000000000ull
#define MOD_MAIN_SIZE 0x3adf000ull
#define MOD_SUBSDK0_BASE 0x7003c00000ull
#define MOD_SUBSDK0_SIZE 0x66c000ull
#define MOD_SDK_BASE 0x7004400000ull
#define MOD_SDK_SIZE 0xc55000ull

#define MOD_COUNT 3
#define MOD_LIST(X) X(main, MAIN) X(subsdk0, SUBSDK0) X(sdk, SDK)
