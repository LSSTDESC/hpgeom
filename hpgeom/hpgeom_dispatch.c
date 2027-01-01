/*
 *  Copyright (C) 2022 LSST DESC
 *  Author: Eli Rykoff
 *
 *  This program is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program; if not, write to the Free Software
 *  Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA
 */

/* Selection of the kernels in hpgeom_vectorized.c for the cpu. */

#include <stddef.h>
#include <string.h>

#if defined(HPG_X86_KERNELS) && defined(_MSC_VER)
#include <intrin.h>
#endif

#include "hpgeom_vectorized.h"

extern const hpg_kernels hpg_kernels_baseline;
#ifdef HPG_X86_KERNELS
extern const hpg_kernels hpg_kernels_avx2;
extern const hpg_kernels hpg_kernels_avx512;
#endif

const hpg_kernels *hpg_active_kernels = &hpg_kernels_baseline;

#ifdef HPG_X86_KERNELS
/* The index of the fastest kernels that are supported by the cpu, and also by the operating
   system, which has to save the larger registers. */
#ifdef _MSC_VER
static int get_max_index(void) {
    int info[4]; /* eax, ebx, ecx, edx */
    __cpuid(info, 0);
    if (info[0] < 7) return 0;
    __cpuid(info, 1);
    const int osxsave_avx = (1 << 27) | (1 << 28);
    if ((info[2] & osxsave_avx) != osxsave_avx) return 0;
    unsigned long long saved = _xgetbv(0);
    __cpuidex(info, 7, 0);
    unsigned int ebx = (unsigned int)info[1];
    const unsigned int avx2 = 1u << 5;
    const unsigned int avx512 =
        (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31); /* f dq bw vl */
    if ((saved & 0x6) != 0x6 || !(ebx & avx2)) return 0;
    if ((saved & 0xe6) != 0xe6 || (ebx & avx512) != avx512) return 1;
    return 2;
}
#else
static int get_max_index(void) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2")) return 0;
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512dq") ||
        !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512bw"))
        return 1;
    return 2;
}
#endif
#endif

/* The supported kernels with this index, from slowest to fastest, or NULL. */
static const hpg_kernels *get_kernels(int index) {
    if (index == 0) return &hpg_kernels_baseline;
#ifdef HPG_X86_KERNELS
    if (index < 0 || index > get_max_index()) return NULL;
    if (index == 1) return &hpg_kernels_avx2;
    if (index == 2) return &hpg_kernels_avx512;
#endif
    return NULL;
}

const char *hpg_kernels_name(int index) {
    const hpg_kernels *kernels = get_kernels(index);
    return (kernels == NULL) ? NULL : kernels->name;
}

int hpg_select_kernels(const char *name) {
    const hpg_kernels *selected = NULL, *kernels;
    for (int i = 0; (kernels = get_kernels(i)) != NULL; i++) {
        if (name == NULL || strcmp(name, kernels->name) == 0) selected = kernels;
    }
    if (selected == NULL) return 0;
    hpg_active_kernels = selected;
    return 1;
}
