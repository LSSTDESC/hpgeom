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

#include "hpgeom_vectorized.h"

extern const hpg_kernels hpg_kernels_baseline;
#ifdef HPG_X86_KERNELS
extern const hpg_kernels hpg_kernels_avx2;
extern const hpg_kernels hpg_kernels_avx512;
#endif

const hpg_kernels *hpg_active_kernels = &hpg_kernels_baseline;

/* The supported kernels with this index, from slowest to fastest, or NULL. */
static const hpg_kernels *get_kernels(int index) {
    if (index == 0) return &hpg_kernels_baseline;
#ifdef HPG_X86_KERNELS
    /* These also check that the operating system supports the registers. */
    __builtin_cpu_init();
    if (index == 1 && __builtin_cpu_supports("avx2")) return &hpg_kernels_avx2;
    if (index == 2 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512bw"))
        return &hpg_kernels_avx512;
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
