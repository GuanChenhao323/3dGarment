# R1 personal GCD pilot repair study

165 garments accepted by S1 from the personal C1 harvest. Not the frozen team split. No simulation or physical sewing; repeated defects are not independent garments.

Errors/skips: 0 errors, 0 skipped.

## Repair arm

Medians over runs (per method). `hard_ok` = every hard residual < 0.1 mm, recomputed independently. `inj_recovery` = 1 - remaining/injected error at the injected points.

| method | n | accepted | hard_ok | T2 pass | move max (mm) | shape err max (mm) | inj_recovery | untouched moved frac | max move on untouched | runtime (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 1980 | 0.000 | 0.017 | 0.325 | 0.000 | 5.000 | 0.000 | 0.000 | 0.000 | 0.00 |
| B1 | 1980 | 0.580 | 0.979 | 0.979 | 4.957 | 2.500 | 0.500 | 0.086 | 0.512 | 43.99 |
| B2 | 1980 | 0.775 | 0.985 | 0.988 | 2.507 | 2.500 | 0.500 | 0.207 | 0.172 | 83.04 |
| GN_global | 1980 | 0.756 | 0.983 | 0.987 | 2.509 | 2.500 | 0.500 | 0.208 | 0.187 | 25.42 |
| GN_local | 1980 | 0.758 | 0.984 | 0.988 | 2.585 | 2.500 | 0.500 | 0.135 | 0.188 | 26.49 |

### GN_local vs GN_global, paired by run (local minus global)

| metric | median diff | local better | tie | global better |
|---|---|---|---|---|
| untouched_moved_frac | -0.0473 | 962 | 519 | 16 |
| shape_err_mean_mm | -0.0022 | 1337 | 152 | 8 |
| move_max_mm | +0.0026 | 128 | 204 | 1165 |
| inj_recovery | +0.0001 | 1041 | 287 | 169 |

Pairs where both accepted: 1497.

### GN_local by family and magnitude

| family | magnitude | n | accepted | inj_recovery median [IQR] | shape err max (median) |
|---|---|---|---|---|---|
| -/-/GodetSkirt | 2 | 12 | 1.000 | 0.284 [0.270, 0.478] | 1.433 |
| -/-/GodetSkirt | 5 | 12 | 1.000 | 0.276 [0.150, 0.326] | 3.619 |
| -/-/GodetSkirt | 10 | 12 | 1.000 | 0.300 [0.210, 0.408] | 7.000 |
| -/-/Pants | 2 | 16 | 1.000 | 0.599 [0.500, 0.625] | 0.802 |
| -/-/Pants | 5 | 16 | 1.000 | 0.500 [0.500, 0.692] | 2.500 |
| -/-/Pants | 10 | 16 | 0.188 | 0.500 [0.500, 0.633] | 5.000 |
| -/-/PencilSkirt | 2 | 36 | 1.000 | 0.250 [0.000, 0.493] | 1.500 |
| -/-/PencilSkirt | 5 | 36 | 1.000 | 0.280 [0.000, 0.494] | 3.602 |
| -/-/PencilSkirt | 10 | 36 | 1.000 | 0.225 [0.000, 0.347] | 7.755 |
| -/-/SkirtLevels | 2 | 4 | 1.000 | 0.125 [0.000, 0.250] | 1.750 |
| -/-/SkirtLevels | 5 | 4 | 1.000 | 0.222 [0.146, 0.250] | 3.892 |
| -/-/SkirtLevels | 10 | 4 | 1.000 | 0.158 [0.073, 0.248] | 8.420 |
| -/-/SkirtManyPanels | 2 | 8 | 1.000 | 0.250 [0.250, 0.250] | 1.500 |
| -/-/SkirtManyPanels | 5 | 8 | 1.000 | 0.250 [0.250, 0.250] | 3.750 |
| -/-/SkirtManyPanels | 10 | 8 | 1.000 | 0.250 [0.250, 0.250] | 7.500 |
| -/FittedWB/GodetSkirt | 2 | 12 | 1.000 | 0.323 [0.251, 0.367] | 1.354 |
| -/FittedWB/GodetSkirt | 5 | 12 | 1.000 | 0.334 [0.250, 0.358] | 3.331 |
| -/FittedWB/GodetSkirt | 10 | 12 | 1.000 | 0.290 [0.238, 0.328] | 7.100 |
| -/FittedWB/Pants | 2 | 4 | 1.000 | 0.407 [0.299, 0.500] | 1.185 |
| -/FittedWB/Pants | 5 | 4 | 1.000 | 0.562 [0.438, 0.644] | 2.188 |
| -/FittedWB/Pants | 10 | 4 | 0.750 | 0.477 [0.404, 0.536] | 5.226 |
| -/FittedWB/PencilSkirt | 2 | 12 | 1.000 | 0.202 [0.001, 0.279] | 1.596 |
| -/FittedWB/PencilSkirt | 5 | 12 | 1.000 | 0.269 [0.188, 0.342] | 3.657 |
| -/FittedWB/PencilSkirt | 10 | 12 | 1.000 | 0.166 [0.028, 0.274] | 8.336 |
| -/FittedWB/SkirtLevels | 2 | 8 | 1.000 | 0.273 [0.019, 0.352] | 1.455 |
| -/FittedWB/SkirtLevels | 5 | 8 | 1.000 | 0.250 [0.174, 0.255] | 3.748 |
| -/FittedWB/SkirtLevels | 10 | 8 | 1.000 | 0.305 [0.218, 0.482] | 6.955 |
| -/FittedWB/SkirtManyPanels | 2 | 4 | 1.000 | 0.252 [0.251, 0.257] | 1.496 |
| -/FittedWB/SkirtManyPanels | 5 | 4 | 1.000 | 0.251 [0.249, 0.252] | 3.747 |
| -/FittedWB/SkirtManyPanels | 10 | 4 | 1.000 | 0.204 [0.189, 0.216] | 7.955 |
| -/StraightWB/GodetSkirt | 2 | 12 | 1.000 | 0.259 [0.004, 0.366] | 1.482 |
| -/StraightWB/GodetSkirt | 5 | 12 | 1.000 | 0.285 [0.187, 0.320] | 3.574 |
| -/StraightWB/GodetSkirt | 10 | 12 | 0.750 | 0.317 [0.257, 0.366] | 6.827 |
| -/StraightWB/Pants | 2 | 8 | 1.000 | 0.582 [0.500, 0.732] | 0.835 |
| -/StraightWB/Pants | 5 | 8 | 1.000 | 0.525 [0.500, 0.549] | 2.377 |
| -/StraightWB/Pants | 10 | 8 | 0.250 | 0.513 [0.500, 0.623] | 4.869 |
| -/StraightWB/PencilSkirt | 2 | 12 | 1.000 | 0.250 [0.000, 0.496] | 1.500 |
| -/StraightWB/PencilSkirt | 5 | 12 | 1.000 | 0.305 [0.248, 0.496] | 3.477 |
| -/StraightWB/PencilSkirt | 10 | 12 | 0.750 | 0.374 [0.000, 0.456] | 6.256 |
| -/StraightWB/Skirt2 | 2 | 8 | 1.000 | 0.293 [0.291, 0.500] | 1.415 |
| -/StraightWB/Skirt2 | 5 | 8 | 0.875 | 0.500 [0.448, 0.500] | 2.500 |
| -/StraightWB/Skirt2 | 10 | 8 | 0.000 | 0.500 [0.449, 0.500] | 5.000 |
| -/StraightWB/SkirtLevels | 2 | 12 | 0.667 | 0.250 [0.194, 0.487] | 1.500 |
| -/StraightWB/SkirtLevels | 5 | 12 | 0.583 | 0.250 [0.203, 0.370] | 3.750 |
| -/StraightWB/SkirtLevels | 10 | 12 | 0.167 | 0.126 [0.061, 0.252] | 8.739 |
| -/StraightWB/SkirtManyPanels | 2 | 8 | 1.000 | 0.257 [0.251, 0.345] | 1.486 |
| -/StraightWB/SkirtManyPanels | 5 | 8 | 1.000 | 0.263 [0.259, 0.430] | 3.686 |
| -/StraightWB/SkirtManyPanels | 10 | 8 | 0.750 | 0.266 [0.258, 0.320] | 7.341 |
| FittedShirt/-/- | 2 | 44 | 0.977 | 0.628 [0.500, 0.712] | 0.744 |
| FittedShirt/-/- | 5 | 44 | 0.955 | 0.618 [0.500, 0.742] | 1.911 |
| FittedShirt/-/- | 10 | 44 | 0.091 | 0.626 [0.500, 0.700] | 3.741 |
| FittedShirt/-/AsymmSkirtCircle | 2 | 24 | 0.833 | 0.500 [0.255, 0.649] | 1.000 |
| FittedShirt/-/AsymmSkirtCircle | 5 | 24 | 0.958 | 0.500 [0.250, 0.613] | 2.500 |
| FittedShirt/-/AsymmSkirtCircle | 10 | 24 | 0.333 | 0.500 [0.348, 0.639] | 5.000 |
| FittedShirt/-/GodetSkirt | 2 | 20 | 1.000 | 0.500 [0.444, 0.579] | 1.000 |
| FittedShirt/-/GodetSkirt | 5 | 20 | 1.000 | 0.498 [0.353, 0.554] | 2.512 |
| FittedShirt/-/GodetSkirt | 10 | 20 | 0.500 | 0.368 [0.340, 0.505] | 6.321 |
| FittedShirt/-/Pants | 2 | 4 | 1.000 | 0.500 [0.479, 0.539] | 1.000 |
| FittedShirt/-/Pants | 5 | 4 | 1.000 | 0.561 [0.500, 0.623] | 2.194 |
| FittedShirt/-/Pants | 10 | 4 | 0.000 | 0.563 [0.499, 0.626] | 4.370 |
| FittedShirt/-/PencilSkirt | 2 | 12 | 1.000 | 0.478 [0.252, 0.723] | 1.044 |
| FittedShirt/-/PencilSkirt | 5 | 12 | 1.000 | 0.500 [0.262, 0.632] | 2.499 |
| FittedShirt/-/PencilSkirt | 10 | 12 | 0.250 | 0.495 [0.377, 0.554] | 5.050 |
| FittedShirt/-/Skirt2 | 2 | 12 | 0.917 | 0.645 [0.500, 0.711] | 0.711 |
| FittedShirt/-/Skirt2 | 5 | 12 | 0.917 | 0.515 [0.500, 0.670] | 2.427 |
| FittedShirt/-/Skirt2 | 10 | 12 | 0.000 | 0.567 [0.500, 0.743] | 4.328 |
| FittedShirt/-/SkirtCircle | 2 | 20 | 0.950 | 0.500 [0.305, 0.640] | 1.000 |
| FittedShirt/-/SkirtCircle | 5 | 20 | 1.000 | 0.289 [0.172, 0.646] | 3.553 |
| FittedShirt/-/SkirtCircle | 10 | 20 | 0.400 | 0.500 [0.282, 0.603] | 5.000 |
| FittedShirt/-/SkirtLevels | 2 | 4 | 1.000 | 0.568 [0.451, 0.643] | 0.864 |
| FittedShirt/-/SkirtLevels | 5 | 4 | 1.000 | 0.561 [0.482, 0.634] | 2.194 |
| FittedShirt/-/SkirtLevels | 10 | 4 | 0.000 | 0.597 [0.396, 0.687] | 4.027 |
| FittedShirt/-/SkirtManyPanels | 2 | 8 | 1.000 | 0.475 [0.315, 0.679] | 1.050 |
| FittedShirt/-/SkirtManyPanels | 5 | 8 | 1.000 | 0.272 [0.263, 0.454] | 3.642 |
| FittedShirt/-/SkirtManyPanels | 10 | 8 | 0.375 | 0.384 [0.266, 0.546] | 6.161 |
| FittedShirt/FittedWB/- | 2 | 16 | 0.938 | 0.626 [0.500, 0.668] | 0.748 |
| FittedShirt/FittedWB/- | 5 | 16 | 1.000 | 0.723 [0.657, 0.750] | 1.384 |
| FittedShirt/FittedWB/- | 10 | 16 | 0.188 | 0.594 [0.500, 0.634] | 4.063 |
| FittedShirt/FittedWB/Pants | 2 | 4 | 1.000 | 0.569 [0.500, 0.666] | 0.861 |
| FittedShirt/FittedWB/Pants | 5 | 4 | 1.000 | 0.519 [0.500, 0.581] | 2.403 |
| FittedShirt/FittedWB/Pants | 10 | 4 | 0.000 | 0.571 [0.521, 0.648] | 4.286 |
| FittedShirt/FittedWB/PencilSkirt | 2 | 8 | 1.000 | 0.423 [0.352, 0.535] | 1.154 |
| FittedShirt/FittedWB/PencilSkirt | 5 | 8 | 1.000 | 0.546 [0.500, 0.688] | 2.274 |
| FittedShirt/FittedWB/PencilSkirt | 10 | 8 | 0.125 | 0.500 [0.438, 0.563] | 4.996 |
| FittedShirt/FittedWB/Skirt2 | 2 | 8 | 1.000 | 0.460 [0.317, 0.537] | 1.080 |
| FittedShirt/FittedWB/Skirt2 | 5 | 8 | 1.000 | 0.409 [0.265, 0.541] | 2.953 |
| FittedShirt/FittedWB/Skirt2 | 10 | 8 | 0.000 | 0.590 [0.224, 0.625] | 4.102 |
| FittedShirt/FittedWB/SkirtCircle | 2 | 4 | 1.000 | 0.583 [0.500, 0.668] | 0.835 |
| FittedShirt/FittedWB/SkirtCircle | 5 | 4 | 1.000 | 0.658 [0.630, 0.682] | 1.711 |
| FittedShirt/FittedWB/SkirtCircle | 10 | 4 | 0.000 | 0.586 [0.461, 0.654] | 4.137 |
| FittedShirt/FittedWB/SkirtLevels | 2 | 4 | 1.000 | 0.701 [0.602, 0.735] | 0.599 |
| FittedShirt/FittedWB/SkirtLevels | 5 | 4 | 1.000 | 0.553 [0.424, 0.732] | 2.233 |
| FittedShirt/FittedWB/SkirtLevels | 10 | 4 | 0.250 | 0.459 [0.386, 0.540] | 5.406 |
| FittedShirt/StraightWB/- | 2 | 44 | 0.977 | 0.625 [0.500, 0.671] | 0.750 |
| FittedShirt/StraightWB/- | 5 | 44 | 0.955 | 0.528 [0.500, 0.668] | 2.361 |
| FittedShirt/StraightWB/- | 10 | 44 | 0.023 | 0.501 [0.500, 0.637] | 4.990 |
| FittedShirt/StraightWB/Pants | 2 | 4 | 1.000 | 0.562 [0.500, 0.634] | 0.875 |
| FittedShirt/StraightWB/Pants | 5 | 4 | 1.000 | 0.563 [0.500, 0.625] | 2.187 |
| FittedShirt/StraightWB/Pants | 10 | 4 | 0.250 | 0.500 [0.478, 0.562] | 5.000 |
| FittedShirt/StraightWB/PencilSkirt | 2 | 8 | 1.000 | 0.322 [0.180, 0.525] | 1.356 |
| FittedShirt/StraightWB/PencilSkirt | 5 | 8 | 1.000 | 0.513 [0.306, 0.547] | 2.437 |
| FittedShirt/StraightWB/PencilSkirt | 10 | 8 | 0.125 | 0.498 [0.413, 0.534] | 5.019 |
| FittedShirt/StraightWB/Skirt2 | 2 | 8 | 1.000 | 0.500 [0.492, 0.702] | 1.000 |
| FittedShirt/StraightWB/Skirt2 | 5 | 8 | 1.000 | 0.700 [0.628, 0.714] | 1.502 |
| FittedShirt/StraightWB/Skirt2 | 10 | 8 | 0.000 | 0.663 [0.500, 0.712] | 3.370 |
| FittedShirt/StraightWB/SkirtCircle | 2 | 8 | 0.875 | 0.500 [0.458, 0.531] | 1.000 |
| FittedShirt/StraightWB/SkirtCircle | 5 | 8 | 1.000 | 0.592 [0.447, 0.692] | 2.041 |
| FittedShirt/StraightWB/SkirtCircle | 10 | 8 | 0.250 | 0.500 [0.491, 0.512] | 4.998 |
| FittedShirt/StraightWB/SkirtManyPanels | 2 | 8 | 1.000 | 0.377 [0.251, 0.542] | 1.246 |
| FittedShirt/StraightWB/SkirtManyPanels | 5 | 8 | 1.000 | 0.381 [0.254, 0.659] | 3.095 |
| FittedShirt/StraightWB/SkirtManyPanels | 10 | 8 | 0.250 | 0.529 [0.395, 0.642] | 4.711 |
| Shirt/-/- | 2 | 76 | 1.000 | 0.625 [0.500, 0.654] | 0.750 |
| Shirt/-/- | 5 | 76 | 1.000 | 0.625 [0.500, 0.654] | 1.875 |
| Shirt/-/- | 10 | 76 | 0.158 | 0.625 [0.500, 0.643] | 3.750 |
| Shirt/-/AsymmSkirtCircle | 2 | 4 | 1.000 | 0.516 [0.458, 0.587] | 0.968 |
| Shirt/-/AsymmSkirtCircle | 5 | 4 | 1.000 | 0.514 [0.455, 0.556] | 2.431 |
| Shirt/-/AsymmSkirtCircle | 10 | 4 | 0.000 | 0.555 [0.500, 0.614] | 4.446 |
| Shirt/-/GodetSkirt | 2 | 8 | 1.000 | 0.422 [0.254, 0.638] | 1.156 |
| Shirt/-/GodetSkirt | 5 | 8 | 1.000 | 0.417 [0.365, 0.510] | 2.916 |
| Shirt/-/GodetSkirt | 10 | 8 | 0.625 | 0.321 [0.191, 0.383] | 6.789 |
| Shirt/-/Pants | 2 | 4 | 1.000 | 0.638 [0.597, 0.648] | 0.723 |
| Shirt/-/Pants | 5 | 4 | 1.000 | 0.664 [0.615, 0.677] | 1.681 |
| Shirt/-/Pants | 10 | 4 | 0.250 | 0.500 [0.500, 0.520] | 5.000 |
| Shirt/-/PencilSkirt | 2 | 8 | 1.000 | 0.563 [0.500, 0.640] | 0.875 |
| Shirt/-/PencilSkirt | 5 | 8 | 1.000 | 0.536 [0.452, 0.626] | 2.533 |
| Shirt/-/PencilSkirt | 10 | 8 | 0.500 | 0.430 [0.256, 0.630] | 5.701 |
| Shirt/-/Skirt2 | 2 | 8 | 1.000 | 0.500 [0.500, 0.555] | 1.000 |
| Shirt/-/Skirt2 | 5 | 8 | 0.875 | 0.649 [0.609, 0.700] | 1.753 |
| Shirt/-/Skirt2 | 10 | 8 | 0.125 | 0.628 [0.587, 0.641] | 3.725 |
| Shirt/-/SkirtCircle | 2 | 8 | 1.000 | 0.565 [0.432, 0.640] | 0.870 |
| Shirt/-/SkirtCircle | 5 | 8 | 1.000 | 0.401 [0.257, 0.500] | 2.995 |
| Shirt/-/SkirtCircle | 10 | 8 | 0.500 | 0.500 [0.410, 0.627] | 5.000 |
| Shirt/-/SkirtLevels | 2 | 8 | 0.875 | 0.636 [0.537, 0.668] | 0.728 |
| Shirt/-/SkirtLevels | 5 | 8 | 0.750 | 0.498 [0.403, 0.500] | 2.513 |
| Shirt/-/SkirtLevels | 10 | 8 | 0.250 | 0.312 [0.254, 0.475] | 6.883 |
| Shirt/FittedWB/- | 2 | 20 | 1.000 | 0.625 [0.495, 0.667] | 0.750 |
| Shirt/FittedWB/- | 5 | 20 | 1.000 | 0.584 [0.442, 0.650] | 2.080 |
| Shirt/FittedWB/- | 10 | 20 | 0.050 | 0.626 [0.500, 0.659] | 3.744 |
| Shirt/FittedWB/AsymmSkirtCircle | 2 | 4 | 0.750 | 0.477 [0.341, 0.501] | 1.046 |
| Shirt/FittedWB/AsymmSkirtCircle | 5 | 4 | 1.000 | 0.569 [0.486, 0.649] | 2.154 |
| Shirt/FittedWB/AsymmSkirtCircle | 10 | 4 | 0.000 | 0.566 [0.458, 0.638] | 4.339 |
| Shirt/FittedWB/Pants | 2 | 8 | 1.000 | 0.611 [0.523, 0.662] | 0.779 |
| Shirt/FittedWB/Pants | 5 | 8 | 1.000 | 0.659 [0.603, 0.669] | 1.704 |
| Shirt/FittedWB/Pants | 10 | 8 | 0.000 | 0.570 [0.530, 0.681] | 4.302 |
| Shirt/FittedWB/Skirt2 | 2 | 4 | 1.000 | 0.447 [0.196, 0.663] | 1.107 |
| Shirt/FittedWB/Skirt2 | 5 | 4 | 1.000 | 0.570 [0.451, 0.657] | 2.150 |
| Shirt/FittedWB/Skirt2 | 10 | 4 | 0.500 | 0.268 [0.253, 0.336] | 7.320 |
| Shirt/FittedWB/SkirtCircle | 2 | 4 | 1.000 | 0.561 [0.382, 0.645] | 0.878 |
| Shirt/FittedWB/SkirtCircle | 5 | 4 | 1.000 | 0.687 [0.501, 0.750] | 1.567 |
| Shirt/FittedWB/SkirtCircle | 10 | 4 | 0.000 | 0.631 [0.554, 0.637] | 3.688 |
| Shirt/StraightWB/- | 2 | 24 | 1.000 | 0.625 [0.500, 0.635] | 0.750 |
| Shirt/StraightWB/- | 5 | 24 | 1.000 | 0.625 [0.500, 0.643] | 1.875 |
| Shirt/StraightWB/- | 10 | 24 | 0.083 | 0.625 [0.500, 0.632] | 3.748 |
| Shirt/StraightWB/AsymmSkirtCircle | 2 | 4 | 1.000 | 0.629 [0.607, 0.642] | 0.742 |
| Shirt/StraightWB/AsymmSkirtCircle | 5 | 4 | 0.500 | 0.417 [0.333, 0.500] | 2.917 |
| Shirt/StraightWB/AsymmSkirtCircle | 10 | 4 | 0.000 | 0.625 [0.609, 0.626] | 3.750 |
| Shirt/StraightWB/Pants | 2 | 4 | 1.000 | 0.712 [0.665, 0.750] | 0.575 |
| Shirt/StraightWB/Pants | 5 | 4 | 1.000 | 0.587 [0.498, 0.693] | 2.064 |
| Shirt/StraightWB/Pants | 10 | 4 | 0.000 | 0.707 [0.623, 0.750] | 2.930 |
| Shirt/StraightWB/Skirt2 | 2 | 8 | 1.000 | 0.545 [0.500, 0.656] | 0.911 |
| Shirt/StraightWB/Skirt2 | 5 | 8 | 1.000 | 0.630 [0.500, 0.643] | 1.849 |
| Shirt/StraightWB/Skirt2 | 10 | 8 | 0.000 | 0.639 [0.501, 0.662] | 3.613 |
| Shirt/StraightWB/SkirtCircle | 2 | 4 | 1.000 | 0.546 [0.448, 0.591] | 0.976 |
| Shirt/StraightWB/SkirtCircle | 5 | 4 | 1.000 | 0.500 [0.448, 0.500] | 2.500 |
| Shirt/StraightWB/SkirtCircle | 10 | 4 | 0.000 | 0.628 [0.603, 0.636] | 3.719 |
| Shirt/StraightWB/SkirtManyPanels | 2 | 4 | 1.000 | 0.499 [0.319, 0.679] | 1.003 |
| Shirt/StraightWB/SkirtManyPanels | 5 | 4 | 1.000 | 0.376 [0.251, 0.546] | 3.121 |
| Shirt/StraightWB/SkirtManyPanels | 10 | 4 | 0.500 | 0.250 [0.250, 0.301] | 7.498 |

Rejections by method and reason: `{"B1": {"moved_too_much": 789, "max_iter": 42}, "B2": {"moved_too_much": 417, "max_iter": 29}, "GN_global": {"moved_too_much": 430, "unsolvable": 43, "degenerate": 10}, "GN_local": {"moved_too_much": 430, "unsolvable": 39, "degenerate": 10}}`

## Wrong-declaration arm (GN_local)

Outcome = first layer that stops the corrupted declaration.

| corruption | n | solver_unsolvable | solver_move_budget | solver_degenerate | solver_stalled | solver_max_iter | solver_diverged | sewcheck_T0 | sewcheck_T2 | accepted_undetected |
|---|---|---|---|---|---|---|---|---|---|---|
| gather_for_plain | 330 | 7 | 98 | 124 | 0 | 0 | 66 | 0 | 0 | 35 |
| intent_swap | 330 | 5 | 25 | 6 | 0 | 0 | 11 | 0 | 0 | 283 |
| drop_relation | 330 | 4 | 0 | 0 | 0 | 0 | 0 | 321 | 0 | 5 |
| contradiction | 330 | 330 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### By corruption detail

| corruption | detail | family | n | outcome counts |
|---|---|---|---|---|
| contradiction | gather r=1.5 added on a seam_equal pair | -/-/GodetSkirt | 6 | `{"solver_unsolvable": 6}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/-/Pants | 8 | `{"solver_unsolvable": 8}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/-/PencilSkirt | 18 | `{"solver_unsolvable": 18}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/-/SkirtLevels | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/-/SkirtManyPanels | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/FittedWB/GodetSkirt | 6 | `{"solver_unsolvable": 6}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/FittedWB/Pants | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/FittedWB/PencilSkirt | 6 | `{"solver_unsolvable": 6}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/FittedWB/SkirtLevels | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/FittedWB/SkirtManyPanels | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/StraightWB/GodetSkirt | 6 | `{"solver_unsolvable": 6}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/StraightWB/Pants | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/StraightWB/PencilSkirt | 6 | `{"solver_unsolvable": 6}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/StraightWB/Skirt2 | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/StraightWB/SkirtLevels | 6 | `{"solver_unsolvable": 6}` |
| contradiction | gather r=1.5 added on a seam_equal pair | -/StraightWB/SkirtManyPanels | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/-/- | 22 | `{"solver_unsolvable": 22}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/-/AsymmSkirtCircle | 12 | `{"solver_unsolvable": 12}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/-/GodetSkirt | 10 | `{"solver_unsolvable": 10}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/-/Pants | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/-/PencilSkirt | 6 | `{"solver_unsolvable": 6}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/-/Skirt2 | 6 | `{"solver_unsolvable": 6}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/-/SkirtCircle | 10 | `{"solver_unsolvable": 10}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/-/SkirtLevels | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/-/SkirtManyPanels | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/FittedWB/- | 8 | `{"solver_unsolvable": 8}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/FittedWB/Pants | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/FittedWB/PencilSkirt | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/FittedWB/Skirt2 | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/FittedWB/SkirtCircle | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/FittedWB/SkirtLevels | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/StraightWB/- | 22 | `{"solver_unsolvable": 22}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/StraightWB/Pants | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/StraightWB/PencilSkirt | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/StraightWB/Skirt2 | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/StraightWB/SkirtCircle | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | FittedShirt/StraightWB/SkirtManyPanels | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/-/- | 38 | `{"solver_unsolvable": 38}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/-/AsymmSkirtCircle | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/-/GodetSkirt | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/-/Pants | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/-/PencilSkirt | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/-/Skirt2 | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/-/SkirtCircle | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/-/SkirtLevels | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/FittedWB/- | 10 | `{"solver_unsolvable": 10}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/FittedWB/AsymmSkirtCircle | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/FittedWB/Pants | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/FittedWB/Skirt2 | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/FittedWB/SkirtCircle | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/StraightWB/- | 12 | `{"solver_unsolvable": 12}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/StraightWB/AsymmSkirtCircle | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/StraightWB/Pants | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/StraightWB/Skirt2 | 4 | `{"solver_unsolvable": 4}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/StraightWB/SkirtCircle | 2 | `{"solver_unsolvable": 2}` |
| contradiction | gather r=1.5 added on a seam_equal pair | Shirt/StraightWB/SkirtManyPanels | 2 | `{"solver_unsolvable": 2}` |
| drop_relation | seam relation removed | -/-/GodetSkirt | 6 | `{"sewcheck_T0": 6}` |
| drop_relation | seam relation removed | -/-/Pants | 8 | `{"sewcheck_T0": 8}` |
| drop_relation | seam relation removed | -/-/PencilSkirt | 18 | `{"sewcheck_T0": 18}` |
| drop_relation | seam relation removed | -/-/SkirtLevels | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | -/-/SkirtManyPanels | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | -/FittedWB/GodetSkirt | 6 | `{"sewcheck_T0": 6}` |
| drop_relation | seam relation removed | -/FittedWB/Pants | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | -/FittedWB/PencilSkirt | 6 | `{"sewcheck_T0": 6}` |
| drop_relation | seam relation removed | -/FittedWB/SkirtLevels | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | -/FittedWB/SkirtManyPanels | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | -/StraightWB/GodetSkirt | 6 | `{"sewcheck_T0": 6}` |
| drop_relation | seam relation removed | -/StraightWB/Pants | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | -/StraightWB/PencilSkirt | 6 | `{"sewcheck_T0": 6}` |
| drop_relation | seam relation removed | -/StraightWB/Skirt2 | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | -/StraightWB/SkirtLevels | 6 | `{"sewcheck_T0": 4, "solver_unsolvable": 2}` |
| drop_relation | seam relation removed | -/StraightWB/SkirtManyPanels | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | FittedShirt/-/- | 22 | `{"sewcheck_T0": 22}` |
| drop_relation | seam relation removed | FittedShirt/-/AsymmSkirtCircle | 12 | `{"sewcheck_T0": 12}` |
| drop_relation | seam relation removed | FittedShirt/-/GodetSkirt | 10 | `{"sewcheck_T0": 10}` |
| drop_relation | seam relation removed | FittedShirt/-/Pants | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | FittedShirt/-/PencilSkirt | 6 | `{"sewcheck_T0": 6}` |
| drop_relation | seam relation removed | FittedShirt/-/Skirt2 | 6 | `{"sewcheck_T0": 6}` |
| drop_relation | seam relation removed | FittedShirt/-/SkirtCircle | 10 | `{"sewcheck_T0": 10}` |
| drop_relation | seam relation removed | FittedShirt/-/SkirtLevels | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | FittedShirt/-/SkirtManyPanels | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | FittedShirt/FittedWB/- | 8 | `{"sewcheck_T0": 8}` |
| drop_relation | seam relation removed | FittedShirt/FittedWB/Pants | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | FittedShirt/FittedWB/PencilSkirt | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | FittedShirt/FittedWB/Skirt2 | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | FittedShirt/FittedWB/SkirtCircle | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | FittedShirt/FittedWB/SkirtLevels | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | FittedShirt/StraightWB/- | 22 | `{"sewcheck_T0": 22}` |
| drop_relation | seam relation removed | FittedShirt/StraightWB/Pants | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | FittedShirt/StraightWB/PencilSkirt | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | FittedShirt/StraightWB/Skirt2 | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | FittedShirt/StraightWB/SkirtCircle | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | FittedShirt/StraightWB/SkirtManyPanels | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | Shirt/-/- | 38 | `{"sewcheck_T0": 37, "accepted_undetected": 1}` |
| drop_relation | seam relation removed | Shirt/-/AsymmSkirtCircle | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | Shirt/-/GodetSkirt | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | Shirt/-/Pants | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | Shirt/-/PencilSkirt | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | Shirt/-/Skirt2 | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | Shirt/-/SkirtCircle | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | Shirt/-/SkirtLevels | 4 | `{"sewcheck_T0": 2, "solver_unsolvable": 2}` |
| drop_relation | seam relation removed | Shirt/FittedWB/- | 10 | `{"sewcheck_T0": 10}` |
| drop_relation | seam relation removed | Shirt/FittedWB/AsymmSkirtCircle | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | Shirt/FittedWB/Pants | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | Shirt/FittedWB/Skirt2 | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | Shirt/FittedWB/SkirtCircle | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | Shirt/StraightWB/- | 12 | `{"sewcheck_T0": 9, "accepted_undetected": 3}` |
| drop_relation | seam relation removed | Shirt/StraightWB/AsymmSkirtCircle | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | Shirt/StraightWB/Pants | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | Shirt/StraightWB/Skirt2 | 4 | `{"sewcheck_T0": 4}` |
| drop_relation | seam relation removed | Shirt/StraightWB/SkirtCircle | 2 | `{"sewcheck_T0": 2}` |
| drop_relation | seam relation removed | Shirt/StraightWB/SkirtManyPanels | 2 | `{"sewcheck_T0": 1, "accepted_undetected": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/-/GodetSkirt | 6 | `{"solver_move_budget": 6}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/-/Pants | 8 | `{"solver_degenerate": 3, "solver_diverged": 5}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/-/PencilSkirt | 18 | `{"solver_move_budget": 18}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/-/SkirtLevels | 2 | `{"solver_move_budget": 1, "accepted_undetected": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/-/SkirtManyPanels | 4 | `{"accepted_undetected": 2, "solver_move_budget": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/FittedWB/GodetSkirt | 6 | `{"solver_move_budget": 6}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/FittedWB/Pants | 2 | `{"solver_diverged": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/FittedWB/PencilSkirt | 6 | `{"solver_move_budget": 5, "accepted_undetected": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/FittedWB/SkirtLevels | 4 | `{"solver_move_budget": 4}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/FittedWB/SkirtManyPanels | 2 | `{"solver_move_budget": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/StraightWB/GodetSkirt | 6 | `{"solver_move_budget": 6}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/StraightWB/Pants | 4 | `{"solver_diverged": 2, "accepted_undetected": 1, "solver_degenerate": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/StraightWB/PencilSkirt | 6 | `{"solver_move_budget": 3, "accepted_undetected": 3}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/StraightWB/Skirt2 | 4 | `{"solver_move_budget": 2, "accepted_undetected": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/StraightWB/SkirtLevels | 6 | `{"solver_unsolvable": 4, "solver_move_budget": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | -/StraightWB/SkirtManyPanels | 4 | `{"solver_move_budget": 4}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/-/- | 22 | `{"accepted_undetected": 1, "solver_move_budget": 1, "solver_degenerate": 12, "solver_diverged": 7, "solver_unsolvable": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/-/AsymmSkirtCircle | 12 | `{"accepted_undetected": 2, "solver_degenerate": 6, "solver_diverged": 2, "solver_move_budget": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/-/GodetSkirt | 10 | `{"solver_degenerate": 3, "solver_move_budget": 6, "solver_diverged": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/-/Pants | 2 | `{"solver_degenerate": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/-/PencilSkirt | 6 | `{"solver_move_budget": 3, "solver_degenerate": 2, "accepted_undetected": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/-/Skirt2 | 6 | `{"solver_degenerate": 5, "solver_diverged": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/-/SkirtCircle | 10 | `{"solver_degenerate": 6, "solver_diverged": 2, "accepted_undetected": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/-/SkirtLevels | 2 | `{"solver_move_budget": 1, "solver_degenerate": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/-/SkirtManyPanels | 4 | `{"accepted_undetected": 1, "solver_move_budget": 1, "solver_degenerate": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/FittedWB/- | 8 | `{"solver_degenerate": 7, "accepted_undetected": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/FittedWB/Pants | 2 | `{"accepted_undetected": 1, "solver_degenerate": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/FittedWB/PencilSkirt | 4 | `{"solver_move_budget": 2, "solver_degenerate": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/FittedWB/Skirt2 | 4 | `{"solver_move_budget": 2, "solver_degenerate": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/FittedWB/SkirtCircle | 2 | `{"accepted_undetected": 1, "solver_degenerate": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/FittedWB/SkirtLevels | 2 | `{"solver_degenerate": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/StraightWB/- | 22 | `{"solver_move_budget": 5, "solver_degenerate": 11, "accepted_undetected": 3, "solver_diverged": 3}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/StraightWB/Pants | 2 | `{"solver_degenerate": 1, "solver_diverged": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/StraightWB/PencilSkirt | 4 | `{"solver_degenerate": 2, "solver_move_budget": 1, "solver_diverged": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/StraightWB/Skirt2 | 4 | `{"solver_degenerate": 3, "solver_move_budget": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/StraightWB/SkirtCircle | 4 | `{"solver_degenerate": 2, "solver_move_budget": 1, "accepted_undetected": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | FittedShirt/StraightWB/SkirtManyPanels | 4 | `{"solver_degenerate": 2, "accepted_undetected": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/-/- | 38 | `{"solver_diverged": 17, "solver_degenerate": 17, "solver_move_budget": 3, "accepted_undetected": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/-/AsymmSkirtCircle | 2 | `{"solver_degenerate": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/-/GodetSkirt | 4 | `{"solver_degenerate": 2, "solver_move_budget": 1, "solver_diverged": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/-/Pants | 2 | `{"solver_degenerate": 1, "solver_diverged": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/-/PencilSkirt | 4 | `{"solver_diverged": 1, "solver_move_budget": 1, "solver_degenerate": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/-/Skirt2 | 4 | `{"solver_diverged": 4}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/-/SkirtCircle | 4 | `{"solver_move_budget": 2, "accepted_undetected": 1, "solver_diverged": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/-/SkirtLevels | 4 | `{"solver_move_budget": 1, "solver_degenerate": 2, "solver_unsolvable": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/FittedWB/- | 10 | `{"solver_degenerate": 5, "solver_diverged": 2, "solver_move_budget": 1, "accepted_undetected": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/FittedWB/AsymmSkirtCircle | 2 | `{"solver_unsolvable": 1, "solver_diverged": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/FittedWB/Pants | 4 | `{"solver_diverged": 4}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/FittedWB/Skirt2 | 2 | `{"accepted_undetected": 1, "solver_diverged": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/FittedWB/SkirtCircle | 2 | `{"solver_degenerate": 1, "accepted_undetected": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/StraightWB/- | 12 | `{"solver_degenerate": 7, "accepted_undetected": 1, "solver_diverged": 3, "solver_move_budget": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/StraightWB/AsymmSkirtCircle | 2 | `{"solver_degenerate": 1, "accepted_undetected": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/StraightWB/Pants | 2 | `{"solver_diverged": 1, "solver_degenerate": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/StraightWB/Skirt2 | 4 | `{"solver_move_budget": 1, "solver_diverged": 2, "solver_degenerate": 1}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/StraightWB/SkirtCircle | 2 | `{"solver_degenerate": 2}` |
| gather_for_plain | seam_equal -> gather r=1.2 | Shirt/StraightWB/SkirtManyPanels | 2 | `{"accepted_undetected": 1, "solver_degenerate": 1}` |
| intent_swap | ease -> seam_equal | -/-/GodetSkirt | 1 | `{"accepted_undetected": 1}` |
| intent_swap | ease -> seam_equal | -/-/PencilSkirt | 5 | `{"accepted_undetected": 5}` |
| intent_swap | ease -> seam_equal | -/-/SkirtLevels | 1 | `{"accepted_undetected": 1}` |
| intent_swap | ease -> seam_equal | -/FittedWB/GodetSkirt | 2 | `{"accepted_undetected": 2}` |
| intent_swap | ease -> seam_equal | -/FittedWB/Pants | 1 | `{"accepted_undetected": 1}` |
| intent_swap | ease -> seam_equal | -/FittedWB/PencilSkirt | 3 | `{"accepted_undetected": 3}` |
| intent_swap | ease -> seam_equal | -/FittedWB/SkirtLevels | 1 | `{"accepted_undetected": 1}` |
| intent_swap | ease -> seam_equal | -/FittedWB/SkirtManyPanels | 1 | `{"accepted_undetected": 1}` |
| intent_swap | ease -> seam_equal | -/StraightWB/GodetSkirt | 2 | `{"accepted_undetected": 2}` |
| intent_swap | ease -> seam_equal | -/StraightWB/PencilSkirt | 2 | `{"accepted_undetected": 2}` |
| intent_swap | ease -> seam_equal | -/StraightWB/SkirtLevels | 3 | `{"solver_unsolvable": 1, "accepted_undetected": 1, "solver_move_budget": 1}` |
| intent_swap | ease -> seam_equal | FittedShirt/-/- | 1 | `{"accepted_undetected": 1}` |
| intent_swap | ease -> seam_equal | FittedShirt/-/AsymmSkirtCircle | 5 | `{"accepted_undetected": 5}` |
| intent_swap | ease -> seam_equal | FittedShirt/-/SkirtCircle | 4 | `{"accepted_undetected": 4}` |
| intent_swap | ease -> seam_equal | FittedShirt/StraightWB/PencilSkirt | 1 | `{"accepted_undetected": 1}` |
| intent_swap | ease -> seam_equal | Shirt/-/PencilSkirt | 1 | `{"accepted_undetected": 1}` |
| intent_swap | ease -> seam_equal | Shirt/StraightWB/- | 1 | `{"solver_move_budget": 1}` |
| intent_swap | gather -> seam_equal | -/-/Pants | 1 | `{"solver_diverged": 1}` |
| intent_swap | gather -> seam_equal | -/FittedWB/PencilSkirt | 1 | `{"accepted_undetected": 1}` |
| intent_swap | gather -> seam_equal | -/StraightWB/Skirt2 | 1 | `{"solver_move_budget": 1}` |
| intent_swap | gather -> seam_equal | -/StraightWB/SkirtLevels | 1 | `{"solver_unsolvable": 1}` |
| intent_swap | gather -> seam_equal | FittedShirt/-/- | 3 | `{"solver_move_budget": 1, "solver_diverged": 2}` |
| intent_swap | gather -> seam_equal | FittedShirt/-/AsymmSkirtCircle | 1 | `{"solver_move_budget": 1}` |
| intent_swap | gather -> seam_equal | FittedShirt/-/Skirt2 | 3 | `{"solver_move_budget": 2, "accepted_undetected": 1}` |
| intent_swap | gather -> seam_equal | FittedShirt/FittedWB/Skirt2 | 1 | `{"solver_move_budget": 1}` |
| intent_swap | gather -> seam_equal | FittedShirt/StraightWB/Pants | 1 | `{"solver_move_budget": 1}` |
| intent_swap | gather -> seam_equal | FittedShirt/StraightWB/Skirt2 | 2 | `{"solver_move_budget": 2}` |
| intent_swap | gather -> seam_equal | Shirt/-/- | 7 | `{"solver_degenerate": 1, "solver_diverged": 4, "solver_unsolvable": 1, "solver_move_budget": 1}` |
| intent_swap | gather -> seam_equal | Shirt/-/GodetSkirt | 1 | `{"solver_move_budget": 1}` |
| intent_swap | gather -> seam_equal | Shirt/-/PencilSkirt | 1 | `{"solver_move_budget": 1}` |
| intent_swap | gather -> seam_equal | Shirt/-/Skirt2 | 2 | `{"solver_diverged": 1, "solver_degenerate": 1}` |
| intent_swap | gather -> seam_equal | Shirt/-/SkirtCircle | 1 | `{"solver_degenerate": 1}` |
| intent_swap | gather -> seam_equal | Shirt/-/SkirtLevels | 2 | `{"solver_move_budget": 1, "solver_unsolvable": 1}` |
| intent_swap | gather -> seam_equal | Shirt/FittedWB/- | 2 | `{"solver_move_budget": 1, "solver_diverged": 1}` |
| intent_swap | gather -> seam_equal | Shirt/FittedWB/Pants | 1 | `{"solver_degenerate": 1}` |
| intent_swap | gather -> seam_equal | Shirt/FittedWB/SkirtCircle | 1 | `{"solver_diverged": 1}` |
| intent_swap | gather -> seam_equal | Shirt/StraightWB/- | 4 | `{"solver_move_budget": 3, "solver_diverged": 1}` |
| intent_swap | gather -> seam_equal | Shirt/StraightWB/AsymmSkirtCircle | 1 | `{"solver_move_budget": 1}` |
| intent_swap | gather -> seam_equal | Shirt/StraightWB/Pants | 1 | `{"solver_move_budget": 1}` |
| intent_swap | gather -> seam_equal | Shirt/StraightWB/Skirt2 | 2 | `{"solver_move_budget": 2}` |
| intent_swap | gather -> seam_equal | Shirt/StraightWB/SkirtCircle | 1 | `{"solver_move_budget": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/-/GodetSkirt | 5 | `{"accepted_undetected": 5}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/-/Pants | 7 | `{"accepted_undetected": 7}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/-/PencilSkirt | 13 | `{"accepted_undetected": 13}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/-/SkirtLevels | 1 | `{"accepted_undetected": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/-/SkirtManyPanels | 4 | `{"accepted_undetected": 4}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/FittedWB/GodetSkirt | 4 | `{"accepted_undetected": 4}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/FittedWB/Pants | 1 | `{"accepted_undetected": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/FittedWB/PencilSkirt | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/FittedWB/SkirtLevels | 3 | `{"accepted_undetected": 3}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/FittedWB/SkirtManyPanels | 1 | `{"accepted_undetected": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/StraightWB/GodetSkirt | 4 | `{"accepted_undetected": 4}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/StraightWB/Pants | 4 | `{"accepted_undetected": 4}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/StraightWB/PencilSkirt | 4 | `{"accepted_undetected": 4}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/StraightWB/Skirt2 | 3 | `{"accepted_undetected": 3}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/StraightWB/SkirtLevels | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | -/StraightWB/SkirtManyPanels | 4 | `{"accepted_undetected": 4}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/-/- | 18 | `{"accepted_undetected": 16, "solver_degenerate": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/-/AsymmSkirtCircle | 6 | `{"accepted_undetected": 6}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/-/GodetSkirt | 10 | `{"accepted_undetected": 10}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/-/Pants | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/-/PencilSkirt | 6 | `{"accepted_undetected": 6}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/-/Skirt2 | 3 | `{"accepted_undetected": 3}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/-/SkirtCircle | 6 | `{"accepted_undetected": 6}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/-/SkirtLevels | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/-/SkirtManyPanels | 4 | `{"accepted_undetected": 4}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/FittedWB/- | 8 | `{"accepted_undetected": 8}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/FittedWB/Pants | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/FittedWB/PencilSkirt | 4 | `{"accepted_undetected": 4}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/FittedWB/Skirt2 | 3 | `{"accepted_undetected": 3}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/FittedWB/SkirtCircle | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/FittedWB/SkirtLevels | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/StraightWB/- | 22 | `{"accepted_undetected": 22}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/StraightWB/Pants | 1 | `{"accepted_undetected": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/StraightWB/PencilSkirt | 3 | `{"accepted_undetected": 3}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/StraightWB/Skirt2 | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/StraightWB/SkirtCircle | 4 | `{"accepted_undetected": 4}` |
| intent_swap | seam_equal -> ease r_max=0.03 | FittedShirt/StraightWB/SkirtManyPanels | 4 | `{"accepted_undetected": 4}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/-/- | 31 | `{"accepted_undetected": 31}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/-/AsymmSkirtCircle | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/-/GodetSkirt | 3 | `{"accepted_undetected": 3}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/-/Pants | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/-/PencilSkirt | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/-/Skirt2 | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/-/SkirtCircle | 3 | `{"accepted_undetected": 3}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/-/SkirtLevels | 2 | `{"accepted_undetected": 1, "solver_unsolvable": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/FittedWB/- | 8 | `{"accepted_undetected": 8}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/FittedWB/AsymmSkirtCircle | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/FittedWB/Pants | 3 | `{"accepted_undetected": 3}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/FittedWB/Skirt2 | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/FittedWB/SkirtCircle | 1 | `{"accepted_undetected": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/StraightWB/- | 7 | `{"accepted_undetected": 6, "solver_move_budget": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/StraightWB/AsymmSkirtCircle | 1 | `{"accepted_undetected": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/StraightWB/Pants | 1 | `{"accepted_undetected": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/StraightWB/Skirt2 | 2 | `{"accepted_undetected": 2}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/StraightWB/SkirtCircle | 1 | `{"accepted_undetected": 1}` |
| intent_swap | seam_equal -> ease r_max=0.03 | Shirt/StraightWB/SkirtManyPanels | 2 | `{"accepted_undetected": 2}` |

`solver_move_budget` means the corruption was stopped by the displacement budget, not recognised as a wrong declaration.
