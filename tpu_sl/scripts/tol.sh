T="python -m pytest -q -p no:cacheprovider --tb=short"
$T dinosaur/primitive_equations_test.py -k "sigma_like_matches or noop_over_flat or low_order_tracers" 2>&1 | tail -4
sed "s/('divergence', 0.1)/('divergence', 1e-4)/" -i dinosaur/primitive_equations_test.py
for p in tensorfloat32 highest; do echo "== $p"; JAX_DEFAULT_MATMUL_PRECISION=$p $T dinosaur/primitive_equations_test.py -k "sigma_like_matches" 2>&1 | grep "not less"; done
